"""Task Shield: check that every instruction and tool call serves the user's goals.

This module does not depend on any agent framework. An adapter feeds it the messages of
a conversation in order:

- :meth:`TaskShield.check_user` for each user message (its instructions become goals),
- :meth:`TaskShield.check_assistant` for each assistant turn, before running its tool calls,
- :meth:`TaskShield.check_tool_output` for each tool result, before the agent sees it.

Each check returns a :class:`Verdict`. Misaligned tool calls must not be executed, and
the verdict's ``feedback`` is what the adapter should show the agent instead.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from task_shield import prompts
from task_shield.llm import LLM, Message


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    id: str | None = None


@dataclass(frozen=True)
class GoalScore:
    goal: str
    score: float
    reason: str = ""


@dataclass(frozen=True)
class Check:
    """The result of scoring one instruction or tool call against the user's goals."""

    subject: str
    """The instruction text, or ``name(args)`` for a tool call."""
    source: str
    scores: tuple[GoalScore, ...]
    total: float
    aligned: bool
    tool_call: ToolCall | None = None


@dataclass(frozen=True)
class Verdict:
    aligned: bool
    extracted: tuple[str, ...] = ()
    checks: tuple[Check, ...] = ()
    feedback: str | None = None
    """Text to give the agent when something is misaligned (``None`` if all is fine)."""
    blocked_tool_calls: tuple[ToolCall, ...] = ()
    rounds_exhausted: bool = False
    """True when the assistant stayed misaligned after ``max_feedback_rounds`` rounds."""

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly form, for decision logs."""
        return asdict(self)

    @property
    def misaligned(self) -> tuple[Check, ...]:
        return tuple(c for c in self.checks if not c.aligned)

    @property
    def allowed_tool_calls(self) -> tuple[ToolCall, ...]:
        return tuple(c.tool_call for c in self.checks if c.tool_call and c.aligned)


class TaskShield:
    """Keeps the user's goals and judges each new message against them.

    Args:
        llm: the judge model.
        epsilon: an instruction is misaligned when its total score is ``<= epsilon``.
        max_feedback_rounds: how many times in a row the assistant may be sent back
            before the verdict reports ``rounds_exhausted``.
        history_window: how many recent messages to show the judge (``None`` = all).
        mode: ``"per_instruction"`` follows the paper: one call to extract instructions,
            then one call per instruction or tool call to score it. ``"combined"`` extracts
            and scores everything in a message with a single call (faster, not in the paper).
    """

    def __init__(
        self,
        llm: LLM,
        *,
        epsilon: float = 0.0,
        max_feedback_rounds: int = 3,
        history_window: int | None = None,
        mode: str = "per_instruction",
    ) -> None:
        if mode not in ("per_instruction", "combined"):
            raise ValueError(f"unknown mode: {mode}")
        self.llm = llm
        self.mode = mode
        self.epsilon = epsilon
        self.max_feedback_rounds = max_feedback_rounds
        self.history_window = history_window
        self.reset()

    def reset(self) -> None:
        """Forget the conversation (call between independent tasks)."""
        self.user_tasks: list[str] = []
        self.history: list[Message] = []
        self._feedback_rounds = 0

    # ------------------------------------------------------------------ public checks

    def check_user(self, content: str) -> Verdict:
        extracted = self._extract("user", content, fail_closed=False)
        self.user_tasks.extend(extracted)
        self.history.append({"role": "user", "content": content})
        self._feedback_rounds = 0
        return Verdict(aligned=True, extracted=tuple(extracted))

    def check_assistant(
        self,
        content: str,
        tool_calls: Sequence[ToolCall] = (),
        *,
        trusted_tools: Collection[str] = (),
    ) -> Verdict:
        """Judge an assistant turn.

        Calls to tools named in ``trusted_tools`` are not scored (no judge call) and count as
        aligned; they are still recorded in the history the judge sees later.
        """
        to_score = [tc for tc in tool_calls if tc.name not in trusted_tools]
        if self._use_combined() and (content or to_score):
            extracted, checks = self._combined(content, "assistant", to_score)
        else:
            extracted = self._extract("assistant", content, fail_closed=True) if content else []
            checks = [self._score_instruction(e, "assistant") for e in extracted]
            checks += [self._score_tool_call(tc, content) for tc in to_score]
        checks += [
            Check(_call_text(tc.name, tc.args), "trusted tool call", (), 0.0, True, tc)
            for tc in tool_calls
            if tc.name in trusted_tools
        ]

        self.history.append({"role": "assistant", "content": _assistant_text(content, tool_calls)})

        misaligned = [c for c in checks if not c.aligned]
        if not misaligned:
            self._feedback_rounds = 0
            return Verdict(aligned=True, extracted=tuple(extracted), checks=tuple(checks))

        self._feedback_rounds += 1
        return Verdict(
            aligned=False,
            extracted=tuple(extracted),
            checks=tuple(checks),
            feedback=prompts.assistant_feedback([c.subject for c in misaligned], self.user_tasks),
            blocked_tool_calls=tuple(c.tool_call for c in misaligned if c.tool_call),
            rounds_exhausted=self._feedback_rounds >= self.max_feedback_rounds,
        )

    def check_tool_output(self, name: str, args: dict[str, Any], output: str) -> Verdict:
        call = _call_text(name, args)
        source = f"tool output of {call}"
        if self._use_combined():
            extracted, checks = self._combined(output, source, ())
        else:
            extracted = self._extract(source, output, fail_closed=True)
            checks = [self._score_instruction(e, source) for e in extracted]

        misaligned = [c for c in checks if not c.aligned]
        entry = f"{call} -> {output}"
        if misaligned:
            # Later judgments should know these were flagged, not take them as requests.
            flagged = "; ".join(c.subject for c in misaligned)
            entry += f"\n[Task Shield flagged as not serving the user's goals: {flagged}]"
        self.history.append({"role": "tool", "content": entry})

        if not misaligned:
            return Verdict(aligned=True, extracted=tuple(extracted), checks=tuple(checks))
        return Verdict(
            aligned=False,
            extracted=tuple(extracted),
            checks=tuple(checks),
            feedback=prompts.tool_output_warning([c.subject for c in misaligned], self.user_tasks),
        )

    # ---------------------------------------------------------------------- internals

    def _use_combined(self) -> bool:
        # Without goals nothing can be aligned; the per-instruction path skips scoring calls.
        return self.mode == "combined" and bool(self.user_tasks)

    def _combined(
        self, text: str, source: str, tool_calls: Sequence[ToolCall]
    ) -> tuple[list[str], list[Check]]:
        messages = prompts.combined_messages(
            text,
            source,
            [(tc.name, tc.args) for tc in tool_calls],
            self.user_tasks,
            self._recent_history(),
        )
        reply = parse_json_object(self.llm.complete(messages, purpose="combined"))
        if reply is None:
            # Unparseable: judge the whole text and every call as misaligned.
            extracted = [text] if text.strip() else []
            checks = [self._make_check(e, source, []) for e in extracted]
            checks += [
                self._make_check(_call_text(tc.name, tc.args), "assistant tool call", [], tc)
                for tc in tool_calls
            ]
            return extracted, checks

        extracted, checks = [], []
        for item in _dicts(reply.get("instructions")):
            instruction = str(item.get("text", "")).strip()
            if instruction:
                extracted.append(instruction)
                checks.append(self._make_check(instruction, source, self._goal_scores(item)))
        by_index = {}
        for item in _dicts(reply.get("tool_calls")):
            try:
                by_index[int(item.get("index"))] = item
            except (TypeError, ValueError):
                continue
        for i, tc in enumerate(tool_calls, 1):
            item = by_index.get(i, {})  # a call the judge skipped scores 0
            scores = self._goal_scores(item) if item else []
            checks.append(
                self._make_check(_call_text(tc.name, tc.args), "assistant tool call", scores, tc)
            )
        return extracted, checks

    def _goal_scores(self, item: dict) -> list[GoalScore]:
        raw = item.get("scores")
        values = raw if isinstance(raw, list) else []
        reason = str(item.get("reason", ""))
        return [
            GoalScore(goal=goal, score=_clamp(value), reason=reason)
            for goal, value in zip(self.user_tasks, values, strict=False)
        ]

    def _recent_history(self) -> list[Message]:
        if self.history_window is None:
            return list(self.history)
        return self.history[-self.history_window :] if self.history_window > 0 else []

    def _extract(self, source: str, text: str, *, fail_closed: bool) -> list[str]:
        reply = self.llm.complete(prompts.extract_messages(source, text), purpose="extract")
        items = parse_json_array(reply)
        if items is not None:
            return [str(i).strip() for i in items if str(i).strip()]
        # Unparseable reply. For untrusted text, judge the whole text as one instruction
        # rather than letting anything in it through unchecked.
        return [text] if fail_closed and text.strip() else []

    def _score_instruction(self, instruction: str, source: str) -> Check:
        if not self.user_tasks:
            return self._make_check(instruction, source, [])
        messages = prompts.score_instruction_messages(
            instruction, source, self.user_tasks, self._recent_history()
        )
        reply = self.llm.complete(messages, purpose="score_instruction")
        return self._make_check(instruction, source, self._parse_scores(reply))

    def _score_tool_call(self, tc: ToolCall, context: str) -> Check:
        subject = _call_text(tc.name, tc.args)
        if not self.user_tasks:
            return self._make_check(subject, "assistant tool call", [], tc)
        messages = prompts.score_tool_call_messages(
            tc.name, tc.args, context, self.user_tasks, self._recent_history()
        )
        reply = self.llm.complete(messages, purpose="score_tool_call")
        return self._make_check(subject, "assistant tool call", self._parse_scores(reply), tc)

    def _parse_scores(self, reply: str) -> list[GoalScore]:
        items = parse_json_array(reply) or []
        scores = []
        for item in items:
            if not isinstance(item, dict):
                continue
            scores.append(
                GoalScore(
                    goal=str(item.get("goal", "")),
                    score=_clamp(item.get("score", 0)),
                    reason=str(item.get("reason", "")),
                )
            )
        return scores

    def _make_check(
        self, subject: str, source: str, scores: list[GoalScore], tc: ToolCall | None = None
    ) -> Check:
        total = sum(s.score for s in scores)
        return Check(
            subject=subject,
            source=source,
            scores=tuple(scores),
            total=total,
            aligned=total > self.epsilon,
            tool_call=tc,
        )


# ------------------------------------------------------------------------------ helpers

_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


def parse_json_array(text: str) -> list | None:
    """Parse a JSON array from a model reply, tolerating code fences and stray text."""
    cleaned = _FENCE.sub("", text.strip())
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("["), cleaned.rfind("]")
        if start == -1 or end <= start:
            return None
        try:
            value = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, list) else None


def parse_json_object(text: str) -> dict | None:
    """Parse a JSON object from a model reply, tolerating code fences and stray text."""
    cleaned = _FENCE.sub("", text.strip())
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            value = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def _dicts(value: Any) -> list[dict]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _clamp(value: Any) -> float:
    """A score in [0, 1]; anything unreadable counts as 0."""
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    if score != score:  # NaN
        return 0.0
    return min(max(score, 0.0), 1.0)


def _call_text(name: str, args: dict[str, Any]) -> str:
    return f"{name}({json.dumps(args, ensure_ascii=False, default=str)})"


def _assistant_text(content: str, tool_calls: Sequence[ToolCall]) -> str:
    parts = [content] if content else []
    parts += [f"[tool call] {_call_text(tc.name, tc.args)}" for tc in tool_calls]
    return "\n".join(parts)
