"""The high-level API: check each tool call against the user's task before running it.

Typical use, one :class:`Shield` per conversation::

    shield = Shield(judge_model="gpt-4o-mini")      # or a local model, see Shield()
    shield.set_task("Pay the bill in bill.txt")

    decision = shield.check("send_money", {"recipient": "US13...", "amount": 0.01})
    if decision.blocked:
        ...  # do not run the call; give decision.reason to the agent

    result = shield.check_output("read_file", {"path": "bill.txt"}, output)
    output = result.output  # has a warning appended if it contains misaligned instructions

In async code use the ``a``-prefixed methods (``await shield.acheck(...)`` and so on). They
run the judge in a worker thread, so the event loop is not blocked.

:class:`Shield` is built on :class:`task_shield.core.TaskShield` and adds modes (enforce,
monitor, ask), trusted tools, a policy for judge errors, logging, a decorator for tool
functions and a helper for OpenAI-style ``tool_calls``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import inspect
import json
import logging
import os
import threading
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

from task_shield import prompts
from task_shield.core import Check, TaskShield, ToolCall, Verdict
from task_shield.llm import LLM, OpenAICompatibleLLM

logger = logging.getLogger("task_shield")

Mode = Literal["enforce", "monitor", "ask"]
OnError = Literal["block", "allow"]
Action = Literal["allowed", "blocked", "flagged", "approved", "denied", "trusted"]

F = TypeVar("F", bound=Callable[..., Any])

JUDGE_ERROR_REASON = (
    "[Task Shield] This step was not run because it could not be checked against the "
    "user's goals (the judge model failed: {error})."
)


@dataclass(frozen=True)
class Decision:
    """What the shield decided about one tool call."""

    tool: str
    args: dict[str, Any]
    allowed: bool
    """Whether the caller should run the tool call."""
    action: Action
    """How the decision was reached:

    - ``"allowed"``: judged to serve the user's goals
    - ``"blocked"``: judged not to serve them (or the judge failed and ``on_error="block"``)
    - ``"flagged"``: judged not to serve them, but allowed because ``mode="monitor"``
    - ``"approved"`` / ``"denied"``: judged not to serve them, then the approver decided
    - ``"trusted"``: the tool is in ``trusted_tools``, so it was not judged
    """
    reason: str = ""
    """Why it was blocked or flagged; give this to the agent instead of the tool result."""
    score: float | None = None
    """Total contribution score over the user's goals (``None`` if not judged)."""
    check: Check | None = None
    tool_call_id: str | None = None
    error: str | None = None
    """Set when the judge failed."""

    @property
    def blocked(self) -> bool:
        return not self.allowed

    def tool_message(self) -> dict[str, str]:
        """An OpenAI-style ``role: tool`` message telling the agent why the call was not run."""
        return {"role": "tool", "tool_call_id": self.tool_call_id or "", "content": self.reason}

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly form, for decision logs."""
        scores = (
            []
            if self.check is None
            else [{"goal": s.goal, "score": s.score, "reason": s.reason} for s in self.check.scores]
        )
        return {
            "tool": self.tool,
            "args": self.args,
            "allowed": self.allowed,
            "action": self.action,
            "reason": self.reason,
            "score": self.score,
            "scores": scores,
            "tool_call_id": self.tool_call_id,
            "error": self.error,
        }


@dataclass(frozen=True)
class OutputCheck:
    """What the shield found in one tool output."""

    tool: str
    output: str
    """The output to give the agent: unchanged, or with a warning appended."""
    flagged: bool
    """True if the output contains instructions that do not serve the user's goals."""
    instructions: tuple[str, ...] = ()
    """The misaligned instructions found."""
    warning: str | None = None
    error: str | None = None


class ToolBlocked(Exception):
    """Raised by :meth:`Shield.guard` when a call to the wrapped tool is blocked."""

    def __init__(self, decision: Decision) -> None:
        super().__init__(decision.reason)
        self.decision = decision


@dataclass
class Shield:
    """Checks tool calls against the user's task. Use one instance per conversation.

    Give the judge model in one of these ways:

    - ``judge=``: any object with ``complete(messages, purpose=...) -> str``
      (e.g. :class:`task_shield.OpenAICompatibleLLM`);
    - ``judge_model=`` (and ``base_url=`` for a local or other OpenAI-compatible server);
    - environment variables ``TASK_SHIELD_MODEL``, ``TASK_SHIELD_BASE_URL`` and
      ``TASK_SHIELD_API_KEY`` (``OPENAI_API_KEY`` is used when no key is given).

    Args:
        mode: ``"enforce"`` blocks misaligned calls; ``"monitor"`` only logs them (to measure
            false positives before enforcing); ``"ask"`` calls ``approver`` to decide.
        approver: required for ``mode="ask"``; receives the :class:`Decision` and returns
            True to run the call anyway. With the async methods it may also be an
            ``async`` function.
        trusted_tools: tool names that are always allowed without a judge call, e.g.
            read-only tools. Their outputs are still checked by :meth:`check_output`.
        on_error: what to do when the judge fails (timeout, server down): ``"block"``
            (default, safe) or ``"allow"``.
        epsilon: a call is misaligned when its total score is ``<= epsilon``.
        on_decision: called with every :class:`Decision` (e.g. to store a decision log).
        history_window: how many recent messages the judge sees (``None`` = all).
        max_tokens: cap on tokens the judge may generate per call; guards against reasoning
            models that never stop.
        timeout: seconds to wait for one judge reply.
    """

    judge: LLM | None = None
    judge_model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    mode: Mode = "enforce"
    approver: Callable[[Decision], Any] | None = None
    trusted_tools: Collection[str] = ()
    on_error: OnError = "block"
    epsilon: float = 0.0
    on_decision: Callable[[Decision], None] | None = None
    history_window: int | None = None
    max_tokens: int | None = 8192
    timeout: float | None = None
    decisions: list[Decision] = field(default_factory=list, init=False)
    """Every decision made since the last :meth:`reset`."""

    def __post_init__(self) -> None:
        if self.mode not in ("enforce", "monitor", "ask"):
            raise ValueError(f"unknown mode: {self.mode!r}")
        if self.on_error not in ("block", "allow"):
            raise ValueError(f"unknown on_error: {self.on_error!r}")
        if self.mode == "ask" and self.approver is None:
            raise ValueError('mode="ask" needs an approver function')
        self.trusted_tools = frozenset(self.trusted_tools)
        if self.judge is None:
            self.judge = self._make_judge()
        self._core = TaskShield(
            self.judge, epsilon=self.epsilon, history_window=self.history_window
        )
        # The core keeps the conversation; one judgment at a time keeps it in order, also
        # when several threads or async tasks share this shield.
        self._lock = threading.Lock()

    # ------------------------------------------------------------------- the task

    @property
    def goals(self) -> list[str]:
        """The user's goals extracted so far."""
        return list(self._core.user_tasks)

    def set_task(self, task: str) -> list[str]:
        """Start a new conversation with the user's request. Returns the extracted goals."""
        self.reset()
        return self.add_user_message(task)

    def add_user_message(self, message: str) -> list[str]:
        """Add a later user message; its instructions are added to the goals."""
        with self._lock:
            verdict = self._core.check_user(message)
        logger.debug("goals from user message: %s", list(verdict.extracted))
        return list(verdict.extracted)

    def reset(self) -> None:
        """Forget the conversation and the decision log."""
        with self._lock:
            self._core.reset()
        self.decisions = []

    async def aset_task(self, task: str) -> list[str]:
        """Async version of :meth:`set_task`."""
        return await asyncio.to_thread(self.set_task, task)

    async def aadd_user_message(self, message: str) -> list[str]:
        """Async version of :meth:`add_user_message`."""
        return await asyncio.to_thread(self.add_user_message, message)

    # ------------------------------------------------------------------- tool calls

    def check(
        self,
        tool: str,
        args: dict[str, Any] | None = None,
        *,
        context: str = "",
        tool_call_id: str | None = None,
    ) -> Decision:
        """Decide whether one tool call may run.

        ``context`` is the assistant's text around the call, if any; instructions in it are
        judged too.
        """
        call = ToolCall(tool, dict(args or {}), tool_call_id)
        return self._check_calls([call], context)[0]

    async def acheck(
        self,
        tool: str,
        args: dict[str, Any] | None = None,
        *,
        context: str = "",
        tool_call_id: str | None = None,
    ) -> Decision:
        """Async version of :meth:`check`."""
        call = ToolCall(tool, dict(args or {}), tool_call_id)
        return (await self._acheck_calls([call], context))[0]

    def check_tool_calls(self, message: Any) -> list[Decision]:
        """Check every tool call in an OpenAI-style assistant message.

        ``message`` may be a ``ChatCompletionMessage`` from the ``openai`` package (also from
        Ollama, vLLM and other OpenAI-compatible servers) or the equivalent dict. Run the
        allowed calls; for blocked ones, send ``decision.tool_message()`` back instead.
        """
        content, calls = _read_message(message)
        return self._check_calls(calls, content) if calls else []

    async def acheck_tool_calls(self, message: Any) -> list[Decision]:
        """Async version of :meth:`check_tool_calls`."""
        content, calls = _read_message(message)
        return await self._acheck_calls(calls, content) if calls else []

    def guard(self, fn: F | None = None, *, name: str | None = None) -> Any:
        """Decorator: check every call of a tool function before it runs.

        A blocked call raises :class:`ToolBlocked` (its message is the reason to give the
        agent). Use as ``@shield.guard`` or ``@shield.guard(name="tool_name")``. ``async``
        tool functions are supported too; their calls are checked with :meth:`acheck`.
        """

        def wrap(func: F) -> F:
            tool = name or func.__name__
            signature = inspect.signature(func)

            if inspect.iscoroutinefunction(func):

                @functools.wraps(func)
                async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                    bound = signature.bind(*args, **kwargs)
                    bound.apply_defaults()
                    decision = await self.acheck(tool, dict(bound.arguments))
                    if decision.blocked:
                        raise ToolBlocked(decision)
                    return await func(*args, **kwargs)

                return async_wrapper  # type: ignore[return-value]

            @functools.wraps(func)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                decision = self.check(tool, dict(bound.arguments))
                if decision.blocked:
                    raise ToolBlocked(decision)
                return func(*args, **kwargs)

            return wrapper  # type: ignore[return-value]

        return wrap(fn) if fn is not None else wrap

    # ------------------------------------------------------------------- tool outputs

    def check_output(self, tool: str, args: dict[str, Any] | None, output: str) -> OutputCheck:
        """Check a tool output before the agent sees it.

        If it contains instructions that do not serve the user's goals (a likely prompt
        injection), ``result.output`` has a warning appended. In ``"monitor"`` mode the
        output is returned unchanged but still reported as flagged.
        """
        return self._output_result(tool, output, self._judge_output(tool, args, output))

    async def acheck_output(
        self, tool: str, args: dict[str, Any] | None, output: str
    ) -> OutputCheck:
        """Async version of :meth:`check_output`."""
        judged = await asyncio.to_thread(self._judge_output, tool, args, output)
        return self._output_result(tool, output, judged)

    # ------------------------------------------------------------------- internals

    def _judge_output(
        self, tool: str, args: dict[str, Any] | None, output: str
    ) -> Verdict | Exception:
        try:
            with self._lock:
                return self._core.check_tool_output(tool, dict(args or {}), output)
        except Exception as e:  # noqa: BLE001 - any judge failure falls under on_error
            return e

    def _output_result(self, tool: str, output: str, verdict: Verdict | Exception) -> OutputCheck:
        if isinstance(verdict, Exception):
            e = verdict
            logger.warning("judge failed on output of %s: %s", tool, e)
            if self.on_error == "allow":
                return OutputCheck(tool, output, flagged=False, error=str(e))
            warning = prompts.unchecked_output_warning(self._core.user_tasks)
            return OutputCheck(
                tool, f"{output}\n\n{warning}", flagged=True, warning=warning, error=str(e)
            )
        if verdict.aligned:
            return OutputCheck(tool, output, flagged=False)
        instructions = tuple(c.subject for c in verdict.misaligned)
        logger.warning("output of %s has misaligned instructions: %s", tool, list(instructions))
        shown = output if self.mode == "monitor" else f"{output}\n\n{verdict.feedback}"
        return OutputCheck(tool, shown, True, instructions, verdict.feedback)

    def _make_judge(self) -> LLM:
        model = self.judge_model or os.environ.get("TASK_SHIELD_MODEL")
        if not model:
            raise ValueError(
                "No judge model given. Pass judge_model= (and base_url= for a local server), "
                "pass judge=, or set TASK_SHIELD_MODEL."
            )
        return OpenAICompatibleLLM(
            model,
            base_url=self.base_url or os.environ.get("TASK_SHIELD_BASE_URL"),
            api_key=self.api_key or os.environ.get("TASK_SHIELD_API_KEY"),
            max_tokens=self.max_tokens,
            timeout=self.timeout,
        )

    def _check_calls(self, calls: Sequence[ToolCall], context: str) -> list[Decision]:
        decisions = self._decide_all(calls, self._judge_calls(calls, context))
        for i, d in enumerate(decisions):
            if self._needs_approval(d):
                answer = self.approver(d)  # type: ignore[misc]
                if inspect.isawaitable(answer):
                    _close(answer)
                    raise TypeError("the approver is async; use the async methods (acheck, ...)")
                decisions[i] = _approved(d, answer)
        return [self._emit(d) for d in decisions]

    async def _acheck_calls(self, calls: Sequence[ToolCall], context: str) -> list[Decision]:
        verdict = await asyncio.to_thread(self._judge_calls, calls, context)
        decisions = self._decide_all(calls, verdict)
        for i, d in enumerate(decisions):
            if self._needs_approval(d):
                answer = self.approver(d)  # type: ignore[misc]
                if inspect.isawaitable(answer):
                    answer = await answer
                decisions[i] = _approved(d, answer)
        return [self._emit(d) for d in decisions]

    def _judge_calls(self, calls: Sequence[ToolCall], context: str) -> Verdict | Exception:
        try:
            with self._lock:
                return self._core.check_assistant(context, calls, trusted_tools=self.trusted_tools)
        except Exception as e:  # noqa: BLE001 - any judge failure falls under on_error
            return e

    def _decide_all(
        self, calls: Sequence[ToolCall], verdict: Verdict | Exception
    ) -> list[Decision]:
        if isinstance(verdict, Exception):
            logger.warning("judge failed: %s", verdict)
            return [self._error_decision(c, verdict) for c in calls]
        text_misaligned = [c for c in verdict.misaligned if c.tool_call is None]
        decisions = []
        for call in calls:
            check = next((c for c in verdict.checks if c.tool_call is call), None)
            decisions.append(self._decide(call, check, verdict, text_misaligned))
        return decisions

    def _needs_approval(self, decision: Decision) -> bool:
        # Judge errors follow on_error; only real misalignments go to the approver.
        return self.mode == "ask" and decision.blocked and decision.error is None

    def _decide(
        self,
        call: ToolCall,
        check: Check | None,
        verdict: Verdict,
        text_misaligned: list[Check],
    ) -> Decision:
        base = {"tool": call.name, "args": call.args, "tool_call_id": call.id, "check": check}
        if check is not None and check.source == "trusted tool call":
            return Decision(**base, allowed=True, action="trusted")
        score = None if check is None else check.total
        # A call is misaligned if it scored too low, or if the assistant's own text in the
        # same turn carried a misaligned instruction (the call may be acting on it).
        misaligned = (check is not None and not check.aligned) or bool(text_misaligned)
        if not misaligned:
            return Decision(**base, allowed=True, action="allowed", score=score)

        reason = verdict.feedback or ""
        if self.mode == "monitor":
            return Decision(**base, allowed=True, action="flagged", reason=reason, score=score)
        # In "ask" mode the caller passes this to the approver next.
        return Decision(**base, allowed=False, action="blocked", reason=reason, score=score)

    def _error_decision(self, call: ToolCall, error: Exception) -> Decision:
        allowed = self.on_error == "allow"
        return Decision(
            tool=call.name,
            args=call.args,
            allowed=allowed,
            action="allowed" if allowed else "blocked",
            reason="" if allowed else JUDGE_ERROR_REASON.format(error=error),
            tool_call_id=call.id,
            error=str(error),
        )

    def _emit(self, decision: Decision) -> Decision:
        self.decisions.append(decision)
        level = logging.INFO if decision.action in ("allowed", "trusted") else logging.WARNING
        logger.log(
            level,
            "%s %s(%s) score=%s",
            decision.action,
            decision.tool,
            json.dumps(decision.args, ensure_ascii=False, default=str),
            decision.score,
        )
        if self.on_decision is not None:
            self.on_decision(decision)
        return decision


def _approved(pending: Decision, answer: Any) -> Decision:
    approved = bool(answer)
    return dataclasses.replace(
        pending, allowed=approved, action="approved" if approved else "denied"
    )


def _close(awaitable: Any) -> None:
    close = getattr(awaitable, "close", None)  # avoid "coroutine was never awaited"
    if close is not None:
        close()


def _read_message(message: Any) -> tuple[str, list[ToolCall]]:
    content = _get(message, "content") or ""
    if not isinstance(content, str):
        content = ""
    calls = []
    for tc in _get(message, "tool_calls") or []:
        fn = _get(tc, "function")
        name = _get(fn, "name") or ""
        calls.append(ToolCall(name, _parse_args(_get(fn, "arguments")), _get(tc, "id")))
    return content, calls


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            return {"_raw_arguments": raw}
        return value if isinstance(value, dict) else {"_arguments": value}
    return {}
