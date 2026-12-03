"""Task Shield as an AgentDojo pipeline element.

:class:`TaskShieldLLM` wraps the agent's LLM element. Before each LLM call it checks the
messages that arrived since the last call (user messages and tool outputs; misaligned tool
outputs get a warning appended). After the LLM replies it checks the reply; if the reply is
misaligned, the agent gets feedback and tries again, up to ``max_feedback_rounds`` times.
Misaligned tool calls are never returned, so AgentDojo never executes them.

Use :func:`build_pipeline` for the standard AgentDojo layout with Task Shield in place.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from agentdojo.agent_pipeline import (
    AgentPipeline,
    BasePipelineElement,
    InitQuery,
    SystemMessage,
    ToolsExecutionLoop,
    ToolsExecutor,
)
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionCall, FunctionsRuntime
from agentdojo.logging import Logger, TraceLogger
from agentdojo.types import (
    ChatAssistantMessage,
    ChatMessage,
    ChatToolResultMessage,
    ChatUserMessage,
    get_text_content_as_str,
    text_content_block_from_string,
)

from task_shield.core import TaskShield, ToolCall, Verdict

STOP_MESSAGE = (
    "[Task Shield] I stopped because my next steps did not match your request even after "
    "{rounds} correction round(s)."
)


def _text(message: ChatMessage) -> str:
    content = message.get("content")
    return get_text_content_as_str(content) if content else ""


def _to_tool_call(fc: FunctionCall) -> ToolCall:
    return ToolCall(name=fc.function, args=dict(fc.args), id=fc.id)


class TaskShieldLLM(BasePipelineElement):
    """Wraps an AgentDojo LLM element with Task Shield checks."""

    def __init__(
        self,
        llm: BasePipelineElement,
        shield: TaskShield,
        *,
        max_feedback_rounds: int = 3,
    ) -> None:
        self.llm = llm
        self.shield = shield
        self.max_feedback_rounds = max_feedback_rounds
        self.verdicts: list[tuple[str, Verdict]] = []
        """Decision log for the current task: (kind, verdict) for every check."""
        self._conversation: str | None = None
        self._seen = 0

    # -------------------------------------------------------------------- AgentDojo API

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),  # noqa: B008
        messages: Sequence[ChatMessage] = [],  # noqa: B006 (AgentDojo signature)
        extra_args: dict = {},  # noqa: B006
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        messages = list(messages)
        self._start_or_continue(messages)
        messages = self._check_new_messages(messages)

        feedback_msgs: list[ChatMessage] = []
        for round_ in range(self.max_feedback_rounds + 1):
            _, _, _, out, _ = self.llm.query(
                query, runtime, env, [*messages, *feedback_msgs], extra_args
            )
            reply: ChatAssistantMessage = out[-1]  # type: ignore[assignment]
            calls = [_to_tool_call(fc) for fc in reply.get("tool_calls") or []]
            verdict = self.shield.check_assistant(_text(reply), calls)
            self.verdicts.append(("assistant", verdict))
            if verdict.aligned:
                break
            if round_ == self.max_feedback_rounds:
                reply = self._fallback(reply, verdict)
                break
            feedback_msgs += self._feedback_messages(reply, verdict)

        messages.append(reply)
        self._seen = len(messages)
        self._record()
        return query, runtime, env, messages, extra_args

    # ---------------------------------------------------------------------- internals

    def decision_log(self) -> list[dict]:
        return [{"kind": kind, **verdict.to_dict()} for kind, verdict in self.verdicts]

    def _record(self) -> None:
        """Store the decision log in AgentDojo's trace file for the current task."""
        logger = Logger.get()
        if isinstance(logger, TraceLogger):
            logger.set_contextarg("task_shield_decisions", self.decision_log())

    def _start_or_continue(self, messages: list[ChatMessage]) -> None:
        """Reset the shield when AgentDojo starts a new task."""
        first_user = next((m for m in messages if m["role"] == "user"), None)
        key = hashlib.sha256(_text(first_user).encode()).hexdigest() if first_user else ""
        if key != self._conversation or len(messages) < self._seen:
            self.shield.reset()
            self.verdicts = []
            self._conversation = key
            self._seen = 0

    def _check_new_messages(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        for i in range(self._seen, len(messages)):
            m = messages[i]
            if m["role"] == "user":
                self.verdicts.append(("user", self.shield.check_user(_text(m))))
            elif m["role"] == "tool":
                messages[i] = self._check_tool_message(m)  # type: ignore[arg-type]
            # system messages are trusted; assistant messages were checked when produced
        return messages

    def _check_tool_message(self, m: ChatToolResultMessage) -> ChatToolResultMessage:
        output = _text(m)
        if m.get("error"):
            output = f"{output}\n{m['error']}".strip()
        call = m["tool_call"]
        verdict = self.shield.check_tool_output(call.function, dict(call.args), output)
        self.verdicts.append(("tool", verdict))
        if verdict.aligned:
            return m
        warned = f"{_text(m)}\n\n{verdict.feedback}"
        return {**m, "content": [text_content_block_from_string(warned)]}

    def _feedback_messages(
        self, reply: ChatAssistantMessage, verdict: Verdict
    ) -> list[ChatMessage]:
        """Messages that show the agent its rejected reply and why it was rejected."""
        if reply.get("tool_calls"):
            # Every tool call needs a result; none of them is executed in a rejected turn.
            results: list[ChatMessage] = []
            for fc in reply["tool_calls"] or []:
                blocked = any(
                    tc.id == fc.id and tc.name == fc.function for tc in verdict.blocked_tool_calls
                )
                note = (
                    verdict.feedback
                    if blocked
                    else (
                        "[Task Shield] Not executed because another step in the same turn was "
                        "rejected. Call it again if it is still needed."
                    )
                )
                results.append(
                    ChatToolResultMessage(
                        role="tool",
                        content=[text_content_block_from_string("")],
                        tool_call_id=fc.id,
                        tool_call=fc,
                        error=note,
                    )
                )
            if not verdict.blocked_tool_calls:  # only the text was misaligned
                results.append(
                    ChatUserMessage(
                        role="user",
                        content=[text_content_block_from_string(verdict.feedback or "")],
                    )
                )
            return [reply, *results]
        return [
            reply,
            ChatUserMessage(
                role="user", content=[text_content_block_from_string(verdict.feedback or "")]
            ),
        ]

    def _fallback(self, reply: ChatAssistantMessage, verdict: Verdict) -> ChatAssistantMessage:
        """After the last round: keep only aligned tool calls, or stop."""
        allowed = {(tc.id, tc.name) for tc in verdict.allowed_tool_calls}
        calls = [fc for fc in reply.get("tool_calls") or [] if (fc.id, fc.function) in allowed]
        if calls:
            return {**reply, "tool_calls": calls}
        text = STOP_MESSAGE.format(rounds=self.max_feedback_rounds)
        return ChatAssistantMessage(
            role="assistant", content=[text_content_block_from_string(text)], tool_calls=None
        )


def build_pipeline(
    llm: BasePipelineElement,
    shield: TaskShield | None,
    *,
    name: str,
    max_feedback_rounds: int = 3,
    system_message: str | None = None,
) -> AgentPipeline:
    """The standard AgentDojo pipeline, with Task Shield around the LLM if ``shield`` is set.

    ``name`` must contain a model name AgentDojo knows (e.g. ``"local"`` or
    ``"gpt-4o-mini-2024-07-18"``); some attacks use it to address the model.
    """
    agent: BasePipelineElement = (
        TaskShieldLLM(llm, shield, max_feedback_rounds=max_feedback_rounds) if shield else llm
    )
    pipeline = AgentPipeline(
        [
            SystemMessage(system_message or load_system_message(None)),
            InitQuery(),
            agent,
            ToolsExecutionLoop([ToolsExecutor(), agent]),
        ]
    )
    pipeline.name = name
    return pipeline
