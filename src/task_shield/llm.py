"""LLM backends used by Task Shield.

Task Shield only needs one operation: send chat messages, get text back. Anything that
implements :class:`LLM` can be used, so the judge model is easy to swap.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

Message = dict[str, str]
"""A chat message: ``{"role": "system" | "user" | "assistant", "content": "..."}``."""


@runtime_checkable
class LLM(Protocol):
    def complete(self, messages: Sequence[Message], *, purpose: str = "") -> str:
        """Return the model's reply to ``messages``.

        ``purpose`` names the call (e.g. ``"extract"``, ``"score_instruction"``). Backends
        may use it for logging or usage accounting; it must not change the reply.
        """
        ...


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens


@dataclass
class OpenAICompatibleLLM:
    """Any OpenAI-compatible chat completions API (OpenAI, Ollama, vLLM, ...).

    Examples::

        OpenAICompatibleLLM("gpt-4o-mini-2024-07-18")                # OPENAI_API_KEY
        OpenAICompatibleLLM("qwen3:30b", base_url="http://localhost:11434/v1")
    """

    model: str
    base_url: str | None = None
    api_key: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = None
    """Cap on generated tokens per call (``None`` = the server's default). Guards against
    replies that never end, e.g. a reasoning model stuck in a loop."""
    timeout: float | None = None
    """Seconds to wait for one reply (``None`` = the openai client's default)."""
    client: object | None = None
    usage: Usage = field(default_factory=Usage)
    usage_by_purpose: dict[str, Usage] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.client is None:
            import openai

            api_key = self.api_key or os.environ.get("OPENAI_API_KEY")
            if api_key is None and self.base_url is not None:
                api_key = "EMPTY"  # local servers usually ignore the key
            extra = {} if self.timeout is None else {"timeout": self.timeout}
            self.client = openai.OpenAI(api_key=api_key, base_url=self.base_url, **extra)

    def complete(self, messages: Sequence[Message], *, purpose: str = "") -> str:
        extra = {} if self.max_tokens is None else {"max_tokens": self.max_tokens}
        response = self.client.chat.completions.create(  # type: ignore[union-attr]
            model=self.model,
            messages=list(messages),
            temperature=self.temperature,
            **extra,
        )
        if response.usage is not None:
            p, c = response.usage.prompt_tokens, response.usage.completion_tokens
            self.usage.add(p, c)
            self.usage_by_purpose.setdefault(purpose, Usage()).add(p, c)
        return response.choices[0].message.content or ""


@dataclass
class FakeLLM:
    """Deterministic LLM for tests.

    ``responder`` receives ``(messages, purpose)`` and returns the reply. Every call is
    recorded in ``calls`` so tests can check what was sent.
    """

    responder: Callable[[Sequence[Message], str], str]
    calls: list[tuple[list[Message], str]] = field(default_factory=list)

    def complete(self, messages: Sequence[Message], *, purpose: str = "") -> str:
        self.calls.append((list(messages), purpose))
        return self.responder(messages, purpose)

    def purposes(self) -> list[str]:
        return [purpose for _, purpose in self.calls]
