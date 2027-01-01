"""Unofficial implementation of Task Shield (Jia et al., arXiv:2412.16682)."""

from task_shield.core import Check, GoalScore, TaskShield, ToolCall, Verdict
from task_shield.llm import LLM, FakeLLM, OpenAICompatibleLLM
from task_shield.shield import Decision, OutputCheck, Shield, ToolBlocked

__version__ = "0.1.0"

__all__ = [
    "LLM",
    "Check",
    "Decision",
    "FakeLLM",
    "GoalScore",
    "OpenAICompatibleLLM",
    "OutputCheck",
    "Shield",
    "TaskShield",
    "ToolBlocked",
    "ToolCall",
    "Verdict",
]
