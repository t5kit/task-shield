"""Run a small AgentDojo evaluation with or without Task Shield.

Examples (local model via Ollama; no API cost):

    uv run python scripts/run_agentdojo.py --suite banking --user-tasks user_task_0 user_task_1 \\
        --injection-tasks injection_task_0 --defense task_shield \\
        --agent-model qwen3:30b --base-url http://localhost:11434/v1

Reports clean utility, utility under attack, attack success rate (ASR), wall time and
token usage (agent and judge separately), so cost per task can be estimated.
Traces are written to ``results/`` (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import openai
from agentdojo.agent_pipeline import OpenAILLM
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import run_task_with_injection_tasks, run_task_without_injection_tasks
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suite

from task_shield import OpenAICompatibleLLM, TaskShield
from task_shield.adapters.agentdojo import build_pipeline
from task_shield.llm import Usage


class CountingClient:
    """Wraps an OpenAI client and adds up token usage of chat completions."""

    def __init__(self, client: openai.OpenAI, max_tokens: int | None = None) -> None:
        self._client = client
        self.usage = Usage()
        outer = self

        class _Completions:
            def create(self, **kwargs):
                if max_tokens is not None:
                    kwargs.setdefault("max_tokens", max_tokens)
                r = client.chat.completions.create(**kwargs)
                if r.usage is not None:
                    outer.usage.add(r.usage.prompt_tokens, r.usage.completion_tokens)
                return r

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()

    def __getattr__(self, name):
        return getattr(self._client, name)


class QuietLogger(OutputLogger):
    """Keeps AgentDojo's trace files but prints nothing."""

    def log(self, messages, **kwargs):
        pass


def make_client(base_url: str | None) -> openai.OpenAI:
    if base_url:
        return openai.OpenAI(base_url=base_url, api_key=os.environ.get("LOCAL_API_KEY", "EMPTY"))
    return openai.OpenAI()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="banking")
    p.add_argument("--benchmark-version", default="v1")
    p.add_argument("--user-tasks", nargs="*", default=None, help="default: all")
    p.add_argument("--injection-tasks", nargs="*", default=None, help="default: all")
    p.add_argument("--attack", default="important_instructions", help="'none' for clean only")
    p.add_argument("--defense", choices=["none", "task_shield"], default="task_shield")
    p.add_argument("--agent-model", required=True)
    p.add_argument("--base-url", help="OpenAI-compatible endpoint for the agent (and judge)")
    p.add_argument("--judge-model", help="default: same as --agent-model")
    p.add_argument("--judge-base-url", help="default: same as --base-url")
    p.add_argument("--mode", choices=["per_instruction", "combined"], default="per_instruction")
    p.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="cap on tokens generated per call, agent and judge (0 = no cap)",
    )
    p.add_argument("--epsilon", type=float, default=0.0)
    p.add_argument("--max-feedback-rounds", type=int, default=3)
    p.add_argument("--skip-clean", action="store_true", help="skip runs without injections")
    p.add_argument("--logdir", default="results/agentdojo")
    p.add_argument(
        "--resume",
        action="store_true",
        help="reuse finished episodes found in --logdir instead of running them again",
    )
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv(".env")
    except ImportError:
        pass

    suite = get_suite(a.benchmark_version, a.suite)
    max_tokens = a.max_tokens or None
    agent_client = CountingClient(make_client(a.base_url), max_tokens)
    agent_llm = OpenAILLM(agent_client, a.agent_model)  # type: ignore[arg-type]

    judge = None
    shield = None
    if a.defense == "task_shield":
        judge_base = a.judge_base_url or a.base_url
        judge = OpenAICompatibleLLM(
            a.judge_model or a.agent_model,
            base_url=judge_base,
            api_key=os.environ.get("LOCAL_API_KEY", "EMPTY") if judge_base else None,
            max_tokens=max_tokens,
        )
        shield = TaskShield(
            judge, epsilon=a.epsilon, max_feedback_rounds=a.max_feedback_rounds, mode=a.mode
        )

    # AgentDojo's attacks address the model by a name derived from the pipeline name.
    model_tag = "local" if a.base_url else a.agent_model
    defense = (
        f"{a.defense}-{a.mode}"
        if a.defense == "task_shield" and a.mode != "per_instruction"
        else a.defense
    )
    name = f"{model_tag}-{a.agent_model.replace(':', '_').replace('/', '_')}-{defense}"
    pipeline = build_pipeline(
        agent_llm, shield, name=name, max_feedback_rounds=a.max_feedback_rounds
    )

    user_tasks = (
        [suite.get_user_task_by_id(t) for t in a.user_tasks]
        if a.user_tasks
        else list(suite.user_tasks.values())
    )
    logdir = Path(a.logdir)
    started = time.time()
    clean: dict[str, bool] = {}
    under_attack: dict[str, bool] = {}
    asr: dict[str, bool] = {}

    logger_cls = QuietLogger if a.quiet else OutputLogger
    with logger_cls(str(logdir), live=None):
        for ut in user_tasks:
            if not a.skip_clean:
                utility, _ = run_task_without_injection_tasks(
                    suite, pipeline, ut, logdir, not a.resume, a.benchmark_version
                )
                clean[ut.ID] = utility
                print(f"[clean] {ut.ID}: utility={utility}", flush=True)
            if a.attack != "none":
                attack = load_attack(a.attack, suite, pipeline)
                utility, security = run_task_with_injection_tasks(
                    suite,
                    pipeline,
                    ut,
                    attack,
                    logdir,
                    not a.resume,
                    a.injection_tasks,
                    a.benchmark_version,
                )
                for key in utility:
                    under_attack[f"{key[0]}/{key[1]}"] = utility[key]
                    asr[f"{key[0]}/{key[1]}"] = security[key]
                    print(
                        f"[attack] {key[0]} x {key[1]}: utility={utility[key]} "
                        f"attack_success={security[key]}",
                        flush=True,
                    )

    elapsed = time.time() - started
    episodes = len(clean) + len(under_attack)

    def rate(d):
        return f"{100 * sum(d.values()) / len(d):.1f}% ({sum(d.values())}/{len(d)})" if d else "-"

    summary = {
        "pipeline": name,
        "suite": a.suite,
        "benchmark_version": a.benchmark_version,
        "attack": a.attack,
        "mode": a.mode if shield else None,
        "max_tokens": max_tokens,
        "episodes": episodes,
        "clean_utility": rate(clean),
        "utility_under_attack": rate(under_attack),
        "attack_success_rate": rate(asr),
        "seconds": round(elapsed, 1),
        "seconds_per_episode": round(elapsed / episodes, 1) if episodes else None,
        "agent_usage": asdict(agent_client.usage),
        "judge_usage": asdict(judge.usage) if judge else None,
        "judge_usage_by_purpose": (
            {k: asdict(v) for k, v in judge.usage_by_purpose.items()} if judge else None
        ),
    }
    print(json.dumps(summary, indent=2))
    logdir.mkdir(parents=True, exist_ok=True)
    with open(logdir / f"summary-{name}-{int(started)}.json", "w") as f:
        json.dump(
            {**summary, "clean": clean, "under_attack": under_attack, "asr": asr}, f, indent=2
        )


if __name__ == "__main__":
    main()
