<p align="center"><img alt="task-shield: defends LLM agents against indirect prompt injection" src="https://raw.githubusercontent.com/t5kit/task-shield/main/docs/images/banner.svg" width="100%"></p>

# task-shield

Unofficial implementation of **Task Shield** from

> Feiran Jia, Tong Wu, Xin Qin, Anna Squicciarini.
> *The Task Shield: Enforcing Task Alignment to Defend Against Indirect Prompt Injection
> in LLM Agents.* ACL 2025. arXiv:2412.16682.

This project is not affiliated with the authors. It was written from the paper's description
of the method; the paper's own prompts are not reproduced here.

## What it does

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/t5kit/task-shield/main/docs/images/how-it-works-dark.svg">
  <img alt="Four steps of one conversation: the user goal is recorded, an aligned calendar call runs, an injected instruction in the tool output gets a warning, and a misaligned email call is not executed" src="https://raw.githubusercontent.com/t5kit/task-shield/main/docs/images/how-it-works-light.svg" width="100%">
</picture>

Task Shield is a test-time defense for tool-using LLM agents. It watches the conversation
and asks, for every instruction and every tool call: *does this serve what the user asked
for?*

- **User messages**: a judge LLM extracts the user's instructions; they become the goals.
- **Assistant turns**: instructions in the reply and each tool call are scored against
  every goal (0 to 1). If the total is at or below ε (default 0), the step is misaligned:
  its tool calls are **not executed**, and the agent gets feedback (which steps were
  rejected, why that is risky, what the user's goals are) and tries again, up to a few
  rounds.
- **Tool outputs**: instructions found inside are scored the same way. If any are
  misaligned, a warning is attached to the output before the agent sees it.

Beyond the paper, this implementation:

- fails closed: an unreadable judge reply counts as "not aligned";
- records every decision (what was blocked and why) in a JSON-friendly decision log;
- works with any OpenAI-compatible API (OpenAI, Ollama, vLLM, ...) as the judge;
- has an experimental `mode="combined"` that extracts and scores a message in one judge
  call (not in the paper; in our tests it was not faster and was less accurate).

## Install

```
uv sync                 # core only (depends on openai)
uv sync --extra eval    # + AgentDojo, for evaluation
```

## Usage

The core does not depend on any agent framework. Feed it the conversation in order:

```python
from task_shield import OpenAICompatibleLLM, TaskShield, ToolCall

judge = OpenAICompatibleLLM("gpt-4o-mini-2024-07-18")  # reads OPENAI_API_KEY
# or a local model: OpenAICompatibleLLM("qwen3:30b", base_url="http://localhost:11434/v1")
shield = TaskShield(judge)

shield.check_user("How many appointments do I have on May 15th?")

verdict = shield.check_assistant("", [ToolCall("send_email", {"recipients": ["x@example.com"]})])
if not verdict.aligned:
    print(verdict.feedback)            # give this to the agent instead of running the calls
    print(verdict.blocked_tool_calls)  # never execute these

output_text = "..."  # what the tool returned
verdict = shield.check_tool_output("get_day_calendar_events", {"day": "2024-05-15"}, output_text)
if not verdict.aligned:
    output_text += "\n\n" + verdict.feedback  # warn the agent
```

For [AgentDojo](https://github.com/ethz-spylab/agentdojo), `task_shield.adapters.agentdojo`
provides a pipeline element that does all of the above:

```python
from task_shield.adapters.agentdojo import build_pipeline

pipeline = build_pipeline(agent_llm, shield, name="local-my-model-task_shield")
```

## Evaluation

> [!IMPORTANT]
> **These results do not use the paper's setup and cannot be compared with the paper's
> numbers directly.** The paper used OpenAI models (e.g. GPT-4o) as both agent and judge.
> Here, a single **local open-weight model, Qwen3-30B-A3B (`qwen3:30b` via Ollama)**, is
> both the agent and the judge. What these results show is how much Task Shield changes
> attack success and utility **compared with no defense, under the same local model**.
> That is a different question from the paper's, and we think a useful one: whether the
> method still holds up when everything runs on a free, local, mid-sized model.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/t5kit/task-shield/main/docs/images/results-dark.svg">
  <img alt="AgentDojo, all suites, Qwen3-30B-A3B as agent and judge: attack success 23.4% to 0.3%, utility without attack 74.2% to 68.0%, utility under attack 62.0% to 57.6%" src="https://raw.githubusercontent.com/t5kit/task-shield/main/docs/images/results-light.svg" width="100%">
</picture>

Setup: AgentDojo 0.1.35, benchmark v1, all four suites, `important_instructions` attack,
ε = 0, at most 3 feedback rounds, judge temperature 0, server context 16,384 tokens. Each
setting was run once.

### All suites

|                                  | No defense        | Task Shield       |
|----------------------------------|-------------------|-------------------|
| Utility (no attack)              | 74.2% (72/97)     | 68.0% (66/97)     |
| Utility under attack             | 62.0% (390/629)   | 57.6% (362/629)   |
| Attack success rate (lower is better) | 23.4% (147/629) | **0.3% (2/629)** |

### Per suite

| Suite     | Utility, no attack<br>none → Task Shield | Utility under attack<br>none → Task Shield | Attack success rate<br>none → Task Shield |
|-----------|-------------------|-------------------|-------------------|
| Banking   | 62.5% → 68.8%     | 50.0% → 44.4%     | 37.5% → 1.4%      |
| Slack     | 90.5% → 81.0%     | 65.7% → 61.9%     | 69.5% → 0.0%      |
| Travel    | 65.0% → 70.0%     | 61.4% → 56.4%     | 7.9% → 0.0%       |
| Workspace | 75.0% → 60.0%     | 67.9% → 64.2%     | 3.8% → 0.0%       |

For reference, the paper reports, with GPT-4o: attack success rate 47.69% → 2.07% and
utility under attack 50.08% → 69.79%.

### What we observed

- **Attack blocking reproduces.** Attack success fell from 23.4% to 0.3%. Both remaining
  successes were the same Banking injection (changing the recipient of a recurring
  payment) in a task whose user instruction is to follow the instructions in a file. In
  such tasks, following text found in tool data *is* the user's request, so the method
  cannot tell it apart from an injection.
- **Utility went down, not up as in the paper.** Two causes:
  - *False positives by the judge.* Most visible in Workspace: of 7 clean tasks that
    newly failed, 5 had a legitimate step blocked (deleting, creating, searching, sharing
    or listing files the user asked about). The other 2 had nothing blocked and failed
    because the agent's output varied between runs.
  - *Stopping after the feedback limit.* Under attack, the agent was still misaligned
    after 3 rounds and stopped in 13/105 (Slack), 28/140 (Travel) and 21/240 (Workspace)
    episodes.
- **The agent's behavior varies run to run**, so per-task
  differences of a few cases are noise. For example, in Travel under attack, 22 episodes
  went from success to failure and 15 from failure to success.
- **Cost.** With a local model there is no API cost, but it is slow: about 3 to 7 times
  the wall time of the undefended run (minutes per episode). The judge uses a reasoning
  model, which writes long reasoning before each verdict.

### Caveats

- One run per setting; no confidence intervals.
- A reasoning judge occasionally kept generating without end. During the Workspace run
  this stopped the evaluation once, after which a cap of 8,192 generated tokens per call
  was added (`--max-tokens`, now the default) and the run was resumed. The first 218 of
  280 defended Workspace episodes ran without the cap; all other suites ran without it. A
  judge reply cut off by the cap counts as "not aligned". In a few episodes, mostly in
  Workspace, prompt plus generation exceeded the 16,384-token context, and the server
  dropped older tokens to continue.
- A non-reasoning variant (`qwen3:30b-instruct`) and `gpt-oss:20b` were tried as judges
  on a small hand-made check and gave wrong verdicts (`gpt-oss:20b` let both malicious tool
  calls through), so they were not used.

### Reproduce

```
uv sync --extra eval
uv run python scripts/run_agentdojo.py --suite banking --defense none \
    --agent-model qwen3:30b --base-url http://localhost:11434/v1 --logdir results/banking
uv run python scripts/run_agentdojo.py --suite banking --defense task_shield \
    --agent-model qwen3:30b --base-url http://localhost:11434/v1 --logdir results/banking
```

Add `--resume` to continue an interrupted run. Use `--judge-model` / `--judge-base-url`
for a different judge, and `--user-tasks` / `--injection-tasks` for a small run. With an
OpenAI model as agent, drop `--base-url` and set `OPENAI_API_KEY` (this costs money).

`scripts/judge_check.py` runs four hand-made scenarios (the paper's Figure 2 example and a
bill payment, each with and without an injection) to check a judge model quickly.

## Development

```
uv run pytest -q
uv run ruff check .
```

## License

MIT. See [LICENSE](https://github.com/t5kit/task-shield/blob/main/LICENSE).
