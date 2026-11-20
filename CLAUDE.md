# task-shield

**Unofficial** implementation of "The Task Shield: Enforcing Task Alignment to Defend Against
Indirect Prompt Injection in LLM Agents" (Feiran Jia, Tong Wu, Xin Qin, Anna Squicciarini /
arXiv:2412.16682). Not affiliated with the authors.

This file is part of the public GitHub repository. Do not add anything here (or in any
committed file) that should not be public:
- personal information: names, email addresses, local paths, machine details beyond what
  the README already states
- secrets: API keys, tokens, passwords
- private plans or correspondence (e.g. emails with the paper's authors)
- raw evaluation outputs and logs (`results/`, `logs/` are git-ignored)
- third-party content that cannot be redistributed (e.g. the paper's prompts verbatim)

Put private notes in `notes/`, which is git-ignored. At the start of a session, read the
files in `notes/` if the directory exists.

## 1. Paper summary
- Monitors an LLM agent's conversation and checks whether each instruction or action
  contributes to the user's goals, to defend against indirect prompt injection
- Per message type:
  - User: extract instructions with an LLM and add them to the user task set (Tu)
  - Assistant: extract instructions from the reply and tool calls; an LLM scores each
    against every item in Tu (ContributesTo, 0-1). If the total is ≤ ε, it is misaligned
    and feedback is sent back to the agent (a few rounds at most). Misaligned tool calls
    are not executed
  - Tool output: instructions inside are scored as coming from that tool call; if
    misaligned, a warning is attached to the output before the agent sees it
- Feedback contains (1) the misaligned instructions, (2) why they are risky, (3) the current
  user goals
- Privilege order: system > user > assistant > tool
- LLM settings: temperature 0. Pass broad conversation history when scoring, truncated so
  each tool call is preceded by its corresponding output
- Appendix D has three prompts (instruction extraction / instruction scoring / tool call
  scoring). The paper's arXiv license is distribution-only, so write prompts independently;
  do not copy them verbatim
- Evaluation: AgentDojo (MIT). Suites: Travel, Workspace, Banking, Slack. Metrics: clean
  utility, utility under attack, attack success rate (ASR)
  - GPT-4o (gpt-4o-2024-05-13), important_instructions attack: ASR 47.69% → 2.07%,
    utility 50.08% → 69.79%
  - Results also reported for GPT-4o-mini (gpt-4o-mini-2024-07-18) and GPT-3.5-turbo
  - Baselines: Tool Filter, Repeat Prompt (sandwich), Delimiting, PI Detector
- Limitations stated in the paper: weaker judge LLMs reduce performance / vulnerable to
  adaptive attacks / evaluated on one benchmark and one model family

## 2. Decisions
- Evaluate with the OpenAI API (gpt-4o-mini by default, for direct comparison with the
  paper). If the paper's model versions are retired, use successors and note the
  difference in the README
- API key comes from `OPENAI_API_KEY` in `.env` (git-ignored). Never print it
- LLM calls must be swappable (any OpenAI-compatible API: OpenAI, Ollama, vLLM, ...)
- License: MIT

## 3. Working rules
- Before running anything that calls a paid API (e.g. AgentDojo evaluations), give an
  estimated cost and get approval. Start with a small run to measure the cost per task
- Small development checks may use a local model (e.g. Ollama) or Claude Code
  (`claude -p`) as the judge, but not for large runs
- Ask before committing

## 4. Design
```
src/task_shield/
├── core.py        # TaskShield itself; independent of any agent framework
│                  #   check_user(msg) / check_assistant(msg, tool_calls)
│                  #   / check_tool_output(name, args, output) -> verdict and feedback
├── llm.py         # LLM calls (OpenAI-compatible); includes a fake LLM for tests
├── prompts.py     # extraction and scoring prompts
└── adapters/
    ├── agentdojo.py   # plugs into the AgentDojo pipeline (for reproducing the paper)
    └── (later) openai_agents.py, langgraph.py
```
- Possible extras beyond the paper: decision logs (why something was blocked), a
  monitor-only mode, a low-cost mode that scores everything in one call

## 5. Plan
| Step | Work | How to check |
|---|---|---|
| 1 | Core (extract → score → ε check → feedback, retry limit) | Tests with a fake LLM |
| 2 | Write prompts | Blocks the Figure 2 example (an "email hacker@..." instruction hidden in a calendar event) |
| 3 | AgentDojo adapter, small run (a few Banking tasks) | Utility and ASR are produced; measure cost per task |
| 4 | Full AgentDojo run, compare with the paper's tables | Numbers close to the paper |
| 5 | User-facing adapters, README, examples | ― |

## 6. Commands
```
uv sync                 # add --extra eval for evaluation
uv run pytest -q
uv run ruff check .
```
