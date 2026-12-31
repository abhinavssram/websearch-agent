# AI Agent Evals (ReAct)

A small async LangGraph ReAct agent (using **Grok 4.7** / `x-ai/grok-4.7` via OpenRouter) built to learn and practice production-style agent evaluation. It includes parallel tool execution (`search_web`, `fetch_url`, `hacker_news`), session-scoped URL deduplication, a tool-call budget with a graceful `force_answer` fallback, and an eval harness with deterministic checks, LLM-as-a-Judge, token/cost tracking, and `pass@k` / `pass^k` reporting.

## Setup

**Requirements:** Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Create a `.env` file in the project root:

```env
OPEN_ROUTER_API=your_api_key_here
WXT_OPENROUTER_MODEL=x-ai/grok-4.7
LLM_BASE_URL=https://openrouter.ai/api/v1   # optional
```

## Run the Agent

Interactive mode:

```bash
uv run python -m src.app
```

Single prompt mode:

```bash
uv run python -m src.app "Give me today's top news from Hacker News"
```

Conversation logs are saved to `logs/`.

## Run Evals

Fast local run (`k=1`):

```bash
uv run python evals/run_eval.py
```

Reliability run (`k=3` with `pass@3` / `pass^3` chart):

```bash
uv run python evals/run_eval.py --k 3
```

Eval tasks live in `evals/tasks.jsonl`, and results (traces, checks, judge reasons, tokens, and cost) are saved to `evals/results/`.
