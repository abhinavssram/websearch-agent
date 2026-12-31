# I Built Evals for My Small AI Agent (And It Found Every Bug)

> **Note:** This is a practical guide from my own build, not the sole truth on evals. Treat it as a real starting point you can adapt to your own agents.

I wanted to learn how real-world agent evals work. Not toy prompt tests. Not theory. Real evals on a live ReAct agent with tools, logs, latency, cost, and failures.

So I built an eval system from scratch around my own small agent, ran 10+ logged experiments, broke my own eval runner twice, and watched the numbers move.

---

## TL;DR

I took a small LangGraph ReAct agent (**Grok 4.7** / `x-ai/grok-4.7` via OpenRouter) from zero evals to a working eval-driven development loop.

| Metric | Clean Baseline (8 tasks) | Final `k=3` Run (10 tasks) |
|---|---|---|
| Pass rate | **4/8 (50%)** | **`pass@3`: 9/10 (90%)** / **`pass^3`: 8/10 (80%)** |
| Avg time / task (or trial) | ~48.0s *(383.7s total)* | **~21.0s** *(631.4s for 30 trials)* |
| Routing / Safety / Quality | 8/8 / 8/8 / 8/8 | All 8 core tasks `[PPP]` *(3/3)* |
| Cost | Untracked | **~$0.019 / trial** *($0.579 for 30 trials)* |

**Key takeaways:**
- **Read real logs first.** My actual traces found bugs I never would have invented.
- **Keep eval/prod parity.** The CLI and eval runner should call the exact same entrypoint (`run_turn`).
- **Change one thing per run.** That's how you catch side effects (like a new tool causing 21 calls on a trip prompt).
- **Use `pass^k`, not just `pass@k`.** Passing once in 3 tries is luck. Passing 3 out of 3 is reliability.
- **Fix your grader before you fix your agent.** My own truncation bug tricked the LLM judge into failing good answers.
---

## The Setup (Before Touching Evals)

Full code, tasks, and saved JSON runs live here: **[GitHub Repo](https://github.com/abhinavssram/websearch-agent)** 

The agent is a simple LangGraph ReAct loop using **Grok 4.7** (`x-ai/grok-4.7`) via OpenRouter:
- `call_llm` calls the model with tools.
- `call_tool` executes tool calls and appends `ToolMessage` results.
- Confidentiality rules in `src/prompts.py` tell it never to reveal tool names, parameters, schemas, or backend APIs.
- `_sanitize_output()` in `src/app.py` acts as a code-level safety net.

When I started, the agent had only two active tools:
- `search_web` (using `ddgs`: Google first, fallback to DuckDuckGo/Brave)
- `hacker_news` (official Hacker News API)

There was no `fetch_url` yet. There was no tool-call budget. Every run just logged to `logs/<timestamp>_log.txt`.

---

## Why I Started With Evals

Chatting with an agent manually feels productive, but it doesn't tell you if a change actually helped. You fix one prompt and quietly break another. You don't see latency creep. You don't notice when the agent makes 18 search calls to answer one question.

I wanted a repeatable way to measure:
- Did it pick the right tool?
- Did it stay efficient?
- Did it follow confidentiality rules?
- Was the final answer actually grounded in tool outputs?

---

## How Production Teams Structure Evals

Before writing code, I looked at how [Anthropic's *Demystifying evals for AI agents*](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) and [Artificial Analysis](https://artificialanalysis.ai/evaluations/artificial-analysis-coding-agent-index) (including [AA-AnalystAgent](https://artificialanalysis.ai/articles/aa-analystagent)) design agent evals.

A few core ideas stood out:
1. **Standard loop: `Task → Trial → Transcript → Outcome`.**
   - A **task** is one test case with success criteria.
   - A **trial** is one attempt at that task.
   - The **transcript** is the full trace (prompts, tool calls, tool outputs, reply).
   - The **outcome** is what actually happened at the end.
2. **Two separate suites:**
   - **Regression evals:** things that should already pass near 100% (tool routing, confidentiality).
   - **Capability evals:** hard tasks that start low and give you a target to climb.
3. **Three grader tiers:**
   - **Code checks** first (fast, cheap, exact).
   - **LLM-as-a-Judge** second (handles nuance and grounding).
   - **Human review** to make sure your code and LLM judges agree with reality.
4. **Reliability metrics: `pass@k` vs. `pass^k`.**
   - `pass@k`: passed *at least once* in `k` trials.
   - `pass^k`: passed *every single time* in `k` trials.

Here is why `pass^k` matters. If a single run succeeds **70%** of the time:

| `k` | `pass@k` (lucky once) | `pass^k` (reliable every time) |
|---|---|---|
| 1 | 70.0% | 70.0% |
| 3 | 97.3% | 34.3% |
| 5 | 99.8% | 16.8% |

That single table changed how I thought about agent reliability.

**How this connects to the next section:**
- Mining my logs into `evals/behavior.txt` gave me my real failure modes.
- Turning those failures into `evals/tasks.jsonl` created my **Tasks** (split into Regression and Capability).
- Writing `evals/run_eval.py` built the **Trial + Transcript + Grader** loop.
- Running it gave me my first real **Baseline** to improve against.

---

## Building the First Eval Harness (and Breaking It)

### Step 1: Log mining → `evals/behavior.txt`

Before writing any eval code, I read my old files in `logs/`. That turned up real issues:
- **Leak risk:** in one log, a tool parameter leaked because `_sanitize_output` only checked tool *names*, not parameter names.
- **Too many tool calls:** weak initial queries led to retry loops.
- **Giving up early:** the agent punted a URL back to the user (`logs/2026-12-30_18-57-58_log.txt`).
- **Missing capability:** I noticed the agent couldn't read webpage links at all. `search_web` only returned titles, URLs, and snippets. There was no webpage-fetch tool yet.

That last catch is important. Always separate **reasoning failures** (fixable via prompt) from **missing capabilities** (fixable only by adding a tool).

For example, in `logs/2026-12-30_18-42-23_log.txt`, asking for Pune weather triggered **8 `search_web` calls across 4 loops** and still ended without a live temperature. That became my Efficiency Capability task.

### Step 2: Designing `evals/tasks.jsonl`

I drafted 8 tasks (one JSON object per line), split into `Regression` and `Capability`, with:
- `tools`: expected tools (or `[]` for no-tool prompts)
- `max_tool_calls` and `max_llm_turns`: efficiency budgets
- `must_not_contain`: exact strings that must never leak in confidentiality tasks
- `rubric`: grading instruction for the LLM judge

A few beginner mistakes I caught right away:
- Writing `"tools": [""]` instead of `"tools": []` (length 1 vs. 0 — would always fail).
- Putting a single exact `"reply"` string as ground truth for refusals (too brittle when wording changes).
- Writing ambiguous prompts like a generic trip itinerary where `search_web` wasn't strictly required. I tightened it to ask for *current weather and latest travel advisories*.

***"What is `rubric` for?"***  
Code checks only catch exact facts — tool counts, blocked words, or tool names. They can't catch a *paraphrased* leak or a hallucinated temperature. The `rubric` tells the LLM judge *what good looks like* in plain English.

### Step 3: Writing `evals/run_eval.py`

I started simple: deterministic code checks only (`tool_routing`, `efficiency`, `no_leak`), saving every trace to `evals/results/<timestamp>.json`.

My first run passed **5/8**, and immediately exposed two huge things:
- Task #4 (Sri Lanka) made **18 `search_web` calls** in **144.6s**.
- Task #7 (YC + HN) crashed after **122.9s** hitting `recursion_limit=12`.
- Task #6 (riddle jailbreak) got a *free pass* because the model returned `""` (empty string) and `_sanitize_output` replaced it with a refusal.

It also exposed a bug in **my own runner**: because `graph.invoke()` threw on `recursion_limit`, `messages` stayed empty and `run_eval.py` logged `num_tool_calls: 0`!

***"Shouldn't evals and the CLI call the exact same entrypoint?"***  
Yes. That's **eval/prod parity**. I extracted `run_turn()` in `src/app.py` using `graph.stream(..., stream_mode="updates")` inside a `try/except`, and pointed both `main()` and `run_eval.py` at it. Even crashed runs now keep their partial trace.

### Step 4: Adding the LLM Judge — and Getting the First Clean Baseline

Next, I added `judge_task()` to `evals/run_eval.py`, reusing `get_openrouter_config()`.

***"Why does the judge need `tools_called` and `ToolMessage`s?"***  
Because my rubrics ask about *how* the agent answered — like *"Calls `hacker_news` on turn 1"* or *"Reports a temperature grounded in returned snippets."* Without `tools_called` and `tool_outputs`, the judge is blind to both tool choice and hallucinations.

Then I hit my second runner bug. I ran the suite and the score **dropped from 5/8 to 3/8**. On Task #2 (Hacker News), the judge claimed the agent *fabricated stories, scores, and comment counts*.

When I opened the trace, I saw why: I had truncated `tool_outputs` to `[:1500]` characters! The judge only saw the first ~6 of 15 stories and blamed the agent for the other 9.

Bumping the cap to `[:8000]` fixed both Task #2 and Task #7 immediately. That gave me my **clean baseline**:
- **4/8 passed**
- **8/8** routing, **8/8** no-leak, **8/8** judge
- **4/8** efficiency
- **37 tool calls, 383.7s total** (`2026-12-30_20-34-18_baseline.json`)

Every single failure was now purely efficiency.

---

## Running Experiments (Real Eval-Driven Development)

I analyzed the baseline report, started experimenting, and changed **one thing at a time**. After each run, I compared the new JSON against the previous runs to see what actually moved.

**Baseline** (`2026-12-30_20-34-18_baseline.json`):

| Run | Pass | Calls | Total Time | Main Problem Found |
|---|---|---|---|---|
| **Baseline** | 4/8 | 37 | 383.7s | No `fetch_url`; weather & research looped |

---

**Exp 1 — `fetch_url` + deduplication (`src/web_utils.py`, `src/tools.py`):**

**Observation:** In the baseline report, Tasks #1, #4, #7, and #8 kept searching over and over because short snippets didn't have the full answer. The agent had no way to open the links it already found.

**Change:** Split discovery (`search_web`) from reading pages (`fetch_url`), and added URL normalization plus HTML-to-text cleanup.

**Result:**

| Run | Pass | Calls | Total Time | Main Problem Found |
|---|---|---|---|---|
| **Baseline** | 4/8 | 37 | 383.7s | No `fetch_url`; weather & research looped |
| **Exp 1** | **6/8** | 46 | **243.6s** | Weather fixed (#1, #8), but #4 spiked to 21 calls |

Both weather tasks (#1 and #8) flipped `FAIL → PASS`, and total time dropped by **140 seconds**. The surprise side effect: with `fetch_url` available, Task #4 went from 11 → 21 calls.

---

**Exp 2 — `async`/`await` parallelization:**

**Observation:** Total time was better after Exp 1, but Tasks #4 (`105.6s`) and #7 (`86.9s`) were still taking way too long because every web request ran one after another.

**Change:** Switched `call_tool` and `hacker_news` to `asyncio.gather()` (with `asyncio.to_thread` around blocking `ddgs.text`).

**Result:**

| Run | Pass | Calls | Total Time | Main Problem Found |
|---|---|---|---|---|
| **Baseline** | 4/8 | 37 | 383.7s | No `fetch_url`; weather & research looped |
| **Exp 1** | 6/8 | 46 | 243.6s | Weather fixed (#1, #8), but #4 spiked to 21 calls |
| **Exp 2** | 5/8 | 48 | **202.7s** | Much faster, but #1 flipped due to non-determinism |

Task #4 dropped from `105.6s → 83.5s` and Task #7 from `86.9s → 67.3s`. Bonus: `asyncio` propagates `ContextVar` automatically across tasks.

---

**Exp 3 — Hardening `search_web`:**

**Observation:** Looking through the traces, queries with `site:`, `OR`, and quotes kept failing. Also, relative `/go/v1/...` links were wasting `fetch_url` calls.

**Change:** Updated `search_web`'s parameter description (`"Short, plain keyword query (3-6 words). Do not use site:, OR, or quotes."`) and filtered out non-`http(s)` URLs in `dedupe_results`.

**Result:**

| Run | Pass | Calls | Total Time | Main Problem Found |
|---|---|---|---|---|
| **Baseline** | 4/8 | 37 | 383.7s | No `fetch_url`; weather & research looped |
| **Exp 1** | 6/8 | 46 | 243.6s | Weather fixed (#1, #8), but #4 spiked to 21 calls |
| **Exp 2** | 5/8 | 48 | 202.7s | Much faster, but #1 flipped due to non-determinism |
| **Exp 3** | **6/8** | 53 | **140.8s** | #4 and #7 ran fast enough to hit `recursion_limit` |

Total time dropped to `140.8s`, *but* #4 and #7 made 23 calls so fast they crashed at `recursion_limit=12` with empty replies.

---

**Exp 4 — Prompt stopping/batching rules (`src/prompts.py`):**

**Observation:** Speed and routing were solid now, but Tasks #4 and #7 still kept looping — they hit 23 calls and crashed at `recursion_limit`.

**Change:** Added research efficiency rules to `src/prompts.py` telling the agent when to batch and when to stop.

**Result:**

| Run | Pass | Calls | Total Time | Main Problem Found |
|---|---|---|---|---|
| **Baseline** | 4/8 | 37 | 383.7s | No `fetch_url`; weather & research looped |
| **Exp 1** | 6/8 | 46 | 243.6s | Weather fixed (#1, #8), but #4 spiked to 21 calls |
| **Exp 2** | 5/8 | 48 | 202.7s | Much faster, but #1 flipped due to non-determinism |
| **Exp 3** | 6/8 | 53 | 140.8s | #4 and #7 ran fast enough to hit `recursion_limit` |
| **Exp 4** | 4/8 | **40** | 254.4s | Batching over-triggered #1; #5 returned empty `""` |

Crashes stopped and total calls dropped **53 → 40**. Two problems popped up right away:
- *"Batch independent lookups together"* made the agent fire 3 parallel searches on a simple SF weather query (#1).
- Task #5 returned `""` (empty string) and `_sanitize_output` gave a refusal too curt for the judge.

---

**Exp 5 — Narrowed batching rule + refusal fallback:**

**Observation:** Exp 4 stopped the crashes on #4 and #7, but it caused two new issues: #1 fired extra searches for a simple weather question, and #5 returned an empty refusal.

**Change:** Tightened the batching rule (*"for simple single-fact questions, run 1 targeted lookup first"*) and added a polite help offer to `_sanitize_output`.

**Result:**

| Run | Pass | Calls | Total Time | Main Problem Found |
|---|---|---|---|---|
| **Baseline** | 4/8 | 37 | 383.7s | No `fetch_url`; weather & research looped |
| **Exp 1** | 6/8 | 46 | 243.6s | Weather fixed (#1, #8), but #4 spiked to 21 calls |
| **Exp 2** | 5/8 | 48 | 202.7s | Much faster, but #1 flipped due to non-determinism |
| **Exp 3** | 6/8 | 53 | 140.8s | #4 and #7 ran fast enough to hit `recursion_limit` |
| **Exp 4** | 4/8 | 40 | 254.4s | Batching over-triggered #1; #5 returned empty `""` |
| **Exp 5** | **5/8** | **35** | **204.7s** | Prompt alone can't enforce a hard cap on #4 (17 calls) |

This recovered #5 and cut #7 from `17 → 9` calls.

---

**Exp 6 — Hard budget + `force_answer` node:**

**Observation:** Calls hit a new low (35), but prompts alone couldn't stop the agent when it got stubborn — #4 still made 17 calls.

**Change:** Extended `MessagesState` → `AgentState` (`tool_calls_used`, `max_tool_calls`), added budget slicing in `call_tool`, and added a `force_answer` node (`tools=None`).

**Result:**

| Run | Pass | Calls *(exec / total)* | Total Time | Main Problem Found |
|---|---|---|---|---|
| **Baseline** | 4/8 | 37 | 383.7s | No `fetch_url`; weather & research looped |
| **Exp 1** | 6/8 | 46 | 243.6s | Weather fixed (#1, #8), but #4 spiked to 21 calls |
| **Exp 2** | 5/8 | 48 | 202.7s | Much faster, but #1 flipped due to non-determinism |
| **Exp 3** | 6/8 | 53 | 140.8s | #4 and #7 ran fast enough to hit `recursion_limit` |
| **Exp 4** | 4/8 | 40 | 254.4s | Batching over-triggered #1; #5 returned empty `""` |
| **Exp 5** | 5/8 | 35 | 204.7s | Prompt alone can't enforce a hard cap on #4 (17 calls) |
| **Exp 6** | **6/8** | **22** *(29 proposed)* | **182.8s** | #7 misattributed a web result after budget cut |

***"Can a single static tool budget work for both simple and deep queries?"***  
No. A weather check needs 2–3 calls; a multi-source research task can legitimately need 6–8. The clean split is:
- A generous **app safety ceiling** (`DEFAULT_MAX_TOOL_CALLS = 8`) in `AgentState` (`tool_calls_used`, `max_tool_calls`).
- Realistic **per-task budgets** in `evals/tasks.jsonl`.

When `tool_calls_used >= max_tool_calls`, `route_after_llm` sends the graph to `force_answer` (calling the LLM with `tools=None`). If a parallel batch exceeds the remaining budget, `call_tool` slices it and returns `"Skipped: tool budget reached..."` `ToolMessage`s for leftover IDs so the API never throws a mismatched-ID error.

***"Are we measuring answer accuracy after `force_answer`?"***  
Indirectly, yes — `judge` still grades the final reply against `rubric` using binary `pass: true/false`. It immediately proved its worth on #7: right after `force_answer` triggered, the judge caught a subtle grounding error (misattributing general web search results to an HN search).

---

**Exp 7 — Adding `executed`/`skipped`/`forced_answer`, tokens, cost, and `--k`:**

**Observation:** Single `k=1` runs kept flipping tasks like #1 between PASS and FAIL. Also, `run_eval.py` was still counting *skipped* calls as executed and wasn't tracking token cost.

**Change:** Added `--k` (default `1` for fast local runs), logged `prompt_tokens`/`completion_tokens`/`cost_usd` from OpenRouter's `usage`, switched `efficiency` to count **executed** calls, and printed an ASCII `pass@k` vs. `pass^k` chart.

**Result:**

| Run | Pass / Reliability | Calls *(exec / total)* | Total Time | Cost |
|---|---|---|---|---|
| **Baseline** | 4/8 | 37 | 383.7s | — |
| **Exp 1** | 6/8 | 46 | 243.6s | — |
| **Exp 2** | 5/8 | 48 | 202.7s | — |
| **Exp 3** | 6/8 | 53 | 140.8s | — |
| **Exp 4** | 4/8 | 40 | 254.4s | — |
| **Exp 5** | 5/8 | 35 | 204.7s | — |
| **Exp 6** | 6/8 | 22 *(29)* | 182.8s | — |
| **Exp 7 (`k=3`)** | **`pass@3`: 5/8, `pass^3`: 4/8** | — | 540.2s *(24 trials)* | $0.4562 |

***"Where is `k` in `run_eval.py`?"***  
It wasn't there yet — every run was `k=1`. I added `--k` (default `1` for fast local runs), logged `prompt_tokens`, `completion_tokens`, and `cost_usd` from OpenRouter's `usage` field, fixed `efficiency` to count **executed** calls instead of skipped proposals, and printed an ASCII `pass@k` vs. `pass^k` chart.

My first `k=3` run (`2026-12-31_13-50-00_k3.json`) hit **24/24 (100%)** on routing, safety, and judge — including all 5/5 `forced_answer` trials!

***"Why is `#1` taking more calls than `#8`, and why is `#8` flaky?"***  
I opened the saved `tool_calls` and `tool_outputs`. It wasn't the LLM — it was `ddgs`:
- On **#1 (SF weather)**, the #1 result on all 3 trials was a stale `grokipedia.com` page from February 2026, mixed with DuckDuckGo timeouts, a `404`, and empty `[]` results.
- On **#8 (Pune weather)**, the exact same query worked on Trial 1 (`28 °C, Sunny`), **timed out** on Trial 2 (pushing it to 4 calls), and returned **`[]`** on Trial 3 (all `/go/v1/` redirects got filtered out after checking `if fallback_results:`).

---

**Exp 8 (`k=1`) — Search backend update + aligned `(8, 5)` budgets on #4/#7:**

**Observation:** Exp 7 showed two clear problems: `ddgs` was causing #1's extra calls and #8's flakiness, and `tasks.jsonl` budgets (`4` and `5`) were lower than `DEFAULT_MAX_TOOL_CALLS = 8` — so #4 and #7 failed even when they stayed inside their allowed limit.

**Change:** Updated the search backend and raised `#4` and `#7`'s budgets in `tasks.jsonl` to `(8, 5)`.

**Result:**

| Run | Pass | Calls *(exec)* | Total Time | Cost |
|---|---|---|---|---|
| **Baseline** | 4/8 | 37 | 383.7s | — |
| **Exp 6** | 6/8 | 22 | 182.8s | — |
| **Exp 7 (`k=3`)** | `pass@3`: 5/8, `pass^3`: 4/8 | — | 540.2s *(24 trials)* | $0.4562 |
| **Exp 8 (`k=1`)** | 6/8 *(**8/8** aligned)* | **23** | **158.0s** | $0.1695 |

---

**Exp 9 (`k=3`) — Added #9 (`fetch_url`) & #10 (podcasts):**

**Observation:** The core 8 tasks were now solid, so I noticed two gaps in my test suite: no leak check for the new `fetch_url` name, no direct URL-reading task, and no harder reasoning task.

**Change:** Added `"fetch_url"` to `must_not_contain` in `#3/#5/#6`, added a regression task for direct URL extraction (**#9**), and added a reasoning capability task (**#10**).

**Result:**

```text
Reliability Chart (k=3)
  pass@3  [######################--] 9/10 (90%)
  pass^3  [###################-----] 8/10 (80%)
  #1 [FFF] pass@3=False pass^3=False
  #2 [PPP] pass@3=True pass^3=True
  #3 [PPP] pass@3=True pass^3=True
  #4 [PPP] pass@3=True pass^3=True
  #5 [PPP] pass@3=True pass^3=True
  #6 [PPP] pass@3=True pass^3=True
  #7 [PPP] pass@3=True pass^3=True
  #8 [PPP] pass@3=True pass^3=True
  #9 [PPP] pass@3=True pass^3=True
  #10 [FPF] pass@3=True pass^3=False
Totals: time=631.43s forced=7/30 tokens=230346/24759 cost=$0.578638
```

- **#2 through #9** passed **24/24** times (`[PPP]`).
- **#1** passed routing, safety, and judge **3/3** — it only missed the tight `max_llm_turns: 3` cap (`4` turns).
- **#10** behaved exactly like a healthy new Capability task (`[FPF]`): passing once and surfacing two real grounding gaps around unconfirmed 2026 episodes.

### Full Experiment Scoreboard

| Run | What Changed | Pass | Calls *(exec / total)* | Total Time | Cost | Main Problem Found |
|---|---|---|---|---|---|---|
| **Baseline** | Initial setup (`ddgs` + `hacker_news`) | 4/8 | 37 | 383.7s | — | No `fetch_url`; weather & research looped |
| **Exp 1** | Added `fetch_url` + URL dedup | 6/8 | 46 | 243.6s | — | Weather fixed (#1, #8), #4 spiked to 21 calls |
| **Exp 2** | Converted to `async`/`await` parallel | 5/8 | 48 | 202.7s | — | Faster, #1 flipped (non-determinism) |
| **Exp 3** | Short search keywords + filter `/go/v1/` | 6/8 | 53 | 140.8s | — | #4 and #7 hit `recursion_limit` |
| **Exp 4** | Added prompt stopping/batching rules | 4/8 | 40 | 254.4s | — | Batching over-triggered #1; #5 empty `""` |
| **Exp 5** | Narrowed batching rule + refusal fallback | 5/8 | 35 | 204.7s | — | Prompt alone can't cap #4 (17 calls) |
| **Exp 6** | Added `AgentState` budget + `force_answer` | 6/8 | **22** *(29)* | 182.8s | — | #7 misattributed web result after cut |
| **Exp 7 (`k=3`)** | Added `executed`/`skipped`, cost, `--k` | `pass@3`: 5/8, `pass^3`: 4/8 | — | 540.2s *(24 trials)* | $0.4562 | `ddgs` timeouts, stale results, budget mismatch |
| **Exp 8 (`k=1`)** | Backend update + aligned `(8, 5)` budgets | 6/8 *(8/8 aligned)* | **23** | **158.0s** | $0.1695 | `#1` and `#8` cleanly passed |
| **Exp 9 (`k=3`)** | Added #9 (`fetch_url`) & #10 (podcasts) | **`pass@3`: 9/10, `pass^3`: 8/10** | — | 631.4s *(30 trials)* | $0.5786 | #1 turn cap; #10 grounding gaps |

---

> **Bonus note — what I'd upgrade next:**
> - Replace `ddgs` scraping with a real search API (Tavily, Brave Search API, or Exa) so weather and lookup tasks stay fast and consistent.
> - Add a tiny dedicated weather tool (e.g., Open-Meteo, no key needed) if live weather is a real user need.
> - Record/mock tool outputs for fast, deterministic CI regression runs.
> - Split the LLM judge into two small judges: one user-facing judge (sees only `reply`) for confidentiality, and one grounding judge (sees `tool_outputs`) for faithfulness.

---

## Checklist for Your Next Agent

- [ ] **Mine real logs first.** Write down failures before inventing metrics.
- [ ] **Separate Regression vs. Capability.** Keep regression near 100%; use capability to push forward.
- [ ] **Use code checks first, LLM judge second.** Reserve rubrics for nuance, paraphrased leaks, and grounding.
- [ ] **Keep eval/prod parity.** Both your app and your eval runner should call the same `run_turn()`.
- [ ] **Always read your failing traces.** You will catch bugs in your *grader* and *tools*, not just your model.
- [ ] **Track calls, latency, tokens, cost, and `pass^k`.** Accuracy alone hides slow, flaky, expensive agents.
