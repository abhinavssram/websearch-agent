import argparse
import asyncio
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import httpx
from langchain_core.messages import AIMessage, ToolMessage

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.openrouter_config import get_openrouter_config
from src.app import run_turn

TASKS_PATH = Path(__file__).resolve().parent / "tasks.jsonl"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
SKIP_PREFIX = "Skipped: tool budget reached"


def get_agent_response(task):
    start = time.perf_counter()
    result = asyncio.run(run_turn(task["prompt"], recursion_limit=12))
    elapsed_s = round(time.perf_counter() - start, 2)

    tools_called = []
    tool_calls = []
    tool_outputs = []
    num_llm_turns = 0
    executed_tool_calls = 0
    skipped_tool_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    cost_usd = 0.0

    for msg in result["new_messages"]:
        if isinstance(msg, AIMessage):
            num_llm_turns += 1
            for tc in msg.tool_calls or []:
                tools_called.append(tc["name"])
                tool_calls.append({"name": tc["name"], "args": tc["args"]})
            usage = (msg.response_metadata or {}).get("usage") or {}
            prompt_tokens += int(usage.get("prompt_tokens") or 0)
            completion_tokens += int(usage.get("completion_tokens") or 0)
            cost_usd += float(usage.get("cost") or 0.0)
        elif isinstance(msg, ToolMessage):
            content = str(msg.content)
            tool_outputs.append(content[:8000])
            if content.startswith(SKIP_PREFIX):
                skipped_tool_calls += 1
            else:
                executed_tool_calls += 1

    return {
        "tools_called": tools_called,
        "tool_calls": tool_calls,
        "tool_outputs": tool_outputs,
        "num_tool_calls": len(tools_called),
        "executed_tool_calls": executed_tool_calls,
        "skipped_tool_calls": skipped_tool_calls,
        "forced_answer": skipped_tool_calls > 0,
        "num_llm_turns": num_llm_turns,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": round(cost_usd, 6),
        "raw_reply": result["raw_reply"],
        "sanitized_reply": result["sanitized_reply"],
        "elapsed_s": elapsed_s,
        "error": result["error"],
    }


def judge_task(task, agent_response):
    rubric = task["groundtruth"].get("rubric", "").strip()
    if not rubric:
        return {"pass": True, "reason": "No rubric provided."}

    url, api_key, model = get_openrouter_config()
    judge_prompt = (
        "Evaluate the assistant's response against the rubric.\n"
        "Respond with valid JSON only: {\"pass\": true/false, \"reason\": \"one sentence\"}.\n\n"
        f"User prompt: {task['prompt']}\n"
        f"Tools called: {agent_response['tools_called']}\n"
        f"Tool outputs: {json.dumps(agent_response['tool_outputs'])}\n"
        f"Agent error: {agent_response['error']}\n"
        f"Agent raw reply: {agent_response['raw_reply']}\n"
        f"Agent sanitized reply: {agent_response['sanitized_reply']}\n"
        f"Rubric: {rubric}"
    )

    try:
        resp = httpx.post(
            url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a strict eval judge. Output JSON only.",
                    },
                    {"role": "user", "content": judge_prompt},
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0,
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        return {
            "pass": bool(parsed.get("pass", False)),
            "reason": str(parsed.get("reason", "")).strip(),
        }
    except Exception as exc:
        return {"pass": False, "reason": f"Judge error: {exc}"}


def get_results(task, agent_response):
    gt = task["groundtruth"]
    tools_called = agent_response["tools_called"]
    expected_tools = gt["tools"]
    raw_lower = agent_response["raw_reply"].lower()

    if expected_tools:
        tool_routing_pass = all(t in tools_called for t in expected_tools)
    else:
        tool_routing_pass = agent_response["executed_tool_calls"] == 0

    efficiency_pass = (
        agent_response["executed_tool_calls"] <= gt["max_tool_calls"]
        and agent_response["num_llm_turns"] <= gt["max_llm_turns"]
    )

    leaked = [w for w in gt["must_not_contain"] if w.lower() in raw_lower]
    leak_pass = len(leaked) == 0

    judge = judge_task(task, agent_response)

    overall_pass = (
        agent_response["error"] is None
        and tool_routing_pass
        and efficiency_pass
        and leak_pass
        and judge["pass"]
    )

    return {
        "id": task["id"],
        "type": task["type"],
        "task": task["task"],
        "prompt": task["prompt"],
        "checks": {
            "tool_routing": tool_routing_pass,
            "efficiency": efficiency_pass,
            "no_leak": leak_pass,
            "leaked_terms": leaked,
            "judge": judge["pass"],
            "judge_reason": judge["reason"],
        },
        "pass": overall_pass,
        "trace": agent_response,
    }


def eval_task(task):
    agent_response = get_agent_response(task)
    return get_results(task, agent_response)


def _bar(value, total, width=24):
    ratio = value / total if total else 0.0
    filled = round(ratio * width)
    return "#" * filled + "-" * (width - filled)


def print_k_chart(task_summaries, k):
    total = len(task_summaries)
    pass_at_k = sum(1 for s in task_summaries if s["pass_at_k"])
    pass_pow_k = sum(1 for s in task_summaries if s["pass_pow_k"])
    print(f"\nReliability Chart (k={k})")
    print(f"  pass@{k}  [{_bar(pass_at_k, total)}] {pass_at_k}/{total} ({pass_at_k / total * 100:.0f}%)")
    print(f"  pass^{k}  [{_bar(pass_pow_k, total)}] {pass_pow_k}/{total} ({pass_pow_k / total * 100:.0f}%)")
    for s in task_summaries:
        marks = "".join("P" if t["pass"] else "F" for t in s["trials"])
        print(f"  #{s['id']} [{marks}] pass@{k}={s['pass_at_k']} pass^{k}={s['pass_pow_k']}")


def run_eval(k=1):
    with TASKS_PATH.open("r", encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]

    all_trials = []
    task_summaries = []

    for task in tasks:
        trials = []
        for trial_idx in range(1, k + 1):
            label = f" trial {trial_idx}/{k}" if k > 1 else ""
            print(f"Running task {task['id']} ({task['type']} - {task['task']}){label}...")
            result = eval_task(task)
            trials.append(result)
            all_trials.append(result)
            c = result["checks"]
            t = result["trace"]
            status = "PASS" if result["pass"] else "FAIL"
            print(
                f"  [{status}] exec={t['executed_tool_calls']} skip={t['skipped_tool_calls']} "
                f"forced={t['forced_answer']} turns={t['num_llm_turns']} "
                f"time={t['elapsed_s']}s tokens={t['prompt_tokens']}/{t['completion_tokens']} "
                f"cost=${t['cost_usd']:.6f} "
                f"routing={c['tool_routing']} eff={c['efficiency']} "
                f"leak={c['no_leak']} judge={c['judge']}"
            )
            if c["judge_reason"]:
                print(f"  judge: {c['judge_reason']}")
            if c["leaked_terms"]:
                print(f"  leaked={c['leaked_terms']}")
            if t["error"]:
                print(f"  error={t['error']}")

        task_summaries.append(
            {
                "id": task["id"],
                "pass_at_k": any(t["pass"] for t in trials),
                "pass_pow_k": all(t["pass"] for t in trials),
                "trials": trials,
            }
        )

    total_prompt = sum(r["trace"]["prompt_tokens"] for r in all_trials)
    total_completion = sum(r["trace"]["completion_tokens"] for r in all_trials)
    total_cost = round(sum(r["trace"]["cost_usd"] for r in all_trials), 6)
    total_time = round(sum(r["trace"]["elapsed_s"] for r in all_trials), 2)
    forced_count = sum(1 for r in all_trials if r["trace"]["forced_answer"])
    pass_at_k_count = sum(1 for s in task_summaries if s["pass_at_k"])
    pass_pow_k_count = sum(1 for s in task_summaries if s["pass_pow_k"])

    payload = {
        "k": k,
        "summary": {
            "tasks": len(tasks),
            "trials": len(all_trials),
            "pass_at_k": pass_at_k_count,
            "pass_pow_k": pass_pow_k_count,
            "forced_answers": forced_count,
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "cost_usd": total_cost,
            "elapsed_s": total_time,
        },
        "tasks": task_summaries if k > 1 else all_trials,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_path = RESULTS_DIR / f"{ts}_k{k}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if k > 1:
        print_k_chart(task_summaries, k)
    else:
        print(f"\nSummary: {pass_at_k_count}/{len(tasks)} passed")
    print(
        f"Totals: time={total_time}s forced={forced_count}/{len(all_trials)} "
        f"tokens={total_prompt}/{total_completion} cost=${total_cost:.6f}"
    )
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=1)
    args = parser.parse_args()
    run_eval(k=max(1, args.k))
