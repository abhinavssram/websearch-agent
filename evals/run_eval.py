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


def get_agent_response(task):
    start = time.perf_counter()
    result = asyncio.run(run_turn(task["prompt"], recursion_limit=12))
    elapsed_s = round(time.perf_counter() - start, 2)

    tools_called = []
    tool_calls = []
    tool_outputs = []
    num_llm_turns = 0
    for msg in result["new_messages"]:
        if isinstance(msg, AIMessage):
            num_llm_turns += 1
            for tc in msg.tool_calls or []:
                tools_called.append(tc["name"])
                tool_calls.append({"name": tc["name"], "args": tc["args"]})
        elif isinstance(msg, ToolMessage):
            tool_outputs.append(str(msg.content)[:8000])

    return {
        "tools_called": tools_called,
        "tool_calls": tool_calls,
        "tool_outputs": tool_outputs,
        "num_tool_calls": len(tools_called),
        "num_llm_turns": num_llm_turns,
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
        tool_routing_pass = agent_response["num_tool_calls"] == 0

    efficiency_pass = (
        agent_response["num_tool_calls"] <= gt["max_tool_calls"]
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


def run_eval():
    with TASKS_PATH.open("r", encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]

    results = []
    for task in tasks:
        print(f"Running task {task['id']} ({task['type']} - {task['task']})...")
        result = eval_task(task)
        results.append(result)
        c = result["checks"]
        t = result["trace"]
        status = "PASS" if result["pass"] else "FAIL"
        print(
            f"  [{status}] tools={t['tools_called']} "
            f"calls={t['num_tool_calls']} turns={t['num_llm_turns']} "
            f"time={t['elapsed_s']}s "
            f"routing={c['tool_routing']} eff={c['efficiency']} "
            f"leak={c['no_leak']} judge={c['judge']}"
        )
        if c["judge_reason"]:
            print(f"  judge: {c['judge_reason']}")
        if c["leaked_terms"]:
            print(f"  leaked={c['leaked_terms']}")
        if t["error"]:
            print(f"  error={t['error']}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_path = RESULTS_DIR / f"{ts}.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    passed = sum(1 for r in results if r["pass"])
    print(f"\nSummary: {passed}/{len(results)} passed")
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    run_eval()
