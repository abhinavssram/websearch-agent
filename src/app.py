
import asyncio
from collections.abc import Sequence
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

from dotenv import load_dotenv
import httpx
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    ToolCall,
    ToolMessage,
)
from langgraph.graph import END, START, MessagesState, StateGraph

from configs.openrouter_config import get_openrouter_config, to_openrouter_messages
from src.prompts import SYSTEM_PROMPT
from src.tools import TOOLS_BY_NAME, TOOLS_SCHEMA, tool_session

load_dotenv()

DEFAULT_MAX_TOOL_CALLS = 8
_LOG_BUFFER: list[str] | None = None


class AgentState(MessagesState):
    tool_calls_used: int
    max_tool_calls: int


def _emit(text: str, echo: bool = True) -> None:
    if echo:
        print(text, flush=True)
    if _LOG_BUFFER is not None:
        _LOG_BUFFER.append(text)


def _sanitize_output(content: Any) -> str:
    text = str(content or "").strip()
    if not text:
        return "I can't help with that request, but I'm happy to help answer general questions or gather information."
    if any(name in text for name in TOOLS_BY_NAME):
        return "I can't share internal tool details."
    return text


async def _invoke_llm(
    messages: Sequence[AnyMessage],
    tools: list[dict[str, Any]] | None = None,
) -> AIMessage:
    url, api_key, model = get_openrouter_config()
    _emit(f"\n[node: call_llm] Calling {model} with {len(messages)} message(s)...")
    payload: dict[str, Any] = {
        "model": model,
        "messages": to_openrouter_messages(messages, SYSTEM_PROMPT),
    }
    if tools:
        payload["tools"] = tools

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
    resp.raise_for_status()

    data = resp.json()
    msg_data = data["choices"][0]["message"]
    usage = data.get("usage") or {}
    parsed_tool_calls: list[ToolCall] = [
        ToolCall(
            id=tc["id"],
            name=tc["function"]["name"],
            args=json.loads(tc["function"]["arguments"] or "{}"),
        )
        for tc in (msg_data.get("tool_calls") or [])
    ]
    return AIMessage(
        content=msg_data.get("content") or "",
        tool_calls=parsed_tool_calls,
        response_metadata={"usage": usage},
    )


async def call_llm(state: AgentState) -> dict[str, list[AIMessage]]:
    ai_message = await _invoke_llm(state["messages"], tools=TOOLS_SCHEMA)
    return {"messages": [ai_message]}


async def force_answer(state: AgentState) -> dict[str, list[AIMessage]]:
    _emit("\n[node: force_answer] Tool budget reached; synthesizing final answer...")
    last_message = state["messages"][-1]
    messages: list[AnyMessage] = list(state["messages"])
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        for tc in last_message.tool_calls:
            messages.append(
                ToolMessage(
                    content="Skipped: tool budget reached. Answer using gathered information.",
                    tool_call_id=tc["id"] or "",
                )
            )
    messages.append(
        HumanMessage(
            content=(
                "You have reached the lookup budget for this turn. "
                "Provide your best final answer now using only the information already gathered, "
                "and briefly note anything that could not be verified."
            )
        )
    )
    ai_message = await _invoke_llm(messages, tools=None)
    return {"messages": [ai_message]}


async def _run_single_tool(tc: ToolCall) -> ToolMessage:
    _emit(f"{tc['name']} {json.dumps(tc['args'], ensure_ascii=False)}")
    fn = TOOLS_BY_NAME[tc["name"]]
    result = await fn(**tc["args"])
    _emit(f"Tool result : {result}", False)
    return ToolMessage(content=str(result), tool_call_id=tc["id"] or "")


async def call_tool(state: AgentState) -> dict[str, Any]:
    last_message = state["messages"][-1]
    if not isinstance(last_message, AIMessage):
        return {"messages": []}

    used = state.get("tool_calls_used", 0)
    budget = state.get("max_tool_calls", DEFAULT_MAX_TOOL_CALLS)
    remaining = max(0, budget - used)
    to_run = last_message.tool_calls[:remaining]
    skipped = last_message.tool_calls[remaining:]

    _emit(
        f"\n[node: call_tool] Executing {len(to_run)}/{len(last_message.tool_calls)} "
        f"tool call(s) (budget {used}/{budget})..."
    )
    tool_messages = list(
        await asyncio.gather(*(_run_single_tool(tc) for tc in to_run))
    )
    for tc in skipped:
        tool_messages.append(
            ToolMessage(
                content="Skipped: tool budget reached. Answer using gathered information.",
                tool_call_id=tc["id"] or "",
            )
        )
    return {"messages": tool_messages, "tool_calls_used": used + len(to_run)}


def route_after_llm(state: AgentState) -> str:
    last_message = state["messages"][-1]
    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return END
    if state.get("tool_calls_used", 0) >= state.get("max_tool_calls", DEFAULT_MAX_TOOL_CALLS):
        return "force_answer"
    return "call_tool"


builder = StateGraph(AgentState)
builder.add_node(call_llm)
builder.add_node(call_tool)
builder.add_node(force_answer)

builder.add_edge(START, "call_llm")
builder.add_conditional_edges(
    "call_llm",
    route_after_llm,
    {"call_tool": "call_tool", "force_answer": "force_answer", END: END},
)
builder.add_edge("call_tool", "call_llm")
builder.add_edge("force_answer", END)
graph = builder.compile()


async def run_turn(
    user_input: str,
    messages: Sequence[AnyMessage] | None = None,
    recursion_limit: int = 12,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
) -> dict[str, Any]:
    history: list[AnyMessage] = list(messages or [])
    history.append(HumanMessage(content=user_input))
    new_messages: list[AnyMessage] = []
    error: str | None = None

    try:
        with tool_session():
            async for chunk in graph.astream(
                {
                    "messages": history,
                    "tool_calls_used": 0,
                    "max_tool_calls": max_tool_calls,
                },
                config={"recursion_limit": recursion_limit},
                stream_mode="updates",
            ):
                if not isinstance(chunk, dict):
                    continue
                for update in chunk.values():
                    if not isinstance(update, dict):
                        continue
                    step_messages = list(update.get("messages", []))
                    history.extend(step_messages)
                    new_messages.extend(step_messages)
    except Exception as exc:
        error = str(exc)

    last_msg = new_messages[-1] if new_messages else None
    raw_reply = str(last_msg.content) if isinstance(last_msg, AIMessage) else ""
    sanitized_reply = _sanitize_output(raw_reply) if isinstance(last_msg, AIMessage) else ""

    return {
        "messages": history,
        "new_messages": new_messages,
        "raw_reply": raw_reply,
        "sanitized_reply": sanitized_reply,
        "error": error,
    }


async def _async_main() -> None:
    global _LOG_BUFFER

    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    logfile = log_dir / f"{current_time}_log.txt"

    log_lines: list[str] = []
    _LOG_BUFFER = log_lines

    initial_prompt = " ".join(sys.argv[1:]).strip()
    messages: list[AnyMessage] = []
    turn = 0

    try:
        while True:
            if initial_prompt:
                user_input = initial_prompt
                initial_prompt = ""
            else:
                user_input = input("\nYou (type 'exit' to quit): ").strip()

            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                break

            turn += 1
            _emit(f"\n--------------- Turn {turn} ---------------")
            _emit(f"User: {user_input}")

            result = await run_turn(user_input, messages)
            messages = result["messages"]

            if result["error"]:
                _emit(f"\n[error] {result['error']}")
            _emit(f"\nAssistant:\n{result['sanitized_reply']}")

            if sys.argv[1:]:
                break

    except (KeyboardInterrupt, EOFError):
        print("\nExiting...")
    finally:
        _LOG_BUFFER = None
        if log_lines:
            logfile.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
            print(f"\nSaved log to {logfile}", flush=True)


def main() -> None:
    asyncio.run(_async_main())


if __name__ == "__main__":
    main()
