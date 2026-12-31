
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
from langgraph.prebuilt import tools_condition

from configs.openrouter_config import get_openrouter_config, to_openrouter_messages
from src.prompts import SYSTEM_PROMPT
from src.tools import TOOLS_BY_NAME, TOOLS_SCHEMA, tool_session

load_dotenv()

_LOG_BUFFER: list[str] | None = None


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


async def call_llm(state: MessagesState) -> dict[str, list[AIMessage]]:
    url, api_key, model = get_openrouter_config()
    _emit(
        f"\n[node: call_llm] Calling {model} with {len(state['messages'])} message(s)..."
    )
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": to_openrouter_messages(state["messages"], SYSTEM_PROMPT),
                "tools": TOOLS_SCHEMA,
            },
        )
    resp.raise_for_status()

    msg_data = resp.json()["choices"][0]["message"]
    parsed_tool_calls: list[ToolCall] = [
        ToolCall(
            id=tc["id"],
            name=tc["function"]["name"],
            args=json.loads(tc["function"]["arguments"] or "{}"),
        )
        for tc in (msg_data.get("tool_calls") or [])
    ]

    ai_message = AIMessage(
        content=msg_data.get("content") or "",
        tool_calls=parsed_tool_calls,
    )
    return {"messages": [ai_message]}


async def _run_single_tool(tc: ToolCall) -> ToolMessage:
    _emit(f"{tc['name']} {json.dumps(tc['args'], ensure_ascii=False)}")
    fn = TOOLS_BY_NAME[tc["name"]]
    result = await fn(**tc["args"])
    _emit(f"Tool result : {result}", False)
    return ToolMessage(content=str(result), tool_call_id=tc["id"] or "")


async def call_tool(state: MessagesState) -> dict[str, list[ToolMessage]]:
    last_message = state["messages"][-1]
    if not isinstance(last_message, AIMessage):
        return {"messages": []}

    _emit(
        f"\n[node: call_tool] Executing {len(last_message.tool_calls)} tool call(s)..."
    )
    tool_messages = await asyncio.gather(
        *(_run_single_tool(tc) for tc in last_message.tool_calls)
    )
    return {"messages": list(tool_messages)}


builder = StateGraph(MessagesState)
builder.add_node(call_llm)
builder.add_node(call_tool)

builder.add_edge(START, 'call_llm')
builder.add_conditional_edges(
    "call_llm",
    tools_condition,
    {"tools": "call_tool", END: END},
)
builder.add_edge("call_tool", "call_llm")
graph = builder.compile()


async def run_turn(
    user_input: str,
    messages: Sequence[AnyMessage] | None = None,
    recursion_limit: int = 12,
) -> dict[str, Any]:
    history: list[AnyMessage] = list(messages or [])
    history.append(HumanMessage(content=user_input))
    new_messages: list[AnyMessage] = []
    error: str | None = None

    try:
        with tool_session():
            async for chunk in graph.astream(
                {"messages": history},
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
