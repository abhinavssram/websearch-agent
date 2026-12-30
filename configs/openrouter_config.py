"""OpenRouter configuration and message formatting helpers."""

from collections.abc import Sequence
import json
import os
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)


def get_openrouter_config() -> tuple[str, str, str]:
    """Return (url, api_key, model) from environment variables."""
    api_key = os.environ.get("OPEN_ROUTER_API") or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing OpenRouter API key. Set OPEN_ROUTER_API or OPENROUTER_API_KEY in .env"
        )

    model = (
        os.environ.get("WXT_OPENROUTER_MODEL")
        or os.environ.get("OPENROUTER_MODEL")
        or "openai/gpt-4o-mini"
    )

    base_url = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
    url = (
        base_url
        if base_url.endswith("/chat/completions")
        else f"{base_url}/chat/completions"
    )
    return url, api_key, model


def to_openrouter_messages(
    messages: Sequence[AnyMessage],
    system_prompt: str = "",
) -> list[dict[str, Any]]:
    """Convert LangGraph MessagesState objects into OpenRouter JSON messages."""
    out: list[dict[str, Any]] = []
    if system_prompt:
        out.append({"role": "system", "content": system_prompt})

    for msg in messages:
        if isinstance(msg, HumanMessage):
            out.append({"role": "user", "content": msg.content})
        elif isinstance(msg, SystemMessage):
            out.append({"role": "system", "content": msg.content})
        elif isinstance(msg, AIMessage):
            item: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["args"]),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            out.append(item)
        elif isinstance(msg, ToolMessage):
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id,
                    "content": str(msg.content),
                }
            )
    return out
