"""Tool schemas and implementations exposed to the agent."""

from collections.abc import Callable
import inspect
from typing import Annotated, Any, Literal

import httpx
from pydantic import Field, create_model

HN_API_BASE = "https://hacker-news.firebaseio.com/v0"
HN_CATEGORIES = ("top", "new", "best", "ask", "show", "job")


def _to_tool_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """Generate a vendor-agnostic JSON Schema tool definition from type hints and docstring."""
    sig = inspect.signature(fn)
    fields: dict[str, Any] = {
        name: (
            Any if param.annotation is inspect.Parameter.empty else param.annotation,
            ... if param.default is inspect.Parameter.empty else param.default,
        )
        for name, param in sig.parameters.items()
    }
    schema = create_model(f"{fn.__name__}_args", **fields).model_json_schema()
    schema.pop("title", None)
    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": inspect.getdoc(fn) or "",
            "parameters": schema,
        },
    }


# def run_in_sandbox(code: str) -> str:
#     """Execute Python code inside an isolated Kubernetes pod and return stdout/stderr and created artifacts."""
#     raise NotImplementedError("Sandbox execution is not wired up yet.")


def search_web(
    query: Annotated[str, Field(description="Search query string.")],
    max_results: Annotated[int, Field(description="Maximum number of results to return.")] = 10,
):
    """Search the web for a query and return matching results (title, URL, snippet)."""
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException

    with DDGS() as ddgs:
        # 1. Route strictly to Google
        try:
            google_results = ddgs.text(query, backend="google", max_results=max_results)
            if google_results:
                return google_results
        except DDGSException:
            pass

        # 2. Fall back to DuckDuckGo or Brave if Google returns no results or errors
        try:
            fallback_results = ddgs.text(
                query,
                backend="duckduckgo,brave",
                max_results=max_results,
            )
            if fallback_results:
                return fallback_results
        except DDGSException as exc:
            return f"Search failed or returned no results for '{query}': {exc}"

        return f"No search results found for '{query}'."


def hacker_news(
    category: Annotated[
        Literal["top", "new", "best", "ask", "show", "job"],
        Field(description="Hacker News story feed to fetch."),
    ] = "top",
    limit: Annotated[
        int,
        Field(description="Number of stories to return (1 to 30)."),
    ] = 10,
) -> list[dict[str, Any]] | str:
    """Fetch stories from the official Hacker News API (top, new, best, ask, show, or job)."""
    if category not in HN_CATEGORIES:
        return f"Invalid category '{category}'. Choose one of: {', '.join(HN_CATEGORIES)}."

    count = max(1, min(limit, 30))
    try:
        with httpx.Client(timeout=10.0) as client:
            ids_resp = client.get(f"{HN_API_BASE}/{category}stories.json")
            ids_resp.raise_for_status()
            story_ids: list[int] = ids_resp.json()[:count]

            stories: list[dict[str, Any]] = []
            for item_id in story_ids:
                item_resp = client.get(f"{HN_API_BASE}/item/{item_id}.json")
                item_resp.raise_for_status()
                item = item_resp.json()
                if not item or item.get("deleted") or item.get("dead"):
                    continue
                stories.append(
                    {
                        "id": item.get("id"),
                        "title": item.get("title"),
                        "url": item.get("url")
                        or f"https://news.ycombinator.com/item?id={item_id}",
                        "score": item.get("score"),
                        "by": item.get("by"),
                        "comments": item.get("descendants", 0),
                    }
                )
            return stories
    except httpx.HTTPError as exc:
        return f"Hacker News API request failed: {exc}"


TOOLS_BY_NAME: dict[str, Callable[..., Any]] = {
    # "run_in_sandbox": run_in_sandbox,
    "search_web": search_web,
    "hacker_news": hacker_news,
}

TOOLS_SCHEMA: list[dict[str, Any]] = [
    _to_tool_schema(fn) for fn in TOOLS_BY_NAME.values()
]
