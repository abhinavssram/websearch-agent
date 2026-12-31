"""Tool schemas and implementations exposed to the agent."""

import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import inspect
from typing import Annotated, Any, Literal

import httpx
from pydantic import Field, create_model

from src.web_utils import dedupe_results, html_to_text, normalize_url

_FETCHED_URLS: ContextVar[set[str] | None] = ContextVar("fetched_urls", default=None)
_SEEN_SEARCH_URLS: ContextVar[set[str] | None] = ContextVar("seen_search_urls", default=None)


@contextmanager
def tool_session() -> Iterator[None]:
    fetched_token = _FETCHED_URLS.set(set())
    search_token = _SEEN_SEARCH_URLS.set(set())
    try:
        yield
    finally:
        _FETCHED_URLS.reset(fetched_token)
        _SEEN_SEARCH_URLS.reset(search_token)


def _record_and_dedupe_search(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = _SEEN_SEARCH_URLS.get()
    if seen is None:
        return dedupe_results(results)
    unique = dedupe_results(results, seen)
    for item in unique:
        url = str(item.get("href") or item.get("url") or "")
        key = normalize_url(url)
        if key:
            seen.add(key)
    return unique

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


def _search_web_sync(query: str, max_results: int) -> list[dict[str, Any]] | str:
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException

    with DDGS() as ddgs:
        # 1. Route strictly to Google
        try:
            google_results = ddgs.text(query, backend="google", max_results=max_results)
            if google_results:
                return _record_and_dedupe_search(google_results)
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
                return _record_and_dedupe_search(fallback_results)
        except DDGSException as exc:
            return f"Search failed or returned no results for '{query}': {exc}"

        return f"No search results found for '{query}'."


async def search_web(
    query: Annotated[
        str,
        Field(description="Short, plain keyword query (3-6 words). Do not use site:, OR, or quotes."),
    ],
    max_results: Annotated[int, Field(description="Maximum number of results to return.")] = 10,
) -> list[dict[str, Any]] | str:
    """Search the web using short plain keywords and return deduplicated results with fetchable http/https URLs (title, URL, snippet)."""
    return await asyncio.to_thread(_search_web_sync, query, max_results)


async def fetch_url(
    url: Annotated[str, Field(description="HTTP/HTTPS URL to fetch and extract readable text from.")],
    max_chars: Annotated[
        int,
        Field(description="Maximum characters of extracted text to return (500 to 8000)."),
    ] = 4000,
) -> str:
    """Fetch a webpage URL and return cleaned readable text (truncated to max_chars)."""
    normalized = normalize_url(url)
    if not normalized.startswith(("http://", "https://")):
        return f"Invalid URL '{url}': only http:// and https:// URLs are supported."

    fetched = _FETCHED_URLS.get()
    if fetched is not None and normalized in fetched:
        return f"Skipped duplicate URL '{url}' (already fetched in this session)."

    limit = max(500, min(max_chars, 8000))
    headers = {"User-Agent": "Mozilla/5.0 (compatible; ResearchAgent/1.0)"}
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True, headers=headers) as client:
            resp = await client.get(normalized)
            resp.raise_for_status()
            if fetched is not None:
                fetched.add(normalized)
            content_type = resp.headers.get("content-type", "").lower()
            if "html" in content_type or not content_type:
                text = html_to_text(resp.text, max_chars=limit)
            elif "text" in content_type or "json" in content_type:
                raw = resp.text.strip()
                text = raw[:limit] + ("\n...[truncated]" if len(raw) > limit else "")
            else:
                return f"Unsupported content type '{content_type}' at {normalized}."
            return text or f"No readable text extracted from {normalized}."
    except httpx.HTTPError as exc:
        return f"Failed to fetch '{normalized}': {exc}. Try another source URL."


async def _fetch_hn_item(client: httpx.AsyncClient, item_id: int) -> dict[str, Any] | None:
    item_resp = await client.get(f"{HN_API_BASE}/item/{item_id}.json")
    item_resp.raise_for_status()
    item = item_resp.json()
    if not item or item.get("deleted") or item.get("dead"):
        return None
    return {
        "id": item.get("id"),
        "title": item.get("title"),
        "url": item.get("url") or f"https://news.ycombinator.com/item?id={item_id}",
        "score": item.get("score"),
        "by": item.get("by"),
        "comments": item.get("descendants", 0),
    }


async def hacker_news(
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
        async with httpx.AsyncClient(timeout=10.0) as client:
            ids_resp = await client.get(f"{HN_API_BASE}/{category}stories.json")
            ids_resp.raise_for_status()
            story_ids: list[int] = ids_resp.json()[:count]

            items = await asyncio.gather(
                *(_fetch_hn_item(client, item_id) for item_id in story_ids)
            )
            return [item for item in items if item is not None]
    except httpx.HTTPError as exc:
        return f"Hacker News API request failed: {exc}"


TOOLS_BY_NAME: dict[str, Callable[..., Any]] = {
    # "run_in_sandbox": run_in_sandbox,
    "search_web": search_web,
    "fetch_url": fetch_url,
    "hacker_news": hacker_news,
}

TOOLS_SCHEMA: list[dict[str, Any]] = [
    _to_tool_schema(fn) for fn in TOOLS_BY_NAME.values()
]
