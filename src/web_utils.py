"""Modular URL normalization, deduplication, and HTML text extraction helpers."""

from collections.abc import Iterable
from html.parser import HTMLParser
import re
from typing import Any
from urllib.parse import urlsplit, urlunsplit

_SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header"}
_BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and t in _BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and t in _BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data.strip():
            self._chunks.append(data.strip())


def normalize_url(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    parts = urlsplit(raw)
    if not parts.scheme or not parts.netloc:
        return raw.rstrip("/")
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


def is_fetchable_url(url: str) -> bool:
    return normalize_url(url).startswith(("http://", "https://"))


def dedupe_results(
    results: list[dict[str, Any]],
    seen_urls: Iterable[str] = (),
) -> list[dict[str, Any]]:
    seen = {normalize_url(u) for u in seen_urls if u}
    unique: list[dict[str, Any]] = []
    for item in results:
        url = str(item.get("href") or item.get("url") or "")
        if url and not is_fetchable_url(url):
            continue
        key = normalize_url(url)
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        unique.append(item)
    return unique


def html_to_text(html: str, max_chars: int = 4000) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    text = " ".join(parser._chunks)
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) > max_chars:
        return text[:max_chars].rstrip() + "\n...[truncated]"
    return text
