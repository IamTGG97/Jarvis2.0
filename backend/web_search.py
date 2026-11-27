"""Keyless web search for the "look it up" route.

Source (no API key, no account): DuckDuckGo's HTML results page, which gives
general web results like a normal search, including Wikipedia pages.

(Wikipedia's own API was tried and dropped: it answers HTTP 403 unless the
request header carries contact details, and personal details are not sent to
outside services. Its pages still appear in the search results.)

What leaves this computer: only the search words, sent to DuckDuckGo. Never
audio, camera images, the conversation, or personal identifiers; the
User-Agent is generic. Result pages themselves are never fetched: store sites
block bots (403s and bot checks in testing) and fetching arbitrary links would
be a security risk. Answers are built from the result titles and summaries.

Measured limits (2026-11-27): a quick burst of searches gets HTTP 202 with a
bot-check page, while searches 6 seconds apart succeeded 6 of 6 times. So
searches are spaced out, results are cached, and a block puts the search on a
cool-down with an honest error instead of retrying in a loop.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlparse

import httpx

logger = logging.getLogger(__name__)

USER_AGENT = "JarvisLocalAssistant/1.0 (personal project)"
DDG_URL = "https://html.duckduckgo.com/html/"

TIMEOUT_SECONDS = 8.0
MIN_INTERVAL_SECONDS = 6.0
COOLDOWN_SECONDS = 90.0
CACHE_TTL_SECONDS = 600.0
CACHE_MAX_ENTRIES = 64
MAX_QUERY_CHARS = 200
BLOCKED_STATUSES = {202, 403, 418, 429}


class WebSearchError(Exception):
    """The search could not be done. ``str(error)`` is safe to show the user."""


class WebSearchBlocked(WebSearchError):
    """The search service asked us to slow down (bot check / rate limit)."""


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    site: str  # host without "www."


def web_search_enabled() -> bool:
    """On by default; ``WEB_SEARCH_ENABLED=off`` keeps everything on this computer."""
    return os.getenv("WEB_SEARCH_ENABLED", "on").strip().lower() not in {"off", "0", "false", "no"}


# ------------------------------------------------------------------ parsing ---

def _clean_url(raw: str) -> str | None:
    """A plain http(s) link, or None for ads, tracking redirects we can't
    resolve, and anything that is not a web link."""
    raw = (raw or "").strip()
    if raw.startswith("//"):
        raw = "https:" + raw
    parsed = urlparse(raw)
    host = parsed.netloc.lower()
    if host.endswith("duckduckgo.com"):
        if parsed.path.startswith("/l/"):  # organic result wrapped in a redirect
            target = parse_qs(parsed.query).get("uddg", [""])[0]
            return _clean_url(target) if target and "duckduckgo.com" not in target else None
        return None  # ad click trackers (/y.js) and other DuckDuckGo pages
    if parsed.scheme not in {"http", "https"} or not host:
        return None
    return raw


def _site(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


class _ResultParser(HTMLParser):
    """Collects organic results from DuckDuckGo's HTML page. Each result sits in
    a ``div.results_links``; ads additionally carry ``result--ad`` and are skipped."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[SearchResult] = []
        self._current: dict[str, str] | None = None
        self._is_ad = False
        self._capture: str | None = None
        self._buffer: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        if tag == "div" and "results_links" in classes:
            self._finish()
            self._is_ad = "result--ad" in classes
            self._current = {"title": "", "url": "", "snippet": ""}
        elif tag == "a" and self._current is not None and not self._is_ad:
            if "result__a" in classes and not self._current["url"]:
                self._capture = "title"
                self._current["url"] = attributes.get("href") or ""
                self._buffer = []
            elif "result__snippet" in classes and not self._current["snippet"]:
                self._capture = "snippet"
                self._buffer = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._capture and self._current is not None:
            # DuckDuckGo sometimes sends U+FFFD (a broken-character mark) where a
            # symbol like ® was; it reads badly aloud, so drop it.
            text = "".join(self._buffer).replace("�", "")
            self._current[self._capture] = " ".join(text.split())
            self._capture = None

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._buffer.append(data)

    def _finish(self) -> None:
        current, self._current = self._current, None
        if current is None or self._is_ad or not current["title"]:
            return
        url = _clean_url(current["url"])
        if url:
            self.results.append(SearchResult(current["title"], url, current["snippet"], _site(url)))

    def close(self) -> None:
        super().close()
        self._finish()


def parse_results(page: str, limit: int = 8) -> list[SearchResult]:
    parser = _ResultParser()
    parser.feed(page)
    parser.close()
    seen: set[str] = set()
    unique = []
    for result in parser.results:
        if result.url not in seen:
            seen.add(result.url)
            unique.append(result)
    return unique[:limit]


def looks_like_bot_check(page: str) -> bool:
    lowered = page.lower()
    return any(marker in lowered for marker in ("anomaly", "captcha", "unusual traffic"))


# ------------------------------------------------------------ rate limiting ---

_lock = asyncio.Lock()
_last_request = 0.0
_blocked_until = 0.0
_cache: dict[str, tuple[float, list[SearchResult]]] = {}


def reset_state() -> None:
    """Forget the cache, spacing and cool-down (tests)."""
    global _lock, _last_request, _blocked_until
    _lock = asyncio.Lock()  # a lock binds to the event loop that first waits on it
    _last_request = 0.0
    _blocked_until = 0.0
    _cache.clear()


def _cache_get(key: str) -> list[SearchResult] | None:
    entry = _cache.get(key)
    if entry and time.monotonic() - entry[0] < CACHE_TTL_SECONDS:
        return entry[1]
    _cache.pop(key, None)
    return None


def _cache_put(key: str, results: list[SearchResult]) -> None:
    if len(_cache) >= CACHE_MAX_ENTRIES:
        _cache.pop(min(_cache, key=lambda k: _cache[k][0]))
    _cache[key] = (time.monotonic(), results)


# ------------------------------------------------------------------- search ---

async def search_web(query: str, limit: int = 8) -> list[SearchResult]:
    """Search the web. Returns [] when there are simply no results. Raises
    WebSearchBlocked when the service is rate limiting us, WebSearchError for
    any other failure (offline, timeout, unexpected reply)."""
    global _last_request, _blocked_until
    query = " ".join(query.split())[:MAX_QUERY_CHARS]
    if not query:
        raise WebSearchError("There was nothing to search for.")
    key = query.lower()
    cached = _cache_get(key)
    if cached is not None:
        return cached[:limit]

    def check_cooldown() -> None:
        remaining = _blocked_until - time.monotonic()
        if remaining > 0:
            raise WebSearchBlocked(
                "The search service asked me to slow down. Try again in about "
                f"{int(remaining) + 1} seconds."
            )

    check_cooldown()
    async with _lock:
        cached = _cache_get(key)  # another request may have just filled it
        if cached is not None:
            return cached[:limit]
        check_cooldown()
        wait = MIN_INTERVAL_SECONDS - (time.monotonic() - _last_request)
        if wait > 0:
            await asyncio.sleep(wait)
        _last_request = time.monotonic()
        try:
            async with httpx.AsyncClient(
                timeout=TIMEOUT_SECONDS, headers={"User-Agent": USER_AGENT}
            ) as client:
                response = await client.post(DDG_URL, data={"q": query})
        except httpx.TimeoutException as error:
            raise WebSearchError("The web search took too long.") from error
        except httpx.TransportError as error:
            raise WebSearchError("I couldn't reach the internet.") from error

        if response.status_code in BLOCKED_STATUSES:
            _blocked_until = time.monotonic() + COOLDOWN_SECONDS
            logger.warning("Web search was rate limited (HTTP %s)", response.status_code)
            raise WebSearchBlocked(
                "The search service asked me to slow down. Try again in a minute or two."
            )
        if response.status_code != 200:
            raise WebSearchError(f"The search service returned an error (HTTP {response.status_code}).")

        results = parse_results(response.text, limit=max(limit, 8))
        if not results:
            if looks_like_bot_check(response.text):
                _blocked_until = time.monotonic() + COOLDOWN_SECONDS
                raise WebSearchBlocked(
                    "The search service asked me to slow down. Try again in a minute or two."
                )
            return []
        _cache_put(key, results)
        return results[:limit]
