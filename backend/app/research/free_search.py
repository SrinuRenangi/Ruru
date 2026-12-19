"""Free, zero-API-key internet research provider uniting DDGS, Google News RSS, Wikipedia, arXiv, OpenAlex, YouTube, and Social."""

from __future__ import annotations

import asyncio
import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote_plus, urlparse

import httpx

from app.core.resilience import retry_with_backoff
from app.research.brave_search import SearchProviderError, validate_freshness
from app.research.models import SearchProviderStatus
from app.research.open_sources import (
    GOOGLE_NEWS_TOPIC_CODES,
    search_google_news_rss,
    search_research_papers,
    search_social_discussions,
    search_videos,
    search_wikipedia,
)

logger = logging.getLogger(__name__)

_FRESHNESS_MAP = {
    "pd": "d",
    "pw": "w",
    "pm": "m",
    "py": "y",
}

_CATEGORY_DEFAULT_QUERIES: dict[str, str] = {
    "finance": "stock market banking finance economy news",
    "economy": "global economy inflation central bank GDP news",
    "business": "corporate business markets earnings news",
    "world": "international world breaking news",
    "nation": "national government policy breaking news",
    "health": "public health medical research healthcare news",
    "sports": "sports tournaments scores matches news",
    "science": "scientific discoveries space climate news",
    "technology": "technology AI cybersecurity semiconductors news",
    "politics": "government parliament policy election news",
    "entertainment": "cinema arts music entertainment news",
    "research": "scientific research breakthroughs studies",
}


def _is_valid_http_url(raw_url: str) -> bool:
    """Return True only for absolute http/https URLs with a hostname, excluding ad redirects."""
    cleaned = (raw_url or "").strip()
    if not cleaned:
        return False
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return False
    host = (parsed.hostname or "").lower()
    if host.endswith("bing.com") and parsed.path.startswith("/aclick"):
        return False
    if host in ("doubleclick.net", "www.googleadservices.com"):
        return False
    return True


def _extract_domain(url: str) -> str | None:
    hostname = (urlparse(url).hostname or "").strip().lower()
    if not hostname:
        return None
    return hostname[4:] if hostname.startswith("www.") else hostname


def _to_ddgs_region(country: str, search_lang: str) -> str:
    c = (country or "IN").strip().lower()
    if c == "all":
        return "wt-wt"
    if c == "gb":
        c = "uk"
    lang = (search_lang or "en").strip().lower()
    return f"{c}-{lang}"


def _to_ddgs_timelimit(freshness: str | None) -> str | None:
    validated = validate_freshness(freshness)
    if not validated:
        return None
    if validated in _FRESHNESS_MAP:
        return _FRESHNESS_MAP[validated]
    try:
        start_s, end_s = validated.split("to", 1)
        delta_days = (
            datetime.strptime(end_s, "%Y-%m-%d") - datetime.strptime(start_s, "%Y-%m-%d")
        ).days
        if delta_days <= 1:
            return "d"
        if delta_days <= 7:
            return "w"
        if delta_days <= 31:
            return "m"
        return "y"
    except Exception:
        return None


def _dedupe_merge(primary: list[dict[str, Any]], secondary: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in [*primary, *secondary]:
        url = str(item.get("url") or "").strip()
        if not url:
            continue
        key = url.rstrip("/").lower()
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
        if len(merged) >= limit:
            break
    return merged


class FreeSearchProvider:
    """Zero-API-key multi-source provider (DDGS Web/News/Videos, Google News RSS, Wikipedia, arXiv, OpenAlex, Social)."""

    provider_name = "free_open_search"
    capabilities = [
        "news_search",
        "world_and_topic_news",
        "web_search",
        "wikipedia",
        "academic_research",
        "youtube_videos",
        "social_discussions",
        "webpage_reading",
    ]

    def __init__(
        self,
        country: str = "IN",
        search_lang: str = "en",
        ui_lang: str = "en-IN",
        timeout: float = 20.0,
        max_results_per_search: int = 20,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.country = (country or "IN").strip().upper()
        self.search_lang = (search_lang or "en").strip().lower()
        self.ui_lang = (ui_lang or "en-IN").strip()
        self.timeout = timeout
        self.max_results_per_search = max(1, min(max_results_per_search, 20))
        self._transport = transport

    @property
    def is_configured(self) -> bool:
        """Free open search requires no API keys or paid subscriptions."""
        return True

    def _run_ddgs_news_sync(
        self,
        *,
        query: str,
        region: str,
        timelimit: str | None,
        max_results: int,
    ) -> list[dict[str, Any]]:
        from ddgs import DDGS

        client = DDGS(timeout=int(max(4, min(8, self.timeout))))
        return list(
            client.news(
                query,
                region=region,
                timelimit=timelimit,
                max_results=max_results,
            )
            or []
        )

    def _run_ddgs_text_sync(
        self,
        *,
        query: str,
        region: str,
        timelimit: str | None,
        max_results: int,
    ) -> list[dict[str, Any]]:
        from ddgs import DDGS

        client = DDGS(timeout=int(max(4, min(6, self.timeout))))
        collected: list[dict[str, Any]] = []
        seen_urls: set[str] = set()

        def _collect(raw_items: list[dict[str, Any]] | None) -> None:
            for item in raw_items or []:
                if not isinstance(item, dict):
                    continue
                url = str(item.get("href") or item.get("url") or "").strip()
                if not _is_valid_http_url(url):
                    continue
                key = url.rstrip("/").lower()
                if key in seen_urls:
                    continue
                seen_urls.add(key)
                collected.append(item)

        # Prefer 'yahoo' first (fast & returns direct https URLs instead of /go/v1/ wrappers),
        # then fall back cleanly to 'auto' and 'yandex' if more valid URLs are needed.
        for engine in ("yahoo", "auto", "yandex"):
            try:
                kwargs: dict[str, Any] = {
                    "region": region,
                    "timelimit": timelimit,
                    "max_results": max_results,
                }
                if engine != "auto":
                    kwargs["backend"] = engine
                raw = list(client.text(query, **kwargs) or [])
                _collect(raw)
            except Exception:
                continue
            if len(collected) >= max_results:
                break

        return collected[:max_results]

    async def _rss_news_fallback(
        self,
        query: str,
        count: int,
        country: str,
        search_lang: str,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        return await search_google_news_rss(
            query=query,
            category=category,
            count=count,
            country=country,
            search_lang=search_lang,
            timeout=min(15.0, self.timeout),
            transport=self._transport,
        )

    async def search_news(
        self,
        query: str,
        freshness: str | None = None,
        count: int = 8,
        country: str | None = None,
        search_lang: str | None = None,
        ui_lang: str | None = None,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query DDGS News + Google News Topic/Query RSS and merge/normalize results."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Search query must not be empty.")
        if len(cleaned_query) > 400:
            cleaned_query = cleaned_query[:400]

        cat = (category or "").strip().lower() or None
        is_generic_headlines = cleaned_query.lower() in (
            "top breaking news headlines",
            "latest news",
            "latest headlines",
            "breaking news",
        )
        if cat and is_generic_headlines:
            ddgs_query = _CATEGORY_DEFAULT_QUERIES.get(cat, f"{cat} latest news")
        elif cat and cat not in ("general", "world", "nation") and cat not in cleaned_query.lower():
            ddgs_query = f"{cleaned_query} {cat}".strip()
        else:
            ddgs_query = cleaned_query
        rss_query = ddgs_query if (cat and cat not in GOOGLE_NEWS_TOPIC_CODES) else cleaned_query
        timelimit = _to_ddgs_timelimit(freshness)
        safe_count = max(1, min(count, self.max_results_per_search, 20))
        eff_country = (country or self.country).strip().upper()
        eff_lang = (search_lang or self.search_lang).strip().lower()
        region = _to_ddgs_region(eff_country, eff_lang)

        async def _call_ddgs() -> list[dict[str, Any]]:
            return await retry_with_backoff(
                lambda: asyncio.to_thread(
                    self._run_ddgs_news_sync,
                    query=ddgs_query,
                    region=region,
                    timelimit=timelimit,
                    max_results=safe_count,
                ),
                is_retryable=lambda exc: not isinstance(exc, ValueError),
                max_retries=1,
                base_delay=0.35,
                operation_name="free_news_search",
            )

        ddgs_task = _call_ddgs()
        rss_task = self._rss_news_fallback(
            rss_query,
            max(4, safe_count // 2),
            eff_country,
            eff_lang,
            category=cat,
        )
        ddgs_res, rss_res = await asyncio.gather(ddgs_task, rss_task, return_exceptions=True)

        if isinstance(ddgs_res, Exception) and (isinstance(rss_res, Exception) or not rss_res):
            logger.warning("Free news search failed (%s)", type(ddgs_res).__name__)
            raise SearchProviderError(
                f"Free news search failed temporarily: {type(ddgs_res).__name__}",
                status_code="provider_outage",
            ) from ddgs_res

        normalized_ddgs: list[dict[str, Any]] = []
        if isinstance(ddgs_res, list):
            for item in ddgs_res:
                if not isinstance(item, dict):
                    continue
                url = str(item.get("url") or item.get("href") or "").strip()
                title = str(item.get("title") or "").strip()
                if not _is_valid_http_url(url) or not title:
                    continue
                publisher = (
                    str(item.get("source")).strip()
                    if isinstance(item.get("source"), str) and item.get("source").strip()
                    else _extract_domain(url)
                )
                if publisher and publisher.startswith("www."):
                    publisher = publisher[4:]
                pub_date = (
                    str(item.get("date")).strip()
                    if isinstance(item.get("date"), str) and item.get("date").strip()
                    else None
                )
                desc = (
                    str(item.get("body")).strip()
                    if isinstance(item.get("body"), str) and item.get("body").strip()
                    else None
                )
                normalized_ddgs.append(
                    {
                        "title": title,
                        "url": url,
                        "publisher": publisher,
                        "description": desc,
                        "published_at": pub_date,
                        "age": None,
                        "is_breaking": None,
                        "source_type": "news",
                    }
                )

        normalized_rss = rss_res if isinstance(rss_res, list) else []
        return _dedupe_merge(normalized_ddgs, normalized_rss, safe_count)

    async def _search_ddgs_web(
        self,
        *,
        query: str,
        timelimit: str | None,
        count: int,
        region: str,
    ) -> list[dict[str, Any]]:
        raw_results = await retry_with_backoff(
            lambda: asyncio.to_thread(
                self._run_ddgs_text_sync,
                query=query,
                region=region,
                timelimit=timelimit,
                max_results=count,
            ),
            is_retryable=lambda exc: not isinstance(exc, ValueError),
            max_retries=1,
            base_delay=0.35,
            operation_name="free_web_search",
        )
        normalized: list[dict[str, Any]] = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            url = str(item.get("href") or item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            if not _is_valid_http_url(url) or not title:
                continue
            normalized.append(
                {
                    "title": title,
                    "url": url,
                    "publisher": _extract_domain(url),
                    "description": (
                        str(item.get("body")).strip()
                        if isinstance(item.get("body"), str) and item.get("body").strip()
                        else None
                    ),
                    "published_at": None,
                    "age": None,
                    "is_breaking": None,
                    "source_type": "web",
                }
            )
        return normalized

    async def search_web(
        self,
        query: str,
        freshness: str | None = None,
        count: int = 8,
        country: str | None = None,
        search_lang: str | None = None,
        ui_lang: str | None = None,
        source: str = "all",
    ) -> list[dict[str, Any]]:
        """Query free web, Wikipedia, arXiv/OpenAlex research, YouTube videos, or social discussions."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Search query must not be empty.")
        if len(cleaned_query) > 400:
            cleaned_query = cleaned_query[:400]

        timelimit = _to_ddgs_timelimit(freshness)
        safe_count = max(1, min(count, self.max_results_per_search, 20))
        eff_country = (country or self.country).strip().upper()
        eff_lang = (search_lang or self.search_lang).strip().lower()
        region = _to_ddgs_region(eff_country, eff_lang)
        channel = (source or "all").strip().lower()

        if channel == "wikipedia":
            return await search_wikipedia(
                cleaned_query,
                count=safe_count,
                lang=eff_lang,
                timeout=self.timeout,
                transport=self._transport,
            )

        if channel == "research":
            return await search_research_papers(
                cleaned_query,
                count=safe_count,
                timeout=self.timeout,
                transport=self._transport,
            )

        if channel in ("youtube", "videos", "video"):
            return await search_videos(
                cleaned_query,
                count=safe_count,
                region=region,
                timelimit=timelimit,
                timeout=self.timeout,
            )

        if channel == "social":
            return await search_social_discussions(
                cleaned_query,
                count=safe_count,
                region=region,
                timeout=self.timeout,
                transport=self._transport,
            )

        if channel in ("web", "google"):
            try:
                return await self._search_ddgs_web(
                    query=cleaned_query,
                    timelimit=timelimit,
                    count=safe_count,
                    region=region,
                )
            except Exception as exc:
                logger.warning("DDGS web search failed (%s)", type(exc).__name__)
                raise SearchProviderError(
                    f"Free web search failed temporarily: {type(exc).__name__}",
                    status_code="provider_outage",
                ) from exc

        # Default 'all': blend multi-engine Web search + Wikipedia encyclopedia hits concurrently
        web_task = self._search_ddgs_web(
            query=cleaned_query,
            timelimit=timelimit,
            count=safe_count,
            region=region,
        )
        wiki_task = search_wikipedia(
            cleaned_query,
            count=2,
            lang=eff_lang,
            timeout=min(8.0, self.timeout),
            transport=self._transport,
        )
        web_res, wiki_res = await asyncio.gather(web_task, wiki_task, return_exceptions=True)

        if isinstance(web_res, Exception) and (isinstance(wiki_res, Exception) or not wiki_res):
            raise SearchProviderError(
                f"Free web search failed temporarily: {type(web_res).__name__}",
                status_code="provider_outage",
            ) from web_res

        web_list = web_res if isinstance(web_res, list) else []
        wiki_list = wiki_res if isinstance(wiki_res, list) else []
        return _dedupe_merge(web_list, wiki_list, safe_count)

    async def check_status(self, verify_live: bool = False) -> SearchProviderStatus:
        """Return ready status across all free open-source providers."""
        if verify_live:
            try:
                await self.search_web("India", count=1, source="web")
            except SearchProviderError as exc:
                return SearchProviderStatus(
                    provider=self.provider_name,
                    api_key_configured=True,
                    available=False,
                    status="provider_outage",
                    capabilities=list(self.capabilities),
                    message=str(exc),
                )
        return SearchProviderStatus(
            provider=self.provider_name,
            api_key_configured=True,
            available=True,
            status="available",
            capabilities=list(self.capabilities),
            message=(
                "Free open-source research active: DuckDuckGo/Bing Web & News, Google News RSS "
                "(World/Finance/Health/Sports/Science/Tech), Wikipedia, YouTube, arXiv, OpenAlex, and Social."
            ),
        )
