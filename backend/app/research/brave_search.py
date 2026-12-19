"""Brave Search API provider for news search, web search, and status checks."""

from __future__ import annotations

import logging
import re
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from app.core.resilience import retry_with_backoff
from app.research.models import SearchProviderStatus

logger = logging.getLogger(__name__)

BRAVE_NEWS_SEARCH_URL = "https://api.search.brave.com/res/v1/news/search"
BRAVE_WEB_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"

VALID_SHORT_FRESHNESS = {"pd", "pw", "pm", "py"}
DATE_RANGE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}to\d{4}-\d{2}-\d{2}$")


class SearchProviderError(Exception):
    """Structured error raised by the search provider without exposing secrets."""

    def __init__(
        self,
        message: str,
        status_code: str = "unknown_error",
        *,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


def validate_freshness(freshness: str | None) -> str | None:
    """Validate Brave Search freshness filter values."""
    if freshness is None:
        return None
    cleaned = freshness.strip()
    if not cleaned:
        return None
    if cleaned in VALID_SHORT_FRESHNESS or DATE_RANGE_PATTERN.match(cleaned):
        return cleaned
    raise ValueError(
        "Invalid freshness value. Allowed values: 'pd' (24h), 'pw' (7d), "
        "'pm' (31d), 'py' (365d), or 'YYYY-MM-DDtoYYYY-MM-DD'."
    )


def _extract_domain(url: str) -> str | None:
    """Extract normalized hostname from a URL without leading 'www.'."""
    hostname = (urlparse(url).hostname or "").strip().lower()
    if not hostname:
        return None
    return hostname[4:] if hostname.startswith("www.") else hostname


class BraveSearchProvider:
    """Async client for Brave News Search and Brave Web Search APIs."""

    provider_name = "brave"
    capabilities = ["news_search", "web_search", "webpage_reading"]

    def __init__(
        self,
        api_key: str = "",
        country: str = "IN",
        search_lang: str = "en",
        ui_lang: str = "en-IN",
        timeout: float = 20.0,
        max_results_per_search: int = 10,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.country = (country or "IN").strip()
        self.search_lang = (search_lang or "en").strip()
        self.ui_lang = (ui_lang or "en-IN").strip()
        self.timeout = timeout
        self.max_results_per_search = max(1, min(max_results_per_search, 20))
        self._transport = transport
        self._cached_status: tuple[float, SearchProviderStatus] | None = None

    @property
    def is_configured(self) -> bool:
        """Return True if an API key is present (without exposing the key)."""
        return bool(self._api_key)

    def _build_headers(self) -> dict[str, str]:
        return {
            "Accept": "application/json",
            "X-Subscription-Token": self._api_key,
        }

    async def _request(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        if not self.is_configured:
            raise SearchProviderError(
                "Brave Search API key is not configured. Set BRAVE_SEARCH_API_KEY in backend .env.",
                status_code="missing_configuration",
            )

        timeout = httpx.Timeout(self.timeout, connect=5.0)
        client_kwargs: dict[str, Any] = {
            "timeout": timeout,
            "follow_redirects": False,
            "trust_env": False,
        }
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        async def _single_attempt() -> dict[str, Any]:
            try:
                async with httpx.AsyncClient(**client_kwargs) as client:
                    response = await client.get(url, params=params, headers=self._build_headers())
            except httpx.TimeoutException as exc:
                raise SearchProviderError(
                    f"Brave Search request timed out after {self.timeout:.0f}s.",
                    status_code="provider_outage",
                    retryable=True,
                ) from exc
            except (httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                raise SearchProviderError(
                    f"Unable to reach Brave Search API: {type(exc).__name__}",
                    status_code="provider_outage",
                    retryable=True,
                ) from exc
            except httpx.RequestError as exc:
                raise SearchProviderError(
                    f"Unable to reach Brave Search API: {type(exc).__name__}",
                    status_code="provider_outage",
                    retryable=False,
                ) from exc

            if response.status_code == 401:
                raise SearchProviderError(
                    "Brave Search API authentication failed (HTTP 401). Check BRAVE_SEARCH_API_KEY.",
                    status_code="authentication_failed",
                    retryable=False,
                )
            if response.status_code in (402, 403):
                raise SearchProviderError(
                    f"Brave Search API plan or credit limit reached (HTTP {response.status_code}).",
                    status_code="insufficient_plan",
                    retryable=False,
                )
            if response.status_code == 422:
                raise SearchProviderError(
                    "Brave Search rejected the query parameters (HTTP 422).",
                    status_code="unknown_error",
                    retryable=False,
                )
            if response.status_code == 429:
                raise SearchProviderError(
                    "Brave Search API rate limit or monthly quota exceeded (HTTP 429).",
                    status_code="rate_limited",
                    retryable=False,
                )
            if response.status_code >= 500:
                raise SearchProviderError(
                    f"Brave Search service is currently unavailable (HTTP {response.status_code}).",
                    status_code="provider_outage",
                    retryable=True,
                )
            if response.status_code >= 400:
                raise SearchProviderError(
                    f"Brave Search request failed with HTTP {response.status_code}.",
                    status_code="unknown_error",
                    retryable=False,
                )

            try:
                data = response.json()
            except ValueError as exc:
                raise SearchProviderError(
                    "Brave Search returned invalid JSON.",
                    status_code="provider_outage",
                    retryable=False,
                ) from exc

            if not isinstance(data, dict):
                raise SearchProviderError(
                    "Brave Search returned an unexpected response structure.",
                    status_code="provider_outage",
                    retryable=False,
                )
            return data

        try:
            return await retry_with_backoff(
                _single_attempt,
                is_retryable=lambda exc: isinstance(exc, SearchProviderError) and exc.retryable,
                max_retries=2,
                base_delay=0.35,
                operation_name="brave_search",
            )
        except SearchProviderError as exc:
            logger.warning("Brave Search failed [%s]: %s", exc.status_code, exc)
            raise

    async def search_news(
        self,
        query: str,
        freshness: str | None = None,
        count: int = 5,
        country: str | None = None,
        search_lang: str | None = None,
        ui_lang: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query Brave News Search (/res/v1/news/search) and normalize results."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Search query must not be empty.")
        if len(cleaned_query) > 400:
            cleaned_query = cleaned_query[:400]

        validated_freshness = validate_freshness(freshness)
        safe_count = max(1, min(count, self.max_results_per_search, 50))

        params: dict[str, Any] = {
            "q": cleaned_query,
            "country": (country or self.country).strip().upper(),
            "search_lang": (search_lang or self.search_lang).strip().lower(),
            "ui_lang": (ui_lang or self.ui_lang).strip(),
            "count": safe_count,
        }
        if validated_freshness:
            params["freshness"] = validated_freshness

        data = await self._request(BRAVE_NEWS_SEARCH_URL, params)
        raw_results = data.get("results") or []
        if not isinstance(raw_results, list):
            return []

        normalized: list[dict[str, Any]] = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            if not url or not title:
                continue

            meta_url = item.get("meta_url") if isinstance(item.get("meta_url"), dict) else {}
            hostname = meta_url.get("hostname") if isinstance(meta_url.get("hostname"), str) else None
            publisher = (
                item.get("source")
                if isinstance(item.get("source"), str) and item.get("source").strip()
                else hostname
            )
            if publisher and publisher.startswith("www."):
                publisher = publisher[4:]
            if not publisher:
                publisher = _extract_domain(url)

            page_age = item.get("page_age")
            published_at = str(page_age).strip() if isinstance(page_age, str) and page_age.strip() else None

            age_val = item.get("age")
            age = str(age_val).strip() if isinstance(age_val, str) and age_val.strip() else None

            desc_val = item.get("description")
            description = (
                str(desc_val).strip() if isinstance(desc_val, str) and desc_val.strip() else None
            )

            breaking_val = item.get("breaking")
            is_breaking = breaking_val if isinstance(breaking_val, bool) else None

            normalized.append(
                {
                    "title": title,
                    "url": url,
                    "publisher": publisher,
                    "description": description,
                    "published_at": published_at,
                    "age": age,
                    "is_breaking": is_breaking,
                    "source_type": "news",
                }
            )

        return normalized

    async def search_web(
        self,
        query: str,
        freshness: str | None = None,
        count: int = 5,
        country: str | None = None,
        search_lang: str | None = None,
        ui_lang: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query Brave Web Search (/res/v1/web/search) and normalize results."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Search query must not be empty.")
        if len(cleaned_query) > 400:
            cleaned_query = cleaned_query[:400]

        validated_freshness = validate_freshness(freshness)
        safe_count = max(1, min(count, self.max_results_per_search, 20))

        params: dict[str, Any] = {
            "q": cleaned_query,
            "country": (country or self.country).strip().upper(),
            "search_lang": (search_lang or self.search_lang).strip().lower(),
            "ui_lang": (ui_lang or self.ui_lang).strip(),
            "count": safe_count,
        }
        if validated_freshness:
            params["freshness"] = validated_freshness

        data = await self._request(BRAVE_WEB_SEARCH_URL, params)
        web_block = data.get("web") if isinstance(data.get("web"), dict) else {}
        raw_results = web_block.get("results") or []
        if not isinstance(raw_results, list):
            return []

        normalized: list[dict[str, Any]] = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            if not url or not title:
                continue

            profile = item.get("profile") if isinstance(item.get("profile"), dict) else {}
            meta_url = item.get("meta_url") if isinstance(item.get("meta_url"), dict) else {}

            publisher = (
                (profile.get("long_name") if isinstance(profile.get("long_name"), str) else None)
                or (profile.get("name") if isinstance(profile.get("name"), str) else None)
                or (meta_url.get("hostname") if isinstance(meta_url.get("hostname"), str) else None)
                or _extract_domain(url)
            )
            if publisher and publisher.startswith("www."):
                publisher = publisher[4:]

            page_age = item.get("page_age")
            published_at = str(page_age).strip() if isinstance(page_age, str) and page_age.strip() else None

            age_val = item.get("age")
            age = str(age_val).strip() if isinstance(age_val, str) and age_val.strip() else None

            desc_val = item.get("description")
            description = (
                str(desc_val).strip() if isinstance(desc_val, str) and desc_val.strip() else None
            )

            normalized.append(
                {
                    "title": title,
                    "url": url,
                    "publisher": publisher,
                    "description": description,
                    "published_at": published_at,
                    "age": age,
                    "is_breaking": None,
                    "source_type": "web",
                }
            )

        return normalized

    async def check_status(self, verify_live: bool = False) -> SearchProviderStatus:
        """Return search provider availability and configuration state without leaking keys."""
        if not self.is_configured:
            return SearchProviderStatus(
                provider=self.provider_name,
                api_key_configured=False,
                available=False,
                status="missing_configuration",
                capabilities=list(self.capabilities),
                message=(
                    "Brave Search API key is not configured. Set BRAVE_SEARCH_API_KEY in "
                    "backend .env to enable internet search. Local Qwen chat remains active."
                ),
            )

        if (
            not verify_live
            and self._cached_status is not None
            and (time.monotonic() - self._cached_status[0]) < 60.0
        ):
            return self._cached_status[1]

        if not verify_live and self._cached_status is None:
            # Perform one lightweight probe on first status check if configured
            verify_live = True

        if not verify_live and self._cached_status is not None:
            return self._cached_status[1]

        try:
            await self._request(
                BRAVE_WEB_SEARCH_URL,
                {
                    "q": "India",
                    "country": self.country,
                    "search_lang": self.search_lang,
                    "ui_lang": self.ui_lang,
                    "count": 1,
                },
            )
            status_obj = SearchProviderStatus(
                provider=self.provider_name,
                api_key_configured=True,
                available=True,
                status="available",
                capabilities=list(self.capabilities),
                message="Brave Search API is configured and reachable.",
            )
        except SearchProviderError as exc:
            mapped_status = (
                exc.status_code
                if exc.status_code
                in {
                    "missing_configuration",
                    "authentication_failed",
                    "insufficient_plan",
                    "rate_limited",
                    "provider_outage",
                }
                else "unknown_error"
            )
            status_obj = SearchProviderStatus(
                provider=self.provider_name,
                api_key_configured=True,
                available=False,
                status=mapped_status,  # type: ignore[arg-type]
                capabilities=list(self.capabilities),
                message=str(exc),
            )

        self._cached_status = (time.monotonic(), status_obj)
        return status_obj
