"""Safe webpage retrieval and article extraction using httpx, trafilatura, and BeautifulSoup."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
import trafilatura
from bs4 import BeautifulSoup

from app.core.resilience import retry_with_backoff
from app.research.dates import extract_mentioned_dates
from app.research.safety import (
    UnsafeURLError,
    validate_content_type,
    validate_public_url,
)

REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}
logger = logging.getLogger(__name__)


class WebpageReadError(Exception):
    """Raised when a webpage cannot be safely retrieved or extracted."""


class WebpageTransientError(WebpageReadError):
    """Raised on transient network or 5xx errors eligible for controlled retries."""


class WebpageHTTPStatusError(WebpageReadError):
    """Raised on non-recoverable HTTP errors (paywall, 404, rate limit, size cap)."""


class WebpageEmptyOrJSRequiredError(WebpageReadError):
    """Raised when HTTP retrieval returned empty or JS-dependent shell HTML."""


JS_DEPENDENT_MARKERS = (
    'id="root"',
    "id='root'",
    'id="app"',
    "id='app'",
    'id="__next"',
    'id="__nuxt"',
    "enable javascript",
    "javascript is required",
    "you need to enable javascript",
    "please turn javascript on",
)


def _looks_js_dependent(html_text: str, extracted_content: str) -> bool:
    """Detect minimal/placeholder HTML shells that require JavaScript rendering."""
    cleaned_len = len(extracted_content.strip())
    if cleaned_len >= 240:
        return False
    lower_html = html_text.lower()
    if any(marker in lower_html for marker in JS_DEPENDENT_MARKERS):
        return True
    if cleaned_len < 120 and lower_html.count("<script") >= 2:
        return True
    return False


def _clean_text(text: str) -> str:
    """Normalize excessive blank lines while preserving paragraph breaks."""
    lines = [line.strip() for line in text.splitlines()]
    cleaned_lines: list[str] = []
    previous_blank = False
    for line in lines:
        if not line:
            if not previous_blank:
                cleaned_lines.append("")
            previous_blank = True
        else:
            cleaned_lines.append(line)
            previous_blank = False
    return "\n".join(cleaned_lines).strip()


def _extract_with_trafilatura_and_bs4(
    html_text: str,
    final_url: str,
    content_type: str,
    max_extracted_chars: int,
) -> dict[str, Any]:
    """Extract main content and metadata using trafilatura with BeautifulSoup fallback."""
    if content_type == "text/plain":
        cleaned_plain = _clean_text(html_text)
        if not cleaned_plain:
            raise WebpageReadError("Webpage returned an empty plain-text response.")
        truncated = len(cleaned_plain) > max_extracted_chars
        return {
            "title": None,
            "publisher": (urlparse(final_url).hostname or "").removeprefix("www.") or None,
            "canonical_url": final_url,
            "published_at": None,
            "updated_at": None,
            "author": None,
            "content": cleaned_plain[:max_extracted_chars],
            "truncated": truncated,
        }

    soup = BeautifulSoup(html_text, "html.parser")

    def meta_content(*selectors: tuple[str, str]) -> str | None:
        for attr_name, attr_val in selectors:
            tag = soup.find("meta", attrs={attr_name: attr_val})
            if tag and tag.get("content"):
                val = str(tag["content"]).strip()
                if val:
                    return val
        return None

    canonical_tag = soup.find("link", rel=lambda v: v and "canonical" in v)
    bs_canonical = (
        str(canonical_tag["href"]).strip()
        if canonical_tag and canonical_tag.get("href")
        else None
    )
    bs_title = (
        meta_content(("property", "og:title"), ("name", "twitter:title"))
        or (soup.title.string.strip() if soup.title and soup.title.string else None)
    )
    bs_publisher = meta_content(("property", "og:site_name"), ("name", "publisher"))
    bs_published = meta_content(
        ("property", "article:published_time"),
        ("name", "pubdate"),
        ("name", "publishdate"),
        ("name", "date"),
    )
    bs_updated = meta_content(
        ("property", "article:modified_time"),
        ("property", "og:updated_time"),
        ("name", "lastmod"),
    )
    bs_author = meta_content(("name", "author"), ("property", "article:author"))

    # Inspect JSON-LD NewsArticle/Article metadata and <time datetime="...">
    ld_published: str | None = None
    ld_modified: str | None = None
    ld_publisher: str | None = None
    for ld_script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw_ld = ld_script.string or ld_script.get_text()
        if not raw_ld:
            continue
        try:
            ld_data = json.loads(raw_ld)
        except json.JSONDecodeError:
            continue
        items = ld_data if isinstance(ld_data, list) else [ld_data]
        for entry in items:
            if not isinstance(entry, dict):
                continue
            if not ld_published and isinstance(entry.get("datePublished"), str):
                ld_published = entry["datePublished"].strip() or None
            if not ld_modified and isinstance(entry.get("dateModified"), str):
                ld_modified = entry["dateModified"].strip() or None
            pub_obj = entry.get("publisher")
            if not ld_publisher and isinstance(pub_obj, dict) and isinstance(pub_obj.get("name"), str):
                ld_publisher = pub_obj["name"].strip() or None

    time_tag_dt: str | None = None
    if not (bs_published or ld_published):
        time_tag = soup.find("time", attrs={"datetime": True})
        if time_tag and time_tag.get("datetime"):
            time_tag_dt = str(time_tag["datetime"]).strip() or None

    traf_json_raw = trafilatura.extract(
        html_text,
        url=final_url,
        output_format="json",
        with_metadata=True,
        include_comments=False,
        include_tables=True,
    )

    traf_data: dict[str, Any] = {}
    if traf_json_raw:
        try:
            parsed = json.loads(traf_json_raw)
            if isinstance(parsed, dict):
                traf_data = parsed
        except json.JSONDecodeError:
            traf_data = {}

    extracted_body = str(traf_data.get("text") or "").strip()

    # Fallback to BeautifulSoup main/article/paragraph extraction if trafilatura yielded nothing
    if not extracted_body:
        for unwanted in soup(["script", "style", "noscript", "svg", "nav", "footer", "header"]):
            unwanted.decompose()
        root = soup.find("article") or soup.find("main") or soup.body or soup
        paragraphs = [
            p.get_text(" ", strip=True)
            for p in root.find_all(["p", "h1", "h2", "h3", "li"])
        ]
        extracted_body = _clean_text("\n\n".join(p for p in paragraphs if p))

    if not extracted_body:
        raise WebpageEmptyOrJSRequiredError(
            "Unable to extract readable article text from this webpage "
            "(it may be empty, paywalled, or require JavaScript)."
        )

    truncated = len(extracted_body) > max_extracted_chars
    final_content = extracted_body[:max_extracted_chars]

    hostname = (urlparse(final_url).hostname or "").lower().removeprefix("www.") or None
    title = str(traf_data.get("title") or "").strip() or bs_title
    publisher = (
        str(traf_data.get("sitename") or "").strip()
        or bs_publisher
        or ld_publisher
        or hostname
    )
    traf_date = str(traf_data.get("date") or "").strip() or None
    meta_published = bs_published or ld_published or time_tag_dt
    if meta_published and traf_date and meta_published.startswith(traf_date):
        published_at = meta_published
    else:
        published_at = traf_date or meta_published
    updated_at = bs_updated or ld_modified
    author = str(traf_data.get("author") or "").strip() or bs_author
    mentioned_dates = extract_mentioned_dates(final_content)

    canonical_url = bs_canonical or final_url
    if canonical_url.startswith("/"):
        canonical_url = urljoin(final_url, canonical_url)

    return {
        "title": title,
        "publisher": publisher,
        "canonical_url": canonical_url,
        "published_at": published_at,
        "updated_at": updated_at,
        "mentioned_dates": mentioned_dates,
        "author": author,
        "content": final_content,
        "truncated": truncated,
    }


class WebpageReader:
    """Safely fetches and extracts text from external HTTP/HTTPS webpages."""

    def __init__(
        self,
        timeout: float = 8.0,
        max_response_bytes: int = 6_000_000,
        max_extracted_chars: int = 10_000,
        max_redirects: int = 5,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.timeout = timeout
        self.max_response_bytes = max_response_bytes
        self.max_extracted_chars = max_extracted_chars
        self.max_redirects = max_redirects
        self._transport = transport

    async def _download_http_body(self, url: str) -> tuple[str, str, str, bytes]:
        """Validate URL/redirects and download bounded raw bytes over HTTPX."""
        current_url = await validate_public_url(url)

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept": (
                "text/html,application/xhtml+xml,application/xml;q=0.9,"
                "text/plain;q=0.8,*/*;q=0.7"
            ),
            "Accept-Language": "en-IN,en-US;q=0.9,en;q=0.8",
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-User": "?1",
            "Upgrade-Insecure-Requests": "1",
        }
        timeout = httpx.Timeout(self.timeout, connect=4.0)
        client_kwargs: dict[str, Any] = {
            "timeout": timeout,
            "follow_redirects": False,
            "cookies": None,
            "trust_env": False,
        }
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        async def _attempt_fetch() -> tuple[str, str, str, bytes]:
            nonlocal current_url
            hop_url = current_url
            try:
                async with httpx.AsyncClient(**client_kwargs) as client:
                    for redirect_hop in range(self.max_redirects + 1):
                        async with client.stream("GET", hop_url, headers=headers) as response:
                            if response.status_code in REDIRECT_STATUS_CODES:
                                location = response.headers.get("location")
                                if not location:
                                    raise WebpageHTTPStatusError(
                                        f"Webpage returned redirect {response.status_code} without Location header."
                                    )
                                if redirect_hop >= self.max_redirects:
                                    raise WebpageHTTPStatusError(
                                        f"Exceeded maximum redirects ({self.max_redirects})."
                                    )
                                next_url = urljoin(hop_url, location.strip())
                                hop_url = await validate_public_url(next_url)
                                continue

                            if response.status_code in (401, 403):
                                raise WebpageHTTPStatusError(
                                    f"Webpage access denied or paywalled (HTTP {response.status_code})."
                                )
                            if response.status_code == 404:
                                raise WebpageHTTPStatusError("Webpage not found (HTTP 404).")
                            if response.status_code == 429:
                                raise WebpageHTTPStatusError("Rate limited by target website (HTTP 429).")
                            if response.status_code >= 500:
                                raise WebpageTransientError(
                                    f"Webpage returned transient server error HTTP {response.status_code}."
                                )
                            if response.status_code >= 400:
                                raise WebpageHTTPStatusError(
                                    f"Webpage returned HTTP {response.status_code}."
                                )

                            ctype = validate_content_type(
                                response.headers.get("content-type")
                            )

                            # Reject obviously massive payloads upfront, while capping normal HTML at max_response_bytes
                            hard_ceiling = max(self.max_response_bytes * 4, 24_000_000)
                            content_length_hdr = response.headers.get("content-length")
                            if content_length_hdr:
                                try:
                                    if int(content_length_hdr) > hard_ceiling:
                                        raise WebpageHTTPStatusError(
                                            f"Webpage exceeds maximum response size of {hard_ceiling} bytes."
                                        )
                                except ValueError:
                                    pass

                            chunks: list[bytes] = []
                            total_bytes = 0
                            async for chunk in response.aiter_bytes():
                                remaining_bytes = self.max_response_bytes - total_bytes
                                if remaining_bytes <= 0:
                                    break
                                if len(chunk) > remaining_bytes:
                                    chunks.append(chunk[:remaining_bytes])
                                    total_bytes += remaining_bytes
                                    break
                                chunks.append(chunk)
                                total_bytes += len(chunk)

                            body_bytes = b"".join(chunks)
                            enc = response.encoding or "utf-8"
                            return hop_url, ctype, enc, body_bytes
                    raise WebpageHTTPStatusError(
                        f"Exceeded maximum redirects ({self.max_redirects})."
                    )
            except (UnsafeURLError, WebpageHTTPStatusError, WebpageTransientError, WebpageReadError):
                raise
            except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                raise WebpageTransientError(
                    f"Transient error fetching webpage: {type(exc).__name__}"
                ) from exc
            except httpx.RequestError as exc:
                raise WebpageReadError(
                    f"Network error fetching webpage: {type(exc).__name__}"
                ) from exc

        current_url, content_type, encoding, raw_bytes = await retry_with_backoff(
            _attempt_fetch,
            is_retryable=lambda exc: isinstance(exc, WebpageTransientError),
            max_retries=1,
            base_delay=0.25,
            operation_name="webpage_http_fetch",
        )

        if not raw_bytes.strip():
            raise WebpageEmptyOrJSRequiredError("Webpage returned an empty response body.")

        return current_url, content_type, encoding, raw_bytes

    async def fetch_and_extract(self, url: str) -> dict[str, Any]:
        """Validate URL and redirects, download bounded HTML, and extract article text."""
        current_url, content_type, encoding, raw_bytes = await self._download_http_body(url)
        html_text = raw_bytes.decode(encoding, errors="replace")
        extracted = await asyncio.to_thread(
            _extract_with_trafilatura_and_bs4,
            html_text,
            current_url,
            content_type,
            self.max_extracted_chars,
        )
        extracted["final_url"] = current_url
        extracted["fetch_method"] = "http"
        extracted["browser_rendered"] = False
        extracted["extracted_characters"] = len(str(extracted.get("content") or ""))
        return extracted

    async def fetch_with_fallback(
        self,
        url: str,
        *,
        browser_reader: Any | None = None,
        check_browser_budget: Any | None = None,
        on_stage: Any | None = None,
    ) -> dict[str, Any]:
        """Attempt HTTP extraction first, falling back to Playwright only when JS rendering is needed."""
        if on_stage is not None:
            await on_stage("Reading webpage...")

        partial_http: dict[str, Any] | None = None
        needs_browser = False
        http_error: Exception | None = None

        try:
            current_url, content_type, encoding, raw_bytes = await self._download_http_body(url)
            html_text = raw_bytes.decode(encoding, errors="replace")
            if on_stage is not None:
                await on_stage("Extracting webpage content...")
            extracted = await asyncio.to_thread(
                _extract_with_trafilatura_and_bs4,
                html_text,
                current_url,
                content_type,
                self.max_extracted_chars,
            )
            extracted["final_url"] = current_url
            extracted["fetch_method"] = "http"
            extracted["browser_rendered"] = False
            extracted["extracted_characters"] = len(str(extracted.get("content") or ""))

            if content_type != "text/plain" and _looks_js_dependent(
                html_text, str(extracted.get("content") or "")
            ):
                partial_http = extracted
                needs_browser = True
            else:
                return extracted
        except (UnsafeURLError, WebpageHTTPStatusError):
            raise
        except WebpageEmptyOrJSRequiredError as exc:
            http_error = exc
            needs_browser = True
        except WebpageReadError:
            raise

        if not needs_browser:
            raise WebpageReadError("Webpage extraction did not succeed.")

        if browser_reader is None or not getattr(browser_reader, "enabled", False):
            if http_error is not None:
                raise http_error
            raise WebpageEmptyOrJSRequiredError(
                "Webpage appears to require JavaScript rendering, and browser rendering is disabled."
            )

        if check_browser_budget is not None:
            check_browser_budget()

        if on_stage is not None:
            await on_stage("JavaScript rendering required...")

        try:
            browser_result = await browser_reader.fetch_and_extract(url, on_stage=on_stage)
        except UnsafeURLError:
            raise
        except Exception as exc:
            if on_stage is not None:
                await on_stage("Browser extraction failed.")
            raise WebpageReadError(str(exc)) from exc

        if on_stage is not None:
            await on_stage("Browser extraction completed.")
        return browser_result
