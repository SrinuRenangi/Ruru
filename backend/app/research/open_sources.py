"""Free, zero-API-key multi-source research fetchers (Wikipedia, arXiv, OpenAlex, YouTube, Social, Google News Topic RSS)."""

from __future__ import annotations

import asyncio
from itertools import zip_longest
import logging
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote_plus, urlparse

import httpx

logger = logging.getLogger(__name__)

_TAG_RE = re.compile(r"<[^>]+>")

GOOGLE_NEWS_TOPIC_CODES: dict[str, str] = {
    "world": "WORLD",
    "nation": "NATION",
    "finance": "BUSINESS",
    "economy": "BUSINESS",
    "business": "BUSINESS",
    "technology": "TECHNOLOGY",
    "science": "SCIENCE",
    "research": "SCIENCE",
    "health": "HEALTH",
    "sports": "SPORTS",
    "entertainment": "ENTERTAINMENT",
    "politics": "NATION",
}


def _extract_domain(url: str) -> str | None:
    hostname = (urlparse(url).hostname or "").strip().lower()
    if not hostname:
        return None
    return hostname[4:] if hostname.startswith("www.") else hostname


def _strip_html(raw: str | None) -> str:
    if not raw:
        return ""
    return " ".join(_TAG_RE.sub(" ", raw).split())


def _reconstruct_openalex_abstract(inverted_index: Any) -> str | None:
    """Reconstruct readable abstract text from OpenAlex inverted-index JSON."""
    if not isinstance(inverted_index, dict) or not inverted_index:
        return None
    positions: list[tuple[int, str]] = []
    for word, locs in inverted_index.items():
        if not isinstance(word, str) or not isinstance(locs, list):
            continue
        for pos in locs:
            if isinstance(pos, int):
                positions.append((pos, word))
    if not positions:
        return None
    positions.sort(key=lambda item: item[0])
    text = " ".join(w for _, w in positions[:220]).strip()
    return text or None


async def search_wikipedia(
    query: str,
    *,
    count: int = 5,
    lang: str = "en",
    timeout: float = 15.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Query Wikipedia public API for matching articles and full clean introductory extracts."""
    safe_lang = (lang or "en").strip().lower()
    if not safe_lang.isalpha() or len(safe_lang) > 5:
        safe_lang = "en"
    base_url = f"https://{safe_lang}.wikipedia.org/w/api.php"
    safe_count = max(1, min(count, 10))

    kwargs: dict[str, Any] = {
        "timeout": httpx.Timeout(timeout, connect=5.0),
        "headers": {"User-Agent": "LocalNewsAI/1.0 (+http://localhost)"},
        "follow_redirects": True,
        "trust_env": False,
    }
    if transport is not None:
        kwargs["transport"] = transport

    try:
        async with httpx.AsyncClient(**kwargs) as client:
            search_resp = await client.get(
                base_url,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "format": "json",
                    "srlimit": safe_count,
                },
            )
            search_resp.raise_for_status()
            search_data = search_resp.json()
            hits = ((search_data.get("query") or {}).get("search")) or []
            if not hits:
                return []

            page_ids = [str(item["pageid"]) for item in hits if isinstance(item, dict) and item.get("pageid")]
            extracts_by_id: dict[str, dict[str, Any]] = {}
            if page_ids:
                ext_resp = await client.get(
                    base_url,
                    params={
                        "action": "query",
                        "pageids": "|".join(page_ids),
                        "prop": "extracts|info",
                        "inprop": "url",
                        "exintro": "1",
                        "explaintext": "1",
                        "format": "json",
                    },
                )
                if ext_resp.status_code == 200:
                    ext_data = ext_resp.json()
                    extracts_by_id = ((ext_data.get("query") or {}).get("pages")) or {}
    except Exception as exc:
        logger.warning("Wikipedia search error (%s)", type(exc).__name__)
        return []

    results: list[dict[str, Any]] = []
    for item in hits[:safe_count]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        pid = str(item.get("pageid") or "")
        if not title:
            continue
        page_info = extracts_by_id.get(pid) if isinstance(extracts_by_id, dict) else None
        url = (
            str(page_info.get("fullurl")).strip()
            if isinstance(page_info, dict) and page_info.get("fullurl")
            else f"https://{safe_lang}.wikipedia.org/wiki/{quote_plus(title.replace(' ', '_'))}"
        )
        intro = (
            str(page_info.get("extract")).strip()
            if isinstance(page_info, dict) and page_info.get("extract")
            else _strip_html(str(item.get("snippet") or ""))
        )
        ts = str(item.get("timestamp") or "").strip() or None
        results.append(
            {
                "title": f"{title} — Wikipedia",
                "url": url,
                "publisher": f"Wikipedia ({safe_lang})",
                "description": intro[:1500] if intro else None,
                "published_at": ts,
                "age": None,
                "is_breaking": None,
                "source_type": "wikipedia",
            }
        )
    return results


async def search_research_papers(
    query: str,
    *,
    count: int = 6,
    timeout: float = 15.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Query free academic research archives (arXiv + OpenAlex) concurrently."""
    per_source = max(2, min(count, 10))
    kwargs: dict[str, Any] = {
        "timeout": httpx.Timeout(timeout, connect=5.0),
        "headers": {"User-Agent": "LocalNewsAI/1.0 (+http://localhost)"},
        "follow_redirects": True,
        "trust_env": False,
    }
    if transport is not None:
        kwargs["transport"] = transport

    async def _fetch_arxiv(client: httpx.AsyncClient) -> list[dict[str, Any]]:
        try:
            resp = await client.get(
                "https://export.arxiv.org/api/query",
                params={"search_query": f"all:{query}", "start": 0, "max_results": per_source},
            )
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
        except Exception as exc:
            logger.warning("arXiv query error (%s)", type(exc).__name__)
            return []

        ns = {"atom": "http://www.w3.org/2005/Atom"}
        out: list[dict[str, Any]] = []
        for entry in root.findall("atom:entry", ns)[:per_source]:
            title = " ".join((entry.findtext("atom:title", default="", namespaces=ns) or "").split())
            url = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
            summary = " ".join((entry.findtext("atom:summary", default="", namespaces=ns) or "").split())
            published = (entry.findtext("atom:published", default="", namespaces=ns) or "").strip() or None
            if not title or not url:
                continue
            out.append(
                {
                    "title": title,
                    "url": url,
                    "publisher": "arXiv",
                    "description": summary[:1200] if summary else None,
                    "published_at": published,
                    "age": None,
                    "is_breaking": None,
                    "source_type": "research",
                }
            )
        return out

    async def _fetch_openalex(client: httpx.AsyncClient) -> list[dict[str, Any]]:
        try:
            resp = await client.get(
                "https://api.openalex.org/works",
                params={"search": query, "per-page": per_source},
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.warning("OpenAlex query error (%s)", type(exc).__name__)
            return []

        out: list[dict[str, Any]] = []
        for work in (data.get("results") or [])[:per_source]:
            if not isinstance(work, dict):
                continue
            title = str(work.get("title") or "").strip()
            oa_loc = work.get("primary_location") if isinstance(work.get("primary_location"), dict) else {}
            url = (
                str(oa_loc.get("landing_page_url") or "").strip()
                or str(work.get("doi") or "").strip()
                or str(work.get("id") or "").strip()
            )
            if not title or not url:
                continue
            pub_date = str(work.get("publication_date") or "").strip() or (
                str(work.get("publication_year")) if work.get("publication_year") else None
            )
            abstract = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
            source_obj = (oa_loc.get("source") if isinstance(oa_loc.get("source"), dict) else {}) or {}
            venue = str(source_obj.get("display_name") or "").strip() or "OpenAlex Research"
            out.append(
                {
                    "title": title,
                    "url": url,
                    "publisher": venue,
                    "description": abstract,
                    "published_at": pub_date,
                    "age": None,
                    "is_breaking": None,
                    "source_type": "research",
                }
            )
        return out

    async with httpx.AsyncClient(**kwargs) as client:
        arxiv_res, openalex_res = await asyncio.gather(_fetch_arxiv(client), _fetch_openalex(client))

    merged: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    interleaved = [item for pair in zip_longest(arxiv_res, openalex_res) for item in pair if item is not None]
    for item in interleaved:
        key = item["url"].rstrip("/").lower()
        if key in seen_urls:
            continue
        seen_urls.add(key)
        merged.append(item)
        if len(merged) >= count:
            break
    return merged


async def search_videos(
    query: str,
    *,
    count: int = 5,
    region: str = "in-en",
    timelimit: str | None = None,
    timeout: float = 15.0,
) -> list[dict[str, Any]]:
    """Search public videos (YouTube/DDGS video index, with site:youtube.com text fallback)."""
    safe_count = max(1, min(count, 15))

    def _sync_videos() -> list[dict[str, Any]]:
        from ddgs import DDGS

        return list(
            DDGS(timeout=int(max(5, timeout))).videos(
                query,
                region=region,
                timelimit=timelimit if timelimit in ("d", "w", "m") else None,
                max_results=safe_count,
            )
            or []
        )

    def _sync_youtube_fallback() -> list[dict[str, Any]]:
        from ddgs import DDGS

        return list(
            DDGS(timeout=int(max(5, timeout))).text(
                f"site:youtube.com {query}",
                region=region,
                timelimit=timelimit if timelimit in ("d", "w", "m", "y") else None,
                max_results=safe_count,
            )
            or []
        )

    raw: list[dict[str, Any]] = []
    used_text_fallback = False
    try:
        raw = await asyncio.to_thread(_sync_videos)
    except Exception as exc:
        logger.info("DDGS videos returned none (%s); trying site:youtube.com search", type(exc).__name__)
        raw = []

    if not raw:
        used_text_fallback = True
        try:
            raw = await asyncio.to_thread(_sync_youtube_fallback)
        except Exception as exc:
            logger.warning("YouTube fallback search error (%s)", type(exc).__name__)
            return []

    out: list[dict[str, Any]] = []
    for item in raw[:safe_count]:
        if not isinstance(item, dict):
            continue
        if used_text_fallback:
            url = str(item.get("href") or item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            if not url or not title:
                continue
            out.append(
                {
                    "title": title,
                    "url": url,
                    "publisher": "YouTube",
                    "description": str(item.get("body") or "").strip()[:800] or None,
                    "published_at": None,
                    "age": None,
                    "is_breaking": None,
                    "source_type": "video",
                }
            )
            continue

        url = str(item.get("content") or item.get("url") or "").strip()
        title = str(item.get("title") or "").strip()
        if not url or not title:
            continue
        uploader = str(item.get("uploader") or "").strip() or None
        publisher_name = str(item.get("publisher") or "").strip() or "YouTube / Video"
        publisher = f"{publisher_name} ({uploader})" if uploader else publisher_name
        duration = str(item.get("duration") or "").strip()
        desc = str(item.get("description") or "").strip()
        if duration and desc:
            desc = f"[{duration}] {desc}"
        pub_date = str(item.get("published") or "").strip() or None
        out.append(
            {
                "title": title,
                "url": url,
                "publisher": publisher,
                "description": desc[:800] if desc else None,
                "published_at": pub_date,
                "age": None,
                "is_breaking": None,
                "source_type": "video",
            }
        )
    return out


async def search_social_discussions(
    query: str,
    *,
    count: int = 8,
    region: str = "in-en",
    timeout: float = 15.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Search public social discussions across Hacker News and Reddit/X/Bluesky/Mastodon index."""
    safe_count = max(2, min(count, 15))
    per_branch = max(2, (safe_count + 1) // 2)

    kwargs: dict[str, Any] = {
        "timeout": httpx.Timeout(timeout, connect=5.0),
        "headers": {"User-Agent": "LocalNewsAI/1.0 (+http://localhost)"},
        "follow_redirects": True,
        "trust_env": False,
    }
    if transport is not None:
        kwargs["transport"] = transport

    async def _fetch_hn() -> list[dict[str, Any]]:
        try:
            async with httpx.AsyncClient(**kwargs) as client:
                resp = await client.get(
                    "https://hn.algolia.com/api/v1/search",
                    params={"query": query, "hitsPerPage": per_branch},
                )
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            logger.warning("Hacker News search error (%s)", type(exc).__name__)
            return []

        out: list[dict[str, Any]] = []
        for hit in (data.get("hits") or [])[:per_branch]:
            if not isinstance(hit, dict):
                continue
            title = str(hit.get("title") or hit.get("story_title") or "").strip()
            oid = str(hit.get("objectID") or "").strip()
            hn_url = f"https://news.ycombinator.com/item?id={oid}" if oid else ""
            ext_url = str(hit.get("url") or "").strip()
            url = hn_url or ext_url
            if not title or not url:
                continue
            points = hit.get("points")
            comments = hit.get("num_comments")
            desc = _strip_html(str(hit.get("story_text") or hit.get("comment_text") or ""))
            meta = f"Hacker News discussion ({points or 0} pts, {comments or 0} comments)"
            out.append(
                {
                    "title": title,
                    "url": url,
                    "publisher": "Hacker News",
                    "description": f"{meta}. {desc}".strip()[:800],
                    "published_at": str(hit.get("created_at") or "").strip() or None,
                    "age": None,
                    "is_breaking": None,
                    "source_type": "social",
                }
            )
        return out

    def _sync_social_web() -> list[dict[str, Any]]:
        from ddgs import DDGS

        social_q = f"(site:reddit.com OR site:x.com OR site:bsky.app OR site:mastodon.social) {query}"
        return list(
            DDGS(timeout=int(max(5, timeout))).text(
                social_q,
                region=region,
                max_results=per_branch,
            )
            or []
        )

    hn_task = _fetch_hn()
    ddgs_task = asyncio.to_thread(_sync_social_web)
    hn_res, ddgs_raw = await asyncio.gather(hn_task, ddgs_task, return_exceptions=True)

    results: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    if isinstance(hn_res, list):
        for item in hn_res:
            seen_urls.add(item["url"].rstrip("/").lower())
            results.append(item)

    if isinstance(ddgs_raw, list):
        for item in ddgs_raw:
            if not isinstance(item, dict):
                continue
            url = str(item.get("href") or item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            if not url or not title:
                continue
            key = url.rstrip("/").lower()
            if key in seen_urls:
                continue
            seen_urls.add(key)
            results.append(
                {
                    "title": title,
                    "url": url,
                    "publisher": _extract_domain(url) or "Social Web",
                    "description": str(item.get("body") or "").strip()[:800] or None,
                    "published_at": None,
                    "age": None,
                    "is_breaking": None,
                    "source_type": "social",
                }
            )
    return results[:safe_count]


async def search_google_news_rss(
    *,
    query: str,
    category: str | None = None,
    count: int = 8,
    country: str = "IN",
    search_lang: str = "en",
    timeout: float = 15.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Fetch public Google News RSS by topic category (World/Finance/Health/Sports/etc.) or query."""
    gl = (country or "IN").strip().upper()
    if gl == "ALL":
        gl = "US"
    lang = (search_lang or "en").strip().lower()
    hl = f"{lang}-{gl}"

    cat_key = (category or "").strip().lower()
    topic_code = GOOGLE_NEWS_TOPIC_CODES.get(cat_key)

    # Use topic headline stream or top headlines RSS for broad headline requests
    q_lower = query.strip().lower()
    if topic_code and len(query.split()) <= 4:
        rss_url = (
            f"https://news.google.com/rss/headlines/section/topic/{topic_code}"
            f"?hl={quote_plus(hl)}&gl={quote_plus(gl)}&ceid={quote_plus(gl)}:{quote_plus(lang)}"
        )
    elif q_lower in ("", "top breaking news headlines", "latest news", "latest headlines", "breaking news"):
        rss_url = f"https://news.google.com/rss?hl={quote_plus(hl)}&gl={quote_plus(gl)}&ceid={quote_plus(gl)}:{quote_plus(lang)}"
    else:
        full_q = f"{query} {cat_key}".strip() if cat_key and cat_key not in ("general", "world") and cat_key not in query.lower() else query
        rss_url = (
            f"https://news.google.com/rss/search?q={quote_plus(full_q)}"
            f"&hl={quote_plus(hl)}&gl={quote_plus(gl)}&ceid={quote_plus(gl)}:{quote_plus(lang)}"
        )

    kwargs: dict[str, Any] = {
        "timeout": httpx.Timeout(timeout, connect=5.0),
        "headers": {"User-Agent": "LocalNewsAI/1.0 (+http://localhost)"},
        "follow_redirects": True,
        "trust_env": False,
    }
    if transport is not None:
        kwargs["transport"] = transport

    try:
        async with httpx.AsyncClient(**kwargs) as client:
            resp = await client.get(rss_url)
            resp.raise_for_status()
        root = ET.fromstring(resp.text)
    except Exception as exc:
        logger.warning("Google News RSS error (%s)", type(exc).__name__)
        return []

    items: list[dict[str, Any]] = []
    for item in root.findall(".//item")[: max(1, count)]:
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip() or None
        source_el = item.find("source")
        publisher = (
            source_el.text.strip()
            if source_el is not None and source_el.text
            else _extract_domain(link)
        )
        if not title or not link:
            continue
        iso_pub = pub_date
        if pub_date:
            try:
                dt = datetime.strptime(pub_date, "%a, %d %b %Y %H:%M:%S %Z").replace(tzinfo=timezone.utc)
                iso_pub = dt.isoformat()
            except ValueError:
                pass
        items.append(
            {
                "title": title,
                "url": link,
                "publisher": publisher,
                "description": _strip_html(item.findtext("description"))[:500] or None,
                "published_at": iso_pub,
                "age": None,
                "is_breaking": None,
                "source_type": "news",
            }
        )
    return items
