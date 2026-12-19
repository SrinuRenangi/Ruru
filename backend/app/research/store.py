"""Per-agent-execution isolated research source store with deduplication and quality metadata."""

from __future__ import annotations

from datetime import datetime, timezone
from urllib.parse import urlparse, urlunparse

from app.research.dates import (
    build_date_consistency_note,
    extract_mentioned_dates,
)
from app.research.models import ResearchSource
from app.research.quality import (
    classify_source,
    detect_syndication,
    is_primary_domain,
    normalize_publisher_key,
)


def normalize_url_key(raw_url: str) -> str:
    """Normalize a URL for deduplication while preserving query parameters."""
    parsed = urlparse(raw_url.strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((scheme, netloc, path, parsed.params, parsed.query, ""))


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class ResearchStore:
    """Isolated source store scoped strictly to a single agent execution."""

    def __init__(
        self,
        max_search_calls: int = 4,
        max_webpage_reads: int = 4,
        max_browser_pages: int = 2,
    ) -> None:
        self._sources_by_id: dict[str, ResearchSource] = {}
        self._id_by_url_key: dict[str, str] = {}
        self._counter = 0
        self.max_search_calls = max_search_calls
        self.max_webpage_reads = max_webpage_reads
        self.max_browser_pages = max_browser_pages
        self.search_calls_used = 0
        self.webpage_reads_used = 0
        self.browser_pages_used = 0
        self.used_news_search = False
        self.used_web_search = False

    def check_and_increment_search(self, source_type: str = "web") -> None:
        """Enforce per-execution search limit before calling the search provider."""
        if self.search_calls_used >= self.max_search_calls:
            raise ValueError(
                f"Maximum search calls per execution ({self.max_search_calls}) reached."
            )
        self.search_calls_used += 1
        if source_type == "news":
            self.used_news_search = True
        else:
            self.used_web_search = True

    def check_and_increment_webpage_read(self) -> None:
        """Enforce per-execution webpage read limit before fetching external pages."""
        if self.webpage_reads_used >= self.max_webpage_reads:
            raise ValueError(
                f"Maximum webpage reads per execution ({self.max_webpage_reads}) reached."
            )
        self.webpage_reads_used += 1

    def remaining_browser_pages(self) -> int:
        """Return remaining browser-rendered page budget for this execution."""
        return max(0, self.max_browser_pages - self.browser_pages_used)

    def check_and_increment_browser_page(self) -> None:
        """Enforce per-execution browser rendering limit."""
        if self.browser_pages_used >= self.max_browser_pages:
            raise ValueError(
                f"Maximum browser-rendered pages per execution ({self.max_browser_pages}) reached."
            )
        self.browser_pages_used += 1

    def _existing_comparison_records(self, before_id: str | None = None) -> list[dict[str, object]]:
        """Return earlier non-syndicated sources to avoid circular syndication flags."""
        records: list[dict[str, object]] = []
        for src in self._sources_by_id.values():
            if before_id and src.source_id == before_id:
                break
            if src.syndicated_from is not None:
                continue
            records.append(
                {
                    "source_id": src.source_id,
                    "publisher_key": src.publisher_key or "",
                    "title": src.title,
                    "body": src.content or src.description or "",
                }
            )
        return records

    def register_search_results(
        self,
        candidates: list[dict[str, object]],
    ) -> list[ResearchSource]:
        """Deduplicate URLs, classify provenance/syndication, and store normalized records."""
        stored: list[ResearchSource] = []
        now_iso = utc_now_iso()

        for item in candidates:
            raw_url = str(item.get("url") or "").strip()
            parsed = urlparse(raw_url)
            if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
                continue

            url_key = normalize_url_key(raw_url)
            existing_id = self._id_by_url_key.get(url_key)

            if existing_id is not None:
                existing = self._sources_by_id[existing_id]
                updated = existing.model_copy(
                    update={
                        "title": existing.title or str(item.get("title") or raw_url),
                        "publisher": existing.publisher or item.get("publisher"),  # type: ignore[arg-type]
                        "description": existing.description or item.get("description"),  # type: ignore[arg-type]
                        "published_at": existing.published_at or item.get("published_at"),  # type: ignore[arg-type]
                        "age": existing.age or item.get("age"),  # type: ignore[arg-type]
                        "is_breaking": (
                            existing.is_breaking
                            if existing.is_breaking is not None
                            else item.get("is_breaking")  # type: ignore[arg-type]
                        ),
                    }
                )
                self._sources_by_id[existing_id] = updated
                stored.append(updated)
                continue

            self._counter += 1
            source_id = f"src_{self._counter}"
            title = str(item.get("title") or raw_url)
            publisher = item.get("publisher") if isinstance(item.get("publisher"), str) else None
            description = (
                item.get("description") if isinstance(item.get("description"), str) else None
            )
            published_at = (
                item.get("published_at") if isinstance(item.get("published_at"), str) else None
            )
            pub_key = normalize_publisher_key(publisher, raw_url)
            syndicated_from = detect_syndication(
                candidate_title=title,
                candidate_text=description,
                candidate_publisher_key=pub_key,
                existing_sources=self._existing_comparison_records(),
            )
            classification, class_reason = classify_source(
                url=raw_url,
                fetch_status="discovered",
                content=None,
                syndicated_from=syndicated_from,
            )
            mentioned = extract_mentioned_dates(f"{title} {description or ''}")
            date_note = build_date_consistency_note(published_at, mentioned)

            source = ResearchSource(
                source_id=source_id,
                title=title,
                url=raw_url,
                publisher=publisher,
                publisher_key=pub_key,
                description=description,
                published_at=published_at,
                updated_at=(
                    item.get("updated_at") if isinstance(item.get("updated_at"), str) else None
                ),
                event_date=(
                    item.get("event_date") if isinstance(item.get("event_date"), str) else None
                ),
                mentioned_dates=mentioned,
                date_consistency_note=date_note,
                age=item.get("age") if isinstance(item.get("age"), str) else None,
                is_breaking=(
                    item.get("is_breaking") if isinstance(item.get("is_breaking"), bool) else None
                ),
                source_type=(
                    item.get("source_type")
                    if item.get("source_type") in ("news", "web", "wikipedia", "research", "video", "social")
                    else "web"
                ),
                classification=classification,
                classification_reason=class_reason,
                syndicated_from=syndicated_from,
                retrieved_at=now_iso,
                fetch_status="discovered",
            )
            self._sources_by_id[source_id] = source
            self._id_by_url_key[url_key] = source_id
            stored.append(source)

        return stored

    def get_source(self, source_id: str) -> ResearchSource | None:
        """Resolve a source ID belonging strictly to this execution."""
        return self._sources_by_id.get(source_id.strip())

    def mark_fetched(
        self,
        source_id: str,
        *,
        content: str,
        title: str | None = None,
        publisher: str | None = None,
        canonical_url: str | None = None,
        published_at: str | None = None,
        updated_at: str | None = None,
        mentioned_dates: list[str] | None = None,
        fetch_method: str = "http",
        browser_rendered: bool = False,
    ) -> ResearchSource:
        """Record successfully extracted webpage content, dates, and refreshed quality classification."""
        existing = self._sources_by_id[source_id]
        eff_title = title or existing.title
        eff_publisher = publisher or existing.publisher
        eff_url = canonical_url or existing.url
        eff_pub_key = existing.publisher_key or normalize_publisher_key(eff_publisher, eff_url)
        eff_published = existing.published_at or published_at
        eff_updated = updated_at or existing.updated_at

        syndicated_from = existing.syndicated_from or detect_syndication(
            candidate_title=eff_title,
            candidate_text=content,
            candidate_publisher_key=eff_pub_key,
            existing_sources=self._existing_comparison_records(before_id=source_id),
        )
        classification, class_reason = classify_source(
            url=eff_url,
            fetch_status="fetched",
            content=content,
            syndicated_from=syndicated_from,
        )
        merged_dates = mentioned_dates if mentioned_dates is not None else extract_mentioned_dates(content)
        date_note = build_date_consistency_note(eff_published, merged_dates)

        updated = existing.model_copy(
            update={
                "title": eff_title,
                "publisher": eff_publisher,
                "publisher_key": eff_pub_key,
                "canonical_url": canonical_url or existing.canonical_url,
                "published_at": eff_published,
                "updated_at": eff_updated,
                "mentioned_dates": merged_dates,
                "date_consistency_note": date_note,
                "classification": classification,
                "classification_reason": class_reason,
                "syndicated_from": syndicated_from,
                "retrieved_at": utc_now_iso(),
                "content": content,
                "fetch_status": "fetched",
                "fetch_method": "playwright" if fetch_method == "playwright" else "http",
                "browser_rendered": browser_rendered,
                "extracted_characters": len(content),
                "fetch_error": None,
            }
        )
        self._sources_by_id[source_id] = updated
        return updated

    def mark_failed(
        self,
        source_id: str,
        error: str,
        *,
        fetch_method: str | None = None,
        browser_rendered: bool = False,
    ) -> ResearchSource:
        """Record a failed webpage retrieval without fabricating content."""
        existing = self._sources_by_id[source_id]
        classification, class_reason = classify_source(
            url=existing.url,
            fetch_status="failed",
            content=None,
            syndicated_from=existing.syndicated_from,
        )
        updated = existing.model_copy(
            update={
                "retrieved_at": utc_now_iso(),
                "content": None,
                "fetch_status": "failed",
                "fetch_method": fetch_method,  # type: ignore[arg-type]
                "browser_rendered": browser_rendered,
                "extracted_characters": 0,
                "fetch_error": error,
                "classification": classification,
                "classification_reason": class_reason,
            }
        )
        self._sources_by_id[source_id] = updated
        return updated

    def list_sources(self) -> list[ResearchSource]:
        """Return all sources registered in this execution in discovery order."""
        return list(self._sources_by_id.values())

    def independent_fetched_count(self) -> int:
        """Count distinct, non-syndicated publishers whose full article text was fetched."""
        independent_publishers: set[str] = set()
        for src in self._sources_by_id.values():
            if src.fetch_status != "fetched":
                continue
            if src.classification not in ("primary_source", "independent_reporting"):
                continue
            pub = src.publisher_key or src.source_id
            independent_publishers.add(pub)
        return len(independent_publishers)

    def remaining_webpage_reads(self) -> int:
        """Return how many webpage reads remain under this execution's limit."""
        return max(0, self.max_webpage_reads - self.webpage_reads_used)

    def select_candidates_for_reading(
        self,
        limit: int,
        prefer_official: bool = False,
    ) -> list[ResearchSource]:
        """Select unread discovered sources prioritizing independent publishers and provenance."""
        if limit <= 0:
            return []

        already_fetched_pubs = {
            src.publisher_key
            for src in self._sources_by_id.values()
            if src.fetch_status == "fetched" and src.publisher_key
        }

        unread = [
            src
            for src in self._sources_by_id.values()
            if src.fetch_status == "discovered"
        ]

        def priority_key(src: ResearchSource) -> tuple[int, int, int, int]:
            is_syndicated = 1 if src.syndicated_from is not None else 0
            dup_pub = 1 if (src.publisher_key in already_fetched_pubs) else 0
            primary_rank = 0 if (prefer_official and is_primary_domain(src.url)) else 1
            news_rank = 0 if src.source_type == "news" else 1
            return (is_syndicated, dup_pub, primary_rank, news_rank)

        ordered = sorted(unread, key=priority_key)
        selected: list[ResearchSource] = []
        selected_pubs = set(already_fetched_pubs)

        # Pass 1: prefer distinct publishers first
        for src in ordered:
            if len(selected) >= limit:
                break
            if src.syndicated_from is not None:
                continue
            if src.publisher_key and src.publisher_key in selected_pubs:
                continue
            selected.append(src)
            if src.publisher_key:
                selected_pubs.add(src.publisher_key)

        # Pass 2: if still under limit, allow remaining unread non-failed sources
        if len(selected) < limit:
            selected_ids = {s.source_id for s in selected}
            for src in ordered:
                if len(selected) >= limit:
                    break
                if src.source_id not in selected_ids:
                    selected.append(src)
                    selected_ids.add(src.source_id)

        return selected

    def build_counts_summary(self) -> dict[str, int]:
        """Return counts of discovered, fetched, failed, and independent sources."""
        sources = self.list_sources()
        return {
            "total": len(sources),
            "fetched": sum(1 for s in sources if s.fetch_status == "fetched"),
            "discovered_only": sum(1 for s in sources if s.fetch_status == "discovered"),
            "failed": sum(1 for s in sources if s.fetch_status == "failed"),
            "independent_fetched": self.independent_fetched_count(),
            "syndicated": sum(1 for s in sources if s.syndicated_from is not None),
        }
