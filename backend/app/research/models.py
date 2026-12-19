"""Structured research source and provider status models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.research.quality import SourceClassification


class ResearchSource(BaseModel):
    """Normalized source record tracked during a single agent execution."""

    source_id: str
    title: str
    url: str
    canonical_url: str | None = None
    publisher: str | None = None
    publisher_key: str | None = None
    description: str | None = None
    published_at: str | None = None
    updated_at: str | None = None
    event_date: str | None = None
    mentioned_dates: list[str] = Field(default_factory=list)
    date_consistency_note: str | None = None
    age: str | None = None
    is_breaking: bool | None = None
    source_type: Literal["news", "web", "wikipedia", "research", "video", "social"] = "web"
    classification: SourceClassification = "secondary_reporting"
    classification_reason: str | None = None
    syndicated_from: str | None = None
    retrieved_at: str
    content: str | None = None
    fetch_status: Literal["discovered", "fetched", "failed"] = "discovered"
    fetch_method: Literal["http", "playwright"] | None = None
    browser_rendered: bool = False
    extracted_characters: int = 0
    fetch_error: str | None = None

    def to_search_summary(self) -> dict[str, object]:
        """Return compact search metadata for Qwen without full article body."""
        return {
            "source_id": self.source_id,
            "title": self.title,
            "url": self.url,
            "publisher": self.publisher,
            "description": self.description,
            "published_at": self.published_at,
            "age": self.age,
            "is_breaking": self.is_breaking,
            "source_type": self.source_type,
            "classification": self.classification,
            "syndicated_from": self.syndicated_from,
        }

    def to_citation_payload(self) -> dict[str, object]:
        """Return safe citation metadata for SSE events and frontend source cards."""
        return {
            "source_id": self.source_id,
            "title": self.title,
            "url": self.canonical_url or self.url,
            "original_url": self.url,
            "publisher": self.publisher,
            "description": self.description,
            "published_at": self.published_at,
            "updated_at": self.updated_at,
            "event_date": self.event_date,
            "mentioned_dates": self.mentioned_dates,
            "date_consistency_note": self.date_consistency_note,
            "age": self.age,
            "is_breaking": self.is_breaking,
            "source_type": self.source_type,
            "classification": self.classification,
            "classification_reason": self.classification_reason,
            "syndicated_from": self.syndicated_from,
            "retrieved_at": self.retrieved_at,
            "fetch_status": self.fetch_status,
            "fetch_method": self.fetch_method,
            "browser_rendered": self.browser_rendered,
            "extracted_characters": self.extracted_characters,
            "fetch_error": self.fetch_error,
        }


class SearchProviderStatus(BaseModel):
    """Status report for the configured search provider (never includes secrets)."""

    provider: str
    api_key_configured: bool
    available: bool
    status: Literal[
        "available",
        "missing_configuration",
        "authentication_failed",
        "insufficient_plan",
        "rate_limited",
        "provider_outage",
        "unknown_error",
    ]
    capabilities: list[str] = Field(default_factory=list)
    message: str
