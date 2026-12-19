"""Pydantic schemas for persistent non-secret application settings."""

from __future__ import annotations

import re
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator

ResearchMode = Literal["auto", "always_research", "local_only"]
NewsFreshnessPreference = Literal["auto", "24h", "7d", "30d"]

FRESHNESS_TO_BRAVE: dict[str, str | None] = {
    "auto": None,
    "24h": "pd",
    "7d": "pw",
    "30d": "pm",
}

COUNTRY_RE = re.compile(r"^[A-Za-z]{2}$")
LANG_RE = re.compile(r"^[a-zA-Z]{2,3}(-[a-zA-Z0-9]{2,8})?$")


def validate_country_code(value: str) -> str:
    cleaned = value.strip().upper()
    if cleaned == "ALL" or COUNTRY_RE.match(cleaned):
        return cleaned
    raise ValueError("Country must be a 2-letter ISO code (e.g. 'IN', 'US') or 'ALL'.")


def validate_language_code(value: str) -> str:
    cleaned = value.strip()
    if not LANG_RE.match(cleaned):
        raise ValueError("Invalid language code format.")
    parts = cleaned.split("-")
    if len(parts) == 2:
        return f"{parts[0].lower()}-{parts[1].upper()}"
    return parts[0].lower()


def validate_timezone_name(value: str) -> str:
    cleaned = value.strip()
    try:
        ZoneInfo(cleaned)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"Unknown IANA timezone '{value}'.") from exc
    return cleaned


class EffectiveResearchSettings(BaseModel):
    """Immutable snapshot of settings resolved at the start of an agent run."""

    research_mode: ResearchMode = "auto"
    default_country: str = "IN"
    search_language: str = "en"
    ui_language: str = "en-IN"
    timezone: str = "Asia/Kolkata"
    default_news_freshness: NewsFreshnessPreference = "auto"
    default_search_results: int = Field(default=5, ge=1, le=20)
    enable_browser_fallback: bool = True

    @property
    def brave_freshness(self) -> str | None:
        """Map UI freshness preference to Brave Search API freshness parameter."""
        return FRESHNESS_TO_BRAVE.get(self.default_news_freshness)


class AppSettingsResponse(EffectiveResearchSettings):
    """Non-secret application settings returned by GET/PATCH/POST settings APIs."""

    updated_at: str


class AppSettingsUpdateRequest(BaseModel):
    """Validated partial update payload for PATCH /api/settings."""

    model_config = ConfigDict(extra="forbid")

    research_mode: ResearchMode | None = None
    default_country: str | None = None
    search_language: str | None = None
    ui_language: str | None = None
    timezone: str | None = None
    default_news_freshness: NewsFreshnessPreference | None = None
    default_search_results: int | None = Field(default=None, ge=1, le=20)
    enable_browser_fallback: bool | None = None

    @field_validator("default_country")
    @classmethod
    def check_country(cls, value: str | None) -> str | None:
        return validate_country_code(value) if value is not None else None

    @field_validator("search_language", "ui_language")
    @classmethod
    def check_language(cls, value: str | None) -> str | None:
        return validate_language_code(value) if value is not None else None

    @field_validator("timezone")
    @classmethod
    def check_timezone(cls, value: str | None) -> str | None:
        return validate_timezone_name(value) if value is not None else None
