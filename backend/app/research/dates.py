"""Timezone-aware date context and explicit date extraction helpers."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
MONTH_DAY_YEAR_RE = re.compile(
    r"\b("
    r"January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
    r")\.?\s+(\d{1,2}),?\s+(20\d{2})\b",
    re.IGNORECASE,
)
DAY_MONTH_YEAR_RE = re.compile(
    r"\b(\d{1,2})\s+("
    r"January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
    r")\.?,?\s+(20\d{2})\b",
    re.IGNORECASE,
)

MONTH_MAP = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}


def resolve_timezone(tz_name: str = "Asia/Kolkata") -> ZoneInfo | None:
    """Resolve an IANA timezone name, returning None only if invalid."""
    try:
        return ZoneInfo(tz_name.strip())
    except (ZoneInfoNotFoundError, ValueError):
        try:
            return ZoneInfo("Asia/Kolkata")
        except ZoneInfoNotFoundError:
            return None


def get_local_time_context(tz_name: str = "Asia/Kolkata") -> dict[str, Any]:
    """Compute current, yesterday, and last-week calendar bounds in configured timezone."""
    tz = resolve_timezone(tz_name)
    now = datetime.now(tz) if tz is not None else datetime.now().astimezone()
    offset = now.utcoffset()
    if offset is not None:
        total_seconds = int(offset.total_seconds())
        sign = "+" if total_seconds >= 0 else "-"
        hours, rem = divmod(abs(total_seconds), 3600)
        minutes = rem // 60
        utc_offset = f"{sign}{hours:02d}:{minutes:02d}"
    else:
        utc_offset = "+00:00"

    yesterday = now - timedelta(days=1)
    last_week_start = now - timedelta(days=7)

    return {
        "iso_datetime": now.isoformat(),
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "weekday": now.strftime("%A"),
        "yesterday_date": yesterday.strftime("%Y-%m-%d"),
        "last_week_range": f"{last_week_start.strftime('%Y-%m-%d')}to{now.strftime('%Y-%m-%d')}",
        "timezone_name": str(tz) if tz is not None else (now.tzname() or "Local"),
        "utc_offset": utc_offset,
    }


def extract_mentioned_dates(text: str, limit: int = 8) -> list[str]:
    """Extract unique normalized YYYY-MM-DD dates explicitly written in article text."""
    if not text:
        return []

    found: list[str] = []
    seen: set[str] = set()

    def add_date(year: int, month: int, day: int) -> None:
        try:
            iso = datetime(year, month, day).strftime("%Y-%m-%d")
        except ValueError:
            return
        if iso not in seen:
            seen.add(iso)
            found.append(iso)

    for match in ISO_DATE_RE.finditer(text):
        parts = match.group(1).split("-")
        add_date(int(parts[0]), int(parts[1]), int(parts[2]))

    for match in MONTH_DAY_YEAR_RE.finditer(text):
        month = MONTH_MAP.get(match.group(1).lower())
        if month:
            add_date(int(match.group(3)), month, int(match.group(2)))

    for match in DAY_MONTH_YEAR_RE.finditer(text):
        month = MONTH_MAP.get(match.group(2).lower())
        if month:
            add_date(int(match.group(3)), month, int(match.group(1)))

    return found[:limit]


def normalize_iso_date_prefix(raw_date: str | None) -> str | None:
    """Extract YYYY-MM-DD prefix from an ISO or human date string if unambiguous."""
    if not raw_date:
        return None
    m = ISO_DATE_RE.search(raw_date)
    if m:
        return m.group(1)
    extracted = extract_mentioned_dates(raw_date, limit=1)
    return extracted[0] if extracted else None


def build_date_consistency_note(
    published_at: str | None,
    mentioned_dates: list[str],
) -> str | None:
    """Return an explicit audit note when dates are missing or differ from publication date."""
    pub_day = normalize_iso_date_prefix(published_at)
    if not pub_day and not mentioned_dates:
        return "Publication date and event date metadata unavailable."
    if not pub_day and mentioned_dates:
        return (
            f"Publication date unavailable; article mentions dates {mentioned_dates} "
            "(verify event timing carefully)."
        )
    if pub_day and mentioned_dates:
        other_days = [d for d in mentioned_dates if d != pub_day]
        if other_days:
            return (
                f"Article published {pub_day}, also mentions {other_days}; "
                "do not assume event date equals publication date unless stated."
            )
    return None
