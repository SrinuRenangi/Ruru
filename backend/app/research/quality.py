"""Transparent source quality, primary-source classification, and syndication detection."""

from __future__ import annotations

import re
from typing import Literal
from urllib.parse import urlparse

SourceClassification = Literal[
    "primary_source",
    "independent_reporting",
    "secondary_reporting",
    "unverified",
]

PRIMARY_DOMAIN_SUFFIXES = (
    ".gov.in",
    ".nic.in",
    ".gov",
    ".mil",
    ".edu",
    ".ac.in",
    ".int",
)

PRIMARY_EXACT_DOMAINS = {
    "rbi.org.in",
    "sebi.gov.in",
    "pib.gov.in",
    "sansad.in",
    "loksabha.nic.in",
    "rajyasabha.nic.in",
    "sci.gov.in",
    "eci.gov.in",
    "isro.gov.in",
    "who.int",
    "un.org",
    "imf.org",
    "worldbank.org",
    "europa.eu",
}

WIRE_AGENCY_PREFIXES = ("pti", "ani", "reuters", "ap ", "afp", "ians", "bloomberg")
STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "in",
    "on",
    "of",
    "to",
    "for",
    "with",
    "at",
    "by",
    "from",
    "is",
    "are",
    "was",
    "were",
    "as",
    "that",
    "this",
}


def normalize_publisher_key(publisher: str | None, url: str) -> str:
    """Return a canonical publisher identifier for independence and duplicate checks."""
    hostname = (urlparse(url).hostname or "").strip().lower()
    for prefix in ("www.", "m.", "amp.", "news."):
        if hostname.startswith(prefix) and len(hostname) > len(prefix) + 3:
            hostname = hostname[len(prefix) :]
    if hostname:
        return hostname
    if publisher:
        return re.sub(r"[^a-z0-9]+", "", publisher.lower())
    return "unknown"


def is_primary_domain(url: str) -> bool:
    """Return True when a URL belongs to an official government or institutional domain."""
    hostname = (urlparse(url).hostname or "").strip().lower().removeprefix("www.")
    if not hostname:
        return False
    if hostname in PRIMARY_EXACT_DOMAINS:
        return True
    return any(hostname.endswith(suffix) for suffix in PRIMARY_DOMAIN_SUFFIXES)


def _headline_tokens(title: str) -> set[str]:
    """Extract normalized headline tokens excluding trailing publisher suffixes and stopwords."""
    cleaned = re.split(r"\s+[|\-–—]\s+", title.strip())[0]
    words = re.findall(r"[a-z0-9]{2,}", cleaned.lower())
    return {w for w in words if w not in STOPWORDS}


def _text_shingles(text: str) -> set[str]:
    """Return normalized word-trigram shingles for syndication/reprint comparison."""
    words = re.findall(r"[a-z0-9]+", text[:1600].lower())
    if len(words) < 6:
        return set(words)
    return {" ".join(words[i : i + 4]) for i in range(len(words) - 3)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def detect_syndication(
    candidate_title: str,
    candidate_text: str | None,
    candidate_publisher_key: str,
    existing_sources: list[dict[str, object]],
) -> str | None:
    """Return the source_id of an earlier report if candidate appears syndicated or reprinted."""
    cand_title_tokens = _headline_tokens(candidate_title)
    cand_body = (candidate_text or "").strip()
    cand_shingles = _text_shingles(cand_body) if cand_body else set()
    cand_lower = cand_body[:160].lower()
    has_wire_marker = any(
        re.search(rf"\b{re.escape(wire.strip())}\b", cand_lower)
        for wire in WIRE_AGENCY_PREFIXES
    )

    for prev in existing_sources:
        prev_id = str(prev.get("source_id") or "")
        prev_pub = str(prev.get("publisher_key") or "")
        prev_title = str(prev.get("title") or "")
        prev_body = str(prev.get("body") or "")

        if prev_pub == candidate_publisher_key:
            # Same publisher reporting multiple links in one run is not independent confirmation
            if _jaccard(cand_title_tokens, _headline_tokens(prev_title)) >= 0.45:
                return prev_id

        title_sim = _jaccard(cand_title_tokens, _headline_tokens(prev_title))
        if title_sim >= 0.78:
            return prev_id

        if cand_shingles and prev_body:
            body_sim = _jaccard(cand_shingles, _text_shingles(prev_body))
            if body_sim >= 0.55 or (has_wire_marker and body_sim >= 0.35):
                return prev_id

    return None


def classify_source(
    *,
    url: str,
    fetch_status: str,
    content: str | None,
    syndicated_from: str | None,
) -> tuple[SourceClassification, str]:
    """Classify a research source transparently based on provenance, extraction, and independence."""
    if fetch_status == "failed":
        return (
            "unverified",
            "Webpage extraction failed; cannot be treated as verified full-text evidence.",
        )

    if fetch_status == "fetched":
        body_len = len((content or "").strip())
        if body_len < 100:
            return (
                "unverified",
                "Extracted webpage text is too short to substantiate detailed claims.",
            )
        if is_primary_domain(url):
            return (
                "primary_source",
                "Official government or institutional primary source with full article text retrieved.",
            )
        if syndicated_from is not None:
            return (
                "secondary_reporting",
                f"Syndicated or duplicate reporting overlapping with {syndicated_from}.",
            )
        return (
            "independent_reporting",
            "Independent publisher with full article text retrieved.",
        )

    # Search-snippet-only (fetch_status == "discovered")
    if is_primary_domain(url):
        return (
            "primary_source",
            "Official/institutional search result (full webpage not yet retrieved).",
        )
    return (
        "secondary_reporting",
        "Search result snippet only; full article content not yet verified.",
    )
