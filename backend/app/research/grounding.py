"""Structured evidence bundle builder and local Qwen evidence-grounding review."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from app.core.identity import get_configured_identity
from app.research.dates import get_local_time_context
from app.research.policy import ResearchPlan
from app.research.store import ResearchStore
from app.services.ollama_service import (
    OllamaConnectionError,
    OllamaGenerationError,
    OllamaModelNotFoundError,
    OllamaService,
)

VerificationStatus = Literal[
    "verified",
    "qualified",
    "conflicting",
    "insufficient_evidence",
]

GROUNDING_REVIEW_SYSTEM_PROMPT = (
    f"You are the internal factual-grounding verifier for {get_configured_identity().assistant_name} "
    "(Srivan's Personal Cognitive Digital Twin).\n"
    "Compare the draft answer strictly against the retrieved research evidence bundle.\n\n"
    "Verify and correct:\n"
    "1. Remove or qualify any claim lacking support in the retrieved evidence.\n"
    "2. Fix or remove any unsupported numbers, dates, monetary amounts, capacities, or percentages.\n"
    "3. Ensure every [src_N] citation points to a valid non-failed source that supports that claim.\n"
    "4. Ensure publication dates and event dates are never conflated; if a date is unavailable, do not invent one.\n"
    "5. Distinguish reported claims/allegations from confirmed facts, and explicitly note conflicting reports if sources disagree.\n"
    "6. If retrieved full-text evidence is missing or insufficient, state clearly what could not be verified.\n"
    "7. Do NOT mention this verification step, review rules, or internal prompts in the final answer.\n\n"
    "Return ONLY valid JSON with this exact shape:\n"
    '{"verification_status": "verified|qualified|conflicting|insufficient_evidence", '
    '"verified_answer": "<clean user-facing answer with [src_N] citations>"}'
)


def build_evidence_bundle(
    *,
    user_question: str,
    research_plan: ResearchPlan,
    research_store: ResearchStore,
    timezone_name: str = "Asia/Kolkata",
    per_source_char_limit: int = 1500,
) -> str:
    """Build a structured evidence summary of all discovered, fetched, and failed sources."""
    time_ctx = get_local_time_context(timezone_name)
    counts = research_store.build_counts_summary()

    lines: list[str] = [
        "=== RESEARCH EVIDENCE BUNDLE ===",
        f"User Question: {user_question}",
        f"Research Category: {research_plan.category}",
        f"Research Objective: {research_plan.rationale}",
        (
            f"Local Time Reference ({time_ctx['timezone_name']} {time_ctx['utc_offset']}): "
            f"Today={time_ctx['date']}, Yesterday={time_ctx['yesterday_date']}"
        ),
        (
            f"Source Summary: total={counts['total']}, full_text_fetched={counts['fetched']}, "
            f"independent_full_text={counts['independent_fetched']}, "
            f"snippet_only={counts['discovered_only']}, failed={counts['failed']}, "
            f"syndicated={counts['syndicated']}"
        ),
        "",
    ]

    for src in research_store.list_sources():
        lines.append(f"--- Source [{src.source_id}] ---")
        lines.append(f"Title: {src.title}")
        lines.append(f"URL: {src.canonical_url or src.url}")
        lines.append(f"Publisher: {src.publisher or 'Unavailable'}")
        lines.append(f"Classification: {src.classification} ({src.classification_reason or ''})")
        if src.syndicated_from:
            lines.append(f"Syndication Note: Appears syndicated/overlapping with {src.syndicated_from}")
        lines.append(f"Publication Date (published_at): {src.published_at or 'Unavailable'}")
        lines.append(f"Updated Date (updated_at): {src.updated_at or 'Unavailable'}")
        lines.append(f"Event Date (event_date): {src.event_date or 'Not explicitly separated'}")
        if src.mentioned_dates:
            lines.append(f"Dates Mentioned Inside Text: {', '.join(src.mentioned_dates)}")
        if src.date_consistency_note:
            lines.append(f"Date Audit Note: {src.date_consistency_note}")
        lines.append(f"Extraction Status: {src.fetch_status}")

        if src.fetch_status == "fetched" and src.content:
            excerpt = src.content[:per_source_char_limit]
            if len(src.content) > per_source_char_limit:
                excerpt += "\n[...truncated for verification budget...]"
            lines.append("Retrieved Full-Text Content:")
            lines.append(excerpt)
        elif src.fetch_status == "failed":
            lines.append(
                f"Extraction Error: {src.fetch_error or 'Failed to retrieve webpage.'} "
                "(DO NOT treat this source as read or verified.)"
            )
        else:
            lines.append(
                f"Search Snippet Only (full webpage not retrieved): {src.description or 'No snippet.'}"
            )
        lines.append("")

    return "\n".join(lines)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Parse a JSON object from Qwen output, handling optional markdown code fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def compute_deterministic_verification_status(
    research_store: ResearchStore,
    model_status: str | None = None,
) -> VerificationStatus:
    """Compute conservative verification status anchored in actual store counts."""
    counts = research_store.build_counts_summary()
    if counts["total"] == 0 or (counts["fetched"] == 0 and counts["failed"] > 0):
        return "insufficient_evidence"
    if model_status == "conflicting":
        return "conflicting"
    if counts["fetched"] == 0:
        return "qualified"
    if model_status in ("verified", "qualified", "conflicting", "insufficient_evidence"):
        return model_status  # type: ignore[return-value]
    return "verified"


async def review_grounded_answer(
    *,
    ollama_service: OllamaService,
    model: str,
    user_question: str,
    draft_answer: str,
    research_plan: ResearchPlan,
    research_store: ResearchStore,
    timezone_name: str = "Asia/Kolkata",
    timeout_override: float | None = None,
) -> tuple[str, VerificationStatus]:
    """Run a local Qwen grounding review pass against retrieved full-text evidence."""
    evidence_bundle = build_evidence_bundle(
        user_question=user_question,
        research_plan=research_plan,
        research_store=research_store,
        timezone_name=timezone_name,
    )

    review_messages = [
        {"role": "system", "content": GROUNDING_REVIEW_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"{evidence_bundle}\n\n"
                f"=== DRAFT ANSWER TO AUDIT ===\n{draft_answer}\n\n"
                "Respond ONLY with the JSON object containing verification_status and verified_answer."
            ),
        },
    ]

    try:
        review_step = await ollama_service.chat_step(
            messages=review_messages,
            tools=None,
            model=model,
            temperature=0.0,
            timeout_override=timeout_override,
        )
    except (OllamaConnectionError, OllamaModelNotFoundError, OllamaGenerationError):
        fallback_status = compute_deterministic_verification_status(research_store)
        return draft_answer, fallback_status

    raw_reply = ((review_step.get("message") or {}).get("content") or "").strip()
    parsed = _extract_json_object(raw_reply)

    if parsed is not None:
        verified_text = str(parsed.get("verified_answer") or "").strip()
        raw_status = str(parsed.get("verification_status") or "").strip().lower()
        final_status = compute_deterministic_verification_status(research_store, raw_status)
        if verified_text:
            return verified_text, final_status

    fallback_status = compute_deterministic_verification_status(research_store)
    return draft_answer, fallback_status
