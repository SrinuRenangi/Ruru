"""Non-destructive, reversible memory cleanup for Part 03 extraction hygiene."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.core.identity import ASSISTANT_SELF_NAMES
from app.db.backup import create_verified_sqlite_backup
from app.db.database import DatabaseManager
from app.db.models import (
    MessageORM,
    PersonalKnowledgeORM,
    ProfileEvidenceORM,
    ProfileObservationORM,
    ProfileVersionORM,
    UserProfileORM,
    utc_now,
)
from app.personalization.pattern_extractor import is_pure_question_without_self_disclosure
from app.personalization.schemas import (
    EXPLICIT_TRUSTED_SOURCES,
    CleanupActionDetail,
    CleanupReportResponse,
)

SEEDED_COGNITIVE_SLUGS: frozenset[str] = frozenset(
    {
        "why_first_reasoning",
        "practical_orientation",
        "structure_first_learning",
        "simplicity_preference",
        "evidence_and_verification_preference",
        "context_continuity_preference",
        "constructive_challenge_preference",
        "precision_and_consistency_preference",
    }
)

_CONTAMINATED_ASSISTANT_KNOWLEDGE_KEYS: frozenset[str] = frozenset(
    {
        "finance_sector_volatility",
        "finance_market_trends",
        "india_trending_news",
        "financial_scams",
        "beauty_standards_variability",
    }
)

_CONTAMINATED_OBS_TEXT_RE = re.compile(
    r"\b(identifies as (?:local news ai|ruru|meridian)|"
    r"personal cognitive digital twin)\b",
    re.IGNORECASE,
)

_BARE_OR_FRAGILE_OBS_SLUGS: frozenset[str] = frozenset(
    {"decision_bias", "cognitive_bias"}
)


class NonDestructiveCleanupService:
    """Archives contaminated rows and flags uncertain provenance without deleting data."""

    def __init__(self, db: DatabaseManager, db_file_path: Path | None = None) -> None:
        self.db = db
        self.db_file_path = db_file_path

    async def run_cleanup(
        self,
        *,
        create_backup: bool = True,
        backup_label: str = "part03_cleanup",
    ) -> CleanupReportResponse:
        """Archive contaminated observations/knowledge and flag uncertain items idempotently."""
        backup_path_str: str | None = None
        if create_backup and self.db_file_path is not None and self.db_file_path.exists():
            report = create_verified_sqlite_backup(self.db_file_path, label=backup_label)
            backup_path_str = str(report.backup_path)

        details: list[CleanupActionDetail] = []
        archived_obs = 0
        flagged_obs = 0
        archived_know = 0
        flagged_know = 0
        preserved_user_facts: list[str] = []
        profile_version: int | None = None

        async with self.db.session() as session:
            profile = await session.get(UserProfileORM, 1)
            now = utc_now()

            # 1. Inspect existing observations non-destructively
            obs_rows = (
                await session.execute(
                    select(ProfileObservationORM).options(
                        selectinload(ProfileObservationORM.evidence_items)
                    )
                )
            ).scalars().all()

            for obs in obs_rows:
                if obs.status in ("archived", "rejected"):
                    continue

                obs_blob = f"{obs.slug} {obs.label} {obs.description}"
                ev_blob = " ".join(e.excerpt for e in (obs.evidence_items or []))

                # Never touch baseline seeded cognitive hypotheses
                if obs.slug in SEEDED_COGNITIVE_SLUGS:
                    continue

                # Case A: Assistant self-identity contamination ("Identifies as Local News AI")
                if obs.slug == "identity" or _CONTAMINATED_OBS_TEXT_RE.search(obs_blob) or _CONTAMINATED_OBS_TEXT_RE.search(ev_blob):
                    prev = obs.status
                    reason = "Archived assistant self-identification contamination (Part 03 hygiene)."
                    obs.previous_status = prev
                    obs.status = "archived"
                    obs.review_reason = reason
                    obs.updated_at = now
                    archived_obs += 1
                    details.append(
                        CleanupActionDetail(
                            record_type="observation",
                            record_id=obs.id,
                            slug_or_key=obs.slug,
                            previous_status=prev,
                            new_status="archived",
                            reason=reason,
                        )
                    )
                    continue

                # Case B: Bare category slugs or single hypothetical dilemma flagged as bias
                if obs.slug in _BARE_OR_FRAGILE_OBS_SLUGS and obs.status != "user_confirmed":
                    if obs.status != "needs_review":
                        prev = obs.status
                        reason = (
                            "Flagged for review: bare category slug or single-turn hypothetical dilemma."
                        )
                        obs.previous_status = prev
                        obs.status = "needs_review"
                        obs.review_reason = reason
                        obs.updated_at = now
                        flagged_obs += 1
                        details.append(
                            CleanupActionDetail(
                                record_type="observation",
                                record_id=obs.id,
                                slug_or_key=obs.slug,
                                previous_status=prev,
                                new_status="needs_review",
                                reason=reason,
                            )
                        )

            # 2. Inspect existing personal_knowledge non-destructively
            know_rows = (await session.execute(select(PersonalKnowledgeORM))).scalars().all()
            has_confirmed_user_name = any(
                k.key == "user.name" and k.status in ("active", "user_confirmed")
                for k in know_rows
            )

            # Map source message texts if available to check pure-question derivations
            msg_ids = [k.message_id for k in know_rows if k.message_id]
            msg_map: dict[str, MessageORM] = {}
            if msg_ids:
                msg_rows = (
                    await session.execute(select(MessageORM).where(MessageORM.id.in_(msg_ids)))
                ).scalars().all()
                msg_map = {m.id: m for m in msg_rows}

            for item in know_rows:
                # Explicitly confirmed user facts MUST ALWAYS be preserved
                if item.source_type in EXPLICIT_TRUSTED_SOURCES and item.key != "identity.name":
                    preserved_user_facts.append(f"{item.key}={item.value or item.content}")
                    continue

                if item.status in ("archived", "rejected"):
                    continue

                val_lower = f"{item.key} {item.value} {item.content}".lower()

                # Duplicate inferred identity.name alongside confirmed user.name
                if item.key == "identity.name" and has_confirmed_user_name and item.source_type == "inferred":
                    prev = item.status
                    reason = "Archived inferred duplicate 'identity.name'; canonical 'user.name' preserved."
                    item.previous_status = prev
                    item.status = "archived"
                    item.review_reason = reason
                    item.updated_at = now
                    archived_know += 1
                    details.append(
                        CleanupActionDetail(
                            record_type="personal_knowledge",
                            record_id=item.id,
                            slug_or_key=item.key,
                            previous_status=prev,
                            new_status="archived",
                            reason=reason,
                        )
                    )
                    continue

                # Assistant news/topic summaries or assistant self-name leaked as personal knowledge
                if (
                    item.key in _CONTAMINATED_ASSISTANT_KNOWLEDGE_KEYS
                    or (
                        item.category == "identity"
                        and any(name in val_lower for name in ASSISTANT_SELF_NAMES)
                    )
                ) and item.source_type == "inferred":
                    prev = item.status
                    reason = "Archived assistant-generated topic/news summary incorrectly stored as user knowledge."
                    item.previous_status = prev
                    item.status = "archived"
                    item.review_reason = reason
                    item.updated_at = now
                    archived_know += 1
                    details.append(
                        CleanupActionDetail(
                            record_type="personal_knowledge",
                            record_id=item.id,
                            slug_or_key=item.key,
                            previous_status=prev,
                            new_status="archived",
                            reason=reason,
                        )
                    )
                    continue

                # Flag inferred entries lacking provenance (null conversation/message) or derived from pure questions
                if item.source_type == "inferred" and item.status != "needs_review":
                    src_msg = msg_map.get(item.message_id) if item.message_id else None
                    lacks_provenance = item.conversation_id is None and item.message_id is None
                    legacy_bool_artifact = (item.value or "").strip().lower() in ("true", "false")
                    question_derived = (
                        src_msg is not None
                        and src_msg.role == "user"
                        and is_pure_question_without_self_disclosure(src_msg.content)
                    )
                    if lacks_provenance or legacy_bool_artifact or question_derived:
                        prev = item.status
                        if lacks_provenance:
                            reason = "Flagged for review: missing source message provenance."
                        elif legacy_bool_artifact:
                            reason = "Flagged for review: legacy inferred boolean placeholder without explicit confirmation."
                        else:
                            reason = "Flagged for review: inferred from a user question rather than explicit statement."
                        item.previous_status = prev
                        item.status = "needs_review"
                        item.review_reason = reason
                        item.updated_at = now
                        flagged_know += 1
                        details.append(
                            CleanupActionDetail(
                                record_type="personal_knowledge",
                                record_id=item.id,
                                slug_or_key=item.key,
                                previous_status=prev,
                                new_status="needs_review",
                                reason=reason,
                            )
                        )

            # 3. Record reversible audit version only when modifications actually occurred
            if profile is not None and details:
                profile.version += 1
                profile.updated_at = now
                profile_version = profile.version
                obs_counts = {}
                for obs in obs_rows:
                    obs_counts[obs.status] = obs_counts.get(obs.status, 0) + 1
                snapshot: dict[str, Any] = {
                    "version": profile.version,
                    "preferred_depth": profile.preferred_depth,
                    "technical_level": profile.technical_level,
                    "challenge_openness": profile.challenge_openness,
                    "observation_counts": obs_counts,
                    "cleanup_backup": backup_path_str,
                    "cleanup_actions": [d.model_dump() for d in details[:40]],
                }
                session.add(
                    ProfileVersionORM(
                        id=f"part03-cleanup-v{profile.version}-{int(now.timestamp())}",
                        version_number=profile.version,
                        change_summary=(
                            f"Part 03 non-destructive cleanup: archived {archived_obs} obs / "
                            f"{archived_know} knowledge; flagged {flagged_obs} obs / {flagged_know} knowledge."
                        ),
                        changed_by="part03_cleanup",
                        snapshot_json=json.dumps(snapshot),
                        created_at=now,
                    )
                )
            elif profile is not None:
                profile_version = profile.version

        return CleanupReportResponse(
            backup_path=backup_path_str,
            archived_observations=archived_obs,
            flagged_observations=flagged_obs,
            archived_knowledge=archived_know,
            flagged_knowledge=flagged_know,
            preserved_user_facts=preserved_user_facts,
            details=details,
            profile_version=profile_version,
        )
