"""Persistent Cognitive Profile Manager backed by SQLite."""

from __future__ import annotations

from datetime import timedelta
from difflib import SequenceMatcher
import hashlib
import json
import logging
import uuid
from pathlib import Path
from typing import Any, Literal

from sqlalchemy import func, select
from sqlalchemy.orm import selectinload

from app.core.identity import get_configured_identity
from app.db.database import DatabaseManager
from app.db.models import (
    PersonalKnowledgeORM,
    ProfileEvidenceORM,
    ProfileObservationORM,
    ProfileVersionORM,
    UserFeedbackORM,
    UserProfileORM,
    utc_now,
)
from app.personalization.bias_classifier import BiasClassificationEngine
from app.personalization.domain_consolidator import (
    DomainConsolidationEngine,
    detect_knowledge_contradiction,
)
from app.personalization.domain_taxonomy import classify_proficiency_tier
from app.personalization.schemas import (
    BIAS_CATEGORIES,
    EXPLICIT_TRUSTED_SOURCES,
    CandidateKnowledge,
    CandidateObservation,
    EvidenceRecordResponse,
    ManualKnowledgeCreateRequest,
    ManualKnowledgePatchRequest,
    ManualObservationCreateRequest,
    ObservationPatchRequest,
    ObservationResponse,
    PersonalKnowledgeResponse,
    ProfileFeedbackRequest,
    ProfileVersionResponse,
    RestoreRecordResponse,
    UserProfileResponse,
)
from app.personalization.validator import ProfileValidator

logger = logging.getLogger(__name__)

_DEFAULT_SEED_PATH = Path(__file__).with_name("initial_profile.json")


def _safe_json_loads(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback


def _evidence_orm_to_response(item: ProfileEvidenceORM) -> EvidenceRecordResponse:
    return EvidenceRecordResponse(
        id=item.id,
        observation_id=item.observation_id,
        conversation_id=item.conversation_id,
        message_id=item.message_id,
        evidence_type=item.evidence_type,  # type: ignore[arg-type]
        domain=item.domain,
        discovery_session_id=getattr(item, "discovery_session_id", None),
        source_role=getattr(item, "source_role", "user") or "user",
        source_hash=getattr(item, "source_hash", "") or "",
        excerpt=item.excerpt,
        rationale=item.rationale,
        created_at=item.created_at.isoformat(),
    )


def _observation_orm_to_response(obs: ProfileObservationORM) -> ObservationResponse:
    domains = _safe_json_loads(obs.domains_json, ["general"])
    if not isinstance(domains, list):
        domains = ["general"]
    evidence_items = [_evidence_orm_to_response(e) for e in (obs.evidence_items or [])[:10]]
    return ObservationResponse(
        id=obs.id,
        slug=obs.slug,
        category=obs.category,  # type: ignore[arg-type]
        label=obs.label,
        description=obs.description,
        domains=[str(d) for d in domains],
        confidence=round(float(obs.confidence), 3),
        status=obs.status,  # type: ignore[arg-type]
        review_reason=getattr(obs, "review_reason", None),
        extraction_method=getattr(obs, "extraction_method", "pci_v1") or "pci_v1",
        discovery_session_id=getattr(obs, "discovery_session_id", None),
        evidence_count=obs.evidence_count,
        contradiction_count=obs.contradiction_count,
        is_bias_category=obs.category in BIAS_CATEGORIES,
        first_observed_at=obs.first_observed_at.isoformat(),
        last_observed_at=obs.last_observed_at.isoformat(),
        last_confirmed_at=(
            obs.last_confirmed_at.isoformat()
            if getattr(obs, "last_confirmed_at", None) is not None
            else None
        ),
        temporal_state=getattr(obs, "temporal_state", "current") or "current",  # type: ignore[arg-type]
        temporal_note=getattr(obs, "temporal_note", None),
        created_at=obs.created_at.isoformat(),
        updated_at=obs.updated_at.isoformat(),
        evidence=evidence_items,
    )


def _knowledge_orm_to_response(item: PersonalKnowledgeORM) -> PersonalKnowledgeResponse:
    return PersonalKnowledgeResponse(
        id=item.id,
        key=item.key,
        category=item.category,
        domain=item.domain,
        title=item.title,
        value=item.value or item.content,
        content=item.content,
        source_type=item.source_type,
        scope=item.scope,
        confidence=round(float(item.confidence), 3),
        status=item.status,
        proficiency_tier=getattr(item, "proficiency_tier", "unknown") or "unknown",  # type: ignore[arg-type]
        validation_status=getattr(item, "validation_status", "unverified") or "unverified",
        evidence_count=int(getattr(item, "evidence_count", 1) or 1),
        contradiction_count=int(getattr(item, "contradiction_count", 0) or 0),
        last_reviewed_at=(
            item.last_reviewed_at.isoformat()
            if getattr(item, "last_reviewed_at", None) is not None
            else None
        ),
        review_reason=getattr(item, "review_reason", None),
        conversation_id=item.conversation_id,
        message_id=item.message_id,
        created_at=item.created_at.isoformat(),
        updated_at=item.updated_at.isoformat(),
    )


class ProfileManager:
    """Manages one-time profile seeding, observations, evidence, versions, and feedback."""

    def __init__(
        self,
        db: DatabaseManager,
        *,
        initial_profile_path: Path | None = None,
        classifier: BiasClassificationEngine | None = None,
        validator: ProfileValidator | None = None,
    ) -> None:
        self.db = db
        self.initial_profile_path = initial_profile_path or _DEFAULT_SEED_PATH
        self.classifier = classifier or BiasClassificationEngine()
        self.validator = validator or ProfileValidator()

    async def ensure_seeded(self) -> bool:
        """Seed initial cognitive hypotheses exactly once without overwriting user state."""
        async with self.db.session() as session:
            profile = await session.get(UserProfileORM, 1)
            if profile is not None and profile.initial_seeded:
                return False

            seed_data = json.loads(self.initial_profile_path.read_text(encoding="utf-8"))
            defaults = seed_data.get("profile_defaults", {})
            now = utc_now()

            if profile is None:
                profile = UserProfileORM(
                    id=1,
                    version=1,
                    initial_seeded=True,
                    summary=str(defaults.get("summary", "")),
                    preferred_depth=str(defaults.get("preferred_depth", "balanced")),
                    technical_level=str(defaults.get("technical_level", "advanced")),
                    challenge_openness=str(defaults.get("challenge_openness", "high")),
                    communication_style_json=json.dumps(
                        {
                            "reasoning_order": "why_first_then_structure_then_action",
                            "tone": "direct_and_respectful",
                            "evidence_standard": "verified_only",
                        }
                    ),
                    created_at=now,
                    updated_at=now,
                )
                session.add(profile)
            else:
                profile.initial_seeded = True
                profile.updated_at = now

            existing_slugs = set(
                (await session.execute(select(ProfileObservationORM.slug))).scalars().all()
            )

            seeded_labels: list[str] = []
            for entry in seed_data.get("observations", []):
                slug = str(entry["slug"])
                if slug in existing_slugs:
                    continue
                obs_id = str(uuid.uuid4())
                obs = ProfileObservationORM(
                    id=obs_id,
                    slug=slug,
                    category=str(entry["category"]),
                    label=str(entry["label"]),
                    description=str(entry["description"]),
                    domains_json=json.dumps(entry.get("domains", ["general"])),
                    confidence=float(entry.get("confidence", 0.55)),
                    status=str(entry.get("status", "seeded_hypothesis")),
                    evidence_count=1,
                    contradiction_count=0,
                    first_observed_at=now,
                    last_observed_at=now,
                    created_at=now,
                    updated_at=now,
                )
                session.add(obs)
                session.add(
                    ProfileEvidenceORM(
                        id=str(uuid.uuid4()),
                        observation_id=obs_id,
                        conversation_id=None,
                        message_id=None,
                        evidence_type="seeded",
                        domain=(entry.get("domains") or ["general"])[0],
                        excerpt="Seeded initial profile baseline hypothesis.",
                        rationale=str(
                            entry.get(
                                "evidence_rationale",
                                "Initial hypothesis imported from baseline configuration.",
                            )
                        ),
                        created_at=now,
                    )
                )
                seeded_labels.append(obs.label)

            existing_user_name = (
                await session.execute(
                    select(PersonalKnowledgeORM).where(PersonalKnowledgeORM.key == "user.name")
                )
            ).scalar_one_or_none()
            if existing_user_name is None:
                default_user = get_configured_identity().user_name
                session.add(
                    PersonalKnowledgeORM(
                        id=str(uuid.uuid4()),
                        key="user.name",
                        category="identity",
                        domain="general",
                        title="User Name",
                        value=default_user,
                        content=f"The user's name is {default_user}.",
                        source_type="explicit_user_statement",
                        scope="global",
                        confidence=1.0,
                        status="user_confirmed",
                        conversation_id=None,
                        message_id=None,
                        created_at=now,
                        updated_at=now,
                    )
                )

            existing_v1 = (
                await session.execute(
                    select(ProfileVersionORM).where(ProfileVersionORM.version_number == 1)
                )
            ).scalar_one_or_none()
            if existing_v1 is None:
                await self._record_version_tx(
                    session,
                    version_number=profile.version,
                    change_summary=(
                        f"Seeded {len(seeded_labels)} initial hypotheses from initial_profile.json."
                    ),
                    changed_by="seed",
                    profile=profile,
                )

            logger.info("Initial cognitive profile seeded (%d observations)", len(seeded_labels))
            return True

    async def get_profile(self) -> UserProfileResponse:
        """Return current user profile overview with status/category counts and knowledge."""
        await self.ensure_seeded()
        async with self.db.session() as session:
            profile = await session.get(UserProfileORM, 1)
            assert profile is not None

            obs_rows = (await session.execute(select(ProfileObservationORM))).scalars().all()
            status_counts: dict[str, int] = {}
            category_counts: dict[str, int] = {}
            for row in obs_rows:
                status_counts[row.status] = status_counts.get(row.status, 0) + 1
                category_counts[row.category] = category_counts.get(row.category, 0) + 1

            knowledge_rows = (
                await session.execute(
                    select(PersonalKnowledgeORM)
                    .where(PersonalKnowledgeORM.status.in_(("active", "user_confirmed")))
                    .order_by(PersonalKnowledgeORM.updated_at.desc())
                    .limit(100)
                )
            ).scalars().all()

            comm_style = _safe_json_loads(profile.communication_style_json, {})
            if not isinstance(comm_style, dict):
                comm_style = {}

            return UserProfileResponse(
                version=profile.version,
                initial_seeded=profile.initial_seeded,
                summary=profile.summary,
                preferred_depth=profile.preferred_depth,  # type: ignore[arg-type]
                technical_level=profile.technical_level,
                challenge_openness=profile.challenge_openness,  # type: ignore[arg-type]
                learning_paused=bool(getattr(profile, "learning_paused", False)),
                communication_style={str(k): str(v) for k, v in comm_style.items()},
                observation_counts_by_status=status_counts,
                observation_counts_by_category=category_counts,
                personal_knowledge=[_knowledge_orm_to_response(k) for k in knowledge_rows],
                created_at=profile.created_at.isoformat(),
                updated_at=profile.updated_at.isoformat(),
            )

    async def list_observations(
        self,
        *,
        category: str | None = None,
        status: str | None = None,
        domain: str | None = None,
        include_rejected: bool = True,
        include_archived: bool = False,
    ) -> list[ObservationResponse]:
        """List stored cognitive observations with supporting/contradicting evidence."""
        await self.ensure_seeded()
        async with self.db.session() as session:
            stmt = (
                select(ProfileObservationORM)
                .options(selectinload(ProfileObservationORM.evidence_items))
                .order_by(ProfileObservationORM.confidence.desc(), ProfileObservationORM.updated_at.desc())
            )
            if category:
                stmt = stmt.where(ProfileObservationORM.category == category)
            if status:
                stmt = stmt.where(ProfileObservationORM.status == status)
            else:
                excluded: list[str] = []
                if not include_rejected:
                    excluded.append("rejected")
                if not include_archived:
                    excluded.append("archived")
                if excluded:
                    stmt = stmt.where(ProfileObservationORM.status.notin_(tuple(excluded)))

            rows = (await session.execute(stmt)).scalars().all()
            results = [_observation_orm_to_response(row) for row in rows]
            if domain:
                norm_domain = self.classifier.slugify(domain)
                results = [
                    r for r in results if norm_domain in r.domains or "general" in r.domains
                ]
            return results

    async def list_personal_knowledge(
        self,
        *,
        status: str | None = None,
        include_archived: bool = False,
    ) -> list[PersonalKnowledgeResponse]:
        """List persisted personal knowledge items, optionally including flagged/archived rows."""
        await self.ensure_seeded()
        async with self.db.session() as session:
            stmt = select(PersonalKnowledgeORM).order_by(PersonalKnowledgeORM.updated_at.desc())
            if status:
                stmt = stmt.where(PersonalKnowledgeORM.status == status)
            elif not include_archived:
                stmt = stmt.where(PersonalKnowledgeORM.status.in_(("active", "user_confirmed")))
            rows = (await session.execute(stmt.limit(200))).scalars().all()
            return [_knowledge_orm_to_response(r) for r in rows]

    async def get_history(self, *, limit: int = 30) -> list[ProfileVersionResponse]:
        """Return historical profile version snapshots ordered newest-first."""
        await self.ensure_seeded()
        async with self.db.session() as session:
            rows = (
                await session.execute(
                    select(ProfileVersionORM)
                    .order_by(ProfileVersionORM.version_number.desc())
                    .limit(max(1, min(limit, 100)))
                )
            ).scalars().all()
            return [
                ProfileVersionResponse(
                    id=row.id,
                    version_number=row.version_number,
                    change_summary=row.change_summary,
                    changed_by=row.changed_by,
                    snapshot=_safe_json_loads(row.snapshot_json, {}),
                    created_at=row.created_at.isoformat(),
                )
                for row in rows
            ]

    async def patch_observation(
        self,
        observation_id: str,
        payload: ObservationPatchRequest,
    ) -> ObservationResponse | None:
        """Apply explicit user confirmation, rejection, or correction to an observation."""
        await self.ensure_seeded()
        async with self.db.session() as session:
            obs = (
                await session.execute(
                    select(ProfileObservationORM)
                    .options(selectinload(ProfileObservationORM.evidence_items))
                    .where(ProfileObservationORM.id == observation_id)
                )
            ).scalar_one_or_none()
            if obs is None:
                return None

            now = utc_now()
            profile = await session.get(UserProfileORM, 1)
            assert profile is not None

            if payload.action == "confirm":
                obs.status = "user_confirmed"
                obs.confidence = round(max(float(obs.confidence), 0.92), 3)
                obs.last_confirmed_at = now
                obs.temporal_state = "current"
                obs.temporal_note = None
                change_desc = f"User confirmed observation '{obs.label}'."
                fb_type = "confirm_observation"
            elif payload.action == "reject":
                obs.status = "rejected"
                obs.confidence = 0.0
                obs.temporal_state = "superseded"
                change_desc = f"User rejected observation '{obs.label}'."
                fb_type = "reject_observation"
            else:
                if payload.label is not None:
                    obs.label = payload.label.strip()
                if payload.description is not None:
                    obs.description = payload.description.strip()
                if payload.category is not None:
                    obs.category = payload.category
                if payload.domains is not None and len(payload.domains) > 0:
                    cleaned = [self.classifier.slugify(d) for d in payload.domains if d.strip()]
                    obs.domains_json = json.dumps(cleaned or ["general"])
                if obs.status != "rejected":
                    obs.status = "user_confirmed"
                    obs.confidence = round(max(float(obs.confidence), 0.90), 3)
                    obs.last_confirmed_at = now
                    obs.temporal_state = "current"
                    obs.temporal_note = "Updated via explicit user correction."
                change_desc = f"User corrected observation '{obs.label}'."
                fb_type = "correction"

            obs.updated_at = now
            obs.last_observed_at = now

            if payload.comment or payload.action in ("confirm", "reject", "correct"):
                session.add(
                    ProfileEvidenceORM(
                        id=str(uuid.uuid4()),
                        observation_id=obs.id,
                        conversation_id=None,
                        message_id=None,
                        evidence_type="user_feedback",
                        domain="general",
                        excerpt=(payload.comment or change_desc)[:350],
                        rationale=change_desc,
                        created_at=now,
                    )
                )
                session.add(
                    UserFeedbackORM(
                        id=str(uuid.uuid4()),
                        observation_id=obs.id,
                        feedback_type=fb_type,
                        comment=payload.comment or change_desc,
                        created_at=now,
                    )
                )

            profile.version += 1
            profile.updated_at = now
            await self._record_version_tx(
                session,
                version_number=profile.version,
                change_summary=change_desc,
                changed_by="user",
                profile=profile,
            )

            await session.flush()
            refreshed = (
                await session.execute(
                    select(ProfileObservationORM)
                    .options(selectinload(ProfileObservationORM.evidence_items))
                    .where(ProfileObservationORM.id == obs.id)
                )
            ).scalar_one()
            return _observation_orm_to_response(refreshed)

    async def record_feedback(self, payload: ProfileFeedbackRequest) -> dict[str, Any]:
        """Persist user answer feedback or preference updates and evolve profile safely."""
        await self.ensure_seeded()
        async with self.db.session() as session:
            profile = await session.get(UserProfileORM, 1)
            assert profile is not None
            now = utc_now()

            fb_id = str(uuid.uuid4())
            target_pref: str | None = None
            changed_summary: str | None = None

            if payload.feedback_type == "too_detailed":
                profile.preferred_depth = "concise"
                target_pref = "preferred_depth=concise"
                changed_summary = "User marked response too detailed; set preferred_depth='concise'."
            elif payload.feedback_type == "too_brief":
                profile.preferred_depth = "detailed"
                target_pref = "preferred_depth=detailed"
                changed_summary = "User marked response too brief; set preferred_depth='detailed'."
            elif payload.feedback_type == "preference_edit":
                parts: list[str] = []
                if payload.preferred_depth is not None:
                    profile.preferred_depth = payload.preferred_depth
                    parts.append(f"preferred_depth={payload.preferred_depth}")
                if payload.challenge_openness is not None:
                    profile.challenge_openness = payload.challenge_openness
                    parts.append(f"challenge_openness={payload.challenge_openness}")
                if payload.technical_level is not None and payload.technical_level.strip():
                    profile.technical_level = payload.technical_level.strip()[:32]
                    parts.append(f"technical_level={profile.technical_level}")
                if parts:
                    target_pref = ", ".join(parts)
                    changed_summary = f"User updated profile preferences: {target_pref}."

            if payload.observation_id and payload.feedback_type in (
                "confirm_observation",
                "reject_observation",
            ):
                obs = await session.get(ProfileObservationORM, payload.observation_id)
                if obs is not None:
                    if payload.feedback_type == "confirm_observation":
                        obs.status = "user_confirmed"
                        obs.confidence = round(max(float(obs.confidence), 0.92), 3)
                        obs.last_confirmed_at = now
                        obs.temporal_state = "current"
                        obs.temporal_note = None
                        changed_summary = f"User confirmed observation '{obs.label}' via feedback."
                    else:
                        obs.status = "rejected"
                        obs.confidence = 0.0
                        obs.temporal_state = "superseded"
                        changed_summary = f"User rejected observation '{obs.label}' via feedback."
                    obs.updated_at = now

            session.add(
                UserFeedbackORM(
                    id=fb_id,
                    conversation_id=payload.conversation_id,
                    message_id=payload.message_id,
                    observation_id=payload.observation_id,
                    feedback_type=payload.feedback_type,
                    comment=payload.comment,
                    target_preference=target_pref,
                    created_at=now,
                )
            )

            if changed_summary:
                profile.version += 1
                profile.updated_at = now
                await self._record_version_tx(
                    session,
                    version_number=profile.version,
                    change_summary=changed_summary,
                    changed_by="user_feedback",
                    profile=profile,
                )

            return {
                "status": "recorded",
                "feedback_id": fb_id,
                "profile_version": profile.version,
                "preferred_depth": profile.preferred_depth,
                "challenge_openness": profile.challenge_openness,
                "technical_level": profile.technical_level,
            }

    async def apply_validated_observation(
        self,
        raw_candidate: CandidateObservation,
        *,
        conversation_id: str | None,
        message_id: str | None,
        domain: str,
        source_role: str = "user",
        extraction_method: str = "pci_v1",
        discovery_session_id: str | None = None,
    ) -> dict[str, Any]:
        """Classify, provenance-check, deterministically validate, and persist an observation."""
        await self.ensure_seeded()
        norm_role = (source_role or "").strip().lower()
        if norm_role not in ("user", "user_feedback"):
            return {
                "applied": False,
                "slug": raw_candidate.slug,
                "reason": f"Rejected non-user provenance role '{source_role}'.",
            }

        candidate = self.classifier.classify_candidate(raw_candidate)
        if self.classifier.is_bare_category_slug(candidate.slug):
            return {
                "applied": False,
                "slug": candidate.slug,
                "reason": f"Rejected overly broad bare category slug '{candidate.slug}'.",
            }
        norm_domain = self.classifier.slugify(domain or candidate.domains[0] or "general")
        clean_excerpt = candidate.excerpt.strip()[:350]
        ev_type = "contradicting" if candidate.signal_type == "contradicting" else "supporting"
        normalized_hash_input = (
            f"{candidate.slug}|{ev_type}|{norm_domain}|"
            f"{conversation_id or ''}|{message_id or ''}|"
            f"{' '.join(clean_excerpt.lower().split())}"
        )
        source_hash = hashlib.sha256(normalized_hash_input.encode("utf-8")).hexdigest()[:40]

        async with self.db.session() as session:
            profile = await session.get(UserProfileORM, 1)
            assert profile is not None

            existing = (
                await session.execute(
                    select(ProfileObservationORM).where(ProfileObservationORM.slug == candidate.slug)
                )
            ).scalar_one_or_none()

            # Deduplicate re-processed identical messages or near-identical paraphrases in same conversation
            if existing is not None:
                if message_id is not None and source_hash:
                    dup_hash = (
                        await session.execute(
                            select(ProfileEvidenceORM.id)
                            .where(ProfileEvidenceORM.observation_id == existing.id)
                            .where(ProfileEvidenceORM.message_id == message_id)
                            .where(ProfileEvidenceORM.source_hash == source_hash)
                            .limit(1)
                        )
                    ).scalar_one_or_none()
                    if dup_hash is not None:
                        return {
                            "applied": False,
                            "action": "duplicate_skipped",
                            "slug": existing.slug,
                            "status": existing.status,
                            "confidence": existing.confidence,
                            "reason": "Duplicate evidence hash skipped without inflating confidence.",
                        }
                if clean_excerpt and conversation_id and message_id is not None:
                    norm_new_ex = " ".join(clean_excerpt.lower().split())
                    same_conv_excerpts = (
                        await session.execute(
                            select(ProfileEvidenceORM.excerpt)
                            .where(ProfileEvidenceORM.observation_id == existing.id)
                            .where(ProfileEvidenceORM.conversation_id == conversation_id)
                            .where(ProfileEvidenceORM.evidence_type == ev_type)
                            .order_by(ProfileEvidenceORM.created_at.desc())
                            .limit(10)
                        )
                    ).scalars().all()
                    for prev_ex in same_conv_excerpts:
                        norm_prev = " ".join((prev_ex or "").lower().split())
                        if norm_prev and SequenceMatcher(None, norm_prev, norm_new_ex).ratio() >= 0.88:
                            return {
                                "applied": False,
                                "action": "duplicate_skipped",
                                "slug": existing.slug,
                                "status": existing.status,
                                "confidence": existing.confidence,
                                "reason": "Paraphrased/duplicate evidence in same conversation skipped without inflating confidence.",
                            }

            distinct_convs = 0
            is_new_conv = True
            if existing is not None:
                supp_convs = (
                    await session.execute(
                        select(ProfileEvidenceORM.conversation_id)
                        .where(ProfileEvidenceORM.observation_id == existing.id)
                        .where(ProfileEvidenceORM.evidence_type == "supporting")
                        .where(ProfileEvidenceORM.conversation_id.is_not(None))
                    )
                ).scalars().all()
                conv_set = {c for c in supp_convs if c}
                distinct_convs = len(conv_set)
                is_new_conv = bool(conversation_id and conversation_id not in conv_set)

            existing_domains = (
                _safe_json_loads(existing.domains_json, ["general"]) if existing else []
            )
            decision = self.validator.validate_candidate(
                candidate=candidate,
                existing_status=existing.status if existing else None,  # type: ignore[arg-type]
                existing_confidence=existing.confidence if existing else None,
                existing_evidence_count=existing.evidence_count if existing else 0,
                existing_contradiction_count=existing.contradiction_count if existing else 0,
                existing_domains=existing_domains if isinstance(existing_domains, list) else ["general"],
                distinct_supporting_conversations=distinct_convs,
                is_new_conversation_evidence=is_new_conv,
                is_discovery_session=bool(discovery_session_id),
            )

            if not decision.accepted:
                return {
                    "applied": False,
                    "action": "rejected",
                    "slug": candidate.slug,
                    "reason": decision.reason,
                }

            now = utc_now()
            previous_status = existing.status if existing else None

            if existing is None:
                obs = ProfileObservationORM(
                    id=str(uuid.uuid4()),
                    slug=candidate.slug,
                    category=candidate.category,
                    label=candidate.label,
                    description=candidate.description,
                    domains_json=json.dumps(decision.merged_domains),
                    confidence=decision.new_confidence,
                    status=decision.new_status,
                    extraction_method=extraction_method[:48],
                    discovery_session_id=discovery_session_id,
                    evidence_count=decision.new_evidence_count,
                    contradiction_count=decision.new_contradiction_count,
                    first_observed_at=now,
                    last_observed_at=now,
                    created_at=now,
                    updated_at=now,
                )
                session.add(obs)
            else:
                obs = existing
                obs.domains_json = json.dumps(decision.merged_domains)
                obs.confidence = decision.new_confidence
                obs.status = decision.new_status
                if discovery_session_id and not obs.discovery_session_id:
                    obs.discovery_session_id = discovery_session_id
                obs.evidence_count = decision.new_evidence_count
                obs.contradiction_count = decision.new_contradiction_count
                if candidate.signal_type == "contradicting":
                    prior_doms = [str(d) for d in (existing_domains or []) if str(d) != "general"]
                    cross_domain = bool(prior_doms and norm_domain != "general" and norm_domain not in prior_doms)
                    if cross_domain:
                        obs.temporal_state = "current"
                        obs.temporal_note = (
                            f"Context-dependent difference noted in '{norm_domain}' vs prior {prior_doms}."
                        )
                    elif obs.status == "tentative" and decision.new_contradiction_count >= decision.new_evidence_count:
                        obs.temporal_state = "historical"
                        obs.temporal_note = (
                            "Earlier pattern contradicted by newer evidence; preserved in evidence history."
                        )
                    obs.review_reason = (
                        "Conflicting evidence observed; flagged for user verification."
                    )
                else:
                    obs.temporal_state = "current"
                    if obs.temporal_note and "No reinforcing evidence" in obs.temporal_note:
                        obs.temporal_note = None
                obs.last_observed_at = now
                obs.updated_at = now

            if decision.record_evidence:
                session.add(
                    ProfileEvidenceORM(
                        id=str(uuid.uuid4()),
                        observation_id=obs.id,
                        conversation_id=conversation_id,
                        message_id=message_id,
                        evidence_type=ev_type,
                        discovery_session_id=discovery_session_id,
                        domain=norm_domain,
                        source_role=norm_role,
                        source_hash=source_hash,
                        excerpt=clean_excerpt,
                        rationale=candidate.rationale[:500] or decision.reason,
                        created_at=now,
                    )
                )

            if previous_status is None or previous_status != decision.new_status:
                profile.version += 1
                profile.updated_at = now
                summary = (
                    f"Added {decision.new_status} observation '{obs.label}'"
                    if previous_status is None
                    else f"Updated '{obs.label}' status: {previous_status} -> {decision.new_status}"
                )
                await self._record_version_tx(
                    session,
                    version_number=profile.version,
                    change_summary=summary,
                    changed_by="learning_manager",
                    profile=profile,
                )

            action_name = (
                "created"
                if previous_status is None
                else (
                    "contradicted"
                    if candidate.signal_type == "contradicting"
                    else ("promoted" if previous_status != decision.new_status else "reinforced")
                )
            )
            return {
                "applied": True,
                "action": action_name,
                "slug": obs.slug,
                "status": obs.status,
                "confidence": obs.confidence,
                "reason": decision.reason,
            }

    async def upsert_personal_knowledge(
        self,
        candidate: CandidateKnowledge,
        *,
        conversation_id: str | None = None,
        message_id: str | None = None,
        source_type: str = "inferred",
        source_role: str = "user",
        confidence: float = 0.65,
        status: str | None = None,
    ) -> dict[str, Any]:
        """Store or update stable personal/domain knowledge while protecting explicit user facts and provenance."""
        await self.ensure_seeded()
        if (source_role or "").strip().lower() not in ("user", "user_reported"):
            return {
                "updated": False,
                "key": candidate.key,
                "reason": f"Rejected non-user provenance role '{source_role}'.",
            }
        norm_key = self.classifier.normalize_knowledge_key(candidate.key)[:115]
        if norm_key == "identity.name" and source_type not in EXPLICIT_TRUSTED_SOURCES:
            return {
                "updated": False,
                "key": norm_key,
                "reason": "Ignored inferred duplicate identity.name in favor of canonical user.name.",
            }
        norm_domain = self.classifier.slugify(candidate.domain or "general")[:48]
        is_trusted = source_type in EXPLICIT_TRUSTED_SOURCES
        target_status = status or ("user_confirmed" if is_trusted else "active")
        target_conf = 1.0 if source_type == "explicit_user_statement" else (0.98 if is_trusted else confidence)
        clean_value = (candidate.value or candidate.content).strip()[:500]
        clean_content = candidate.content.strip()[:1000]
        explicit_tier_arg = (
            candidate.proficiency_tier
            if getattr(candidate, "proficiency_tier", "unknown") != "unknown"
            else None
        )

        async with self.db.session() as session:
            profile = await session.get(UserProfileORM, 1)
            assert profile is not None

            existing = (
                await session.execute(
                    select(PersonalKnowledgeORM).where(PersonalKnowledgeORM.key == norm_key)
                )
            ).scalar_one_or_none()
            if existing is None and not is_trusted:
                # Deduplicate paraphrased inferred knowledge within the same domain & category
                same_scope_rows = (
                    await session.execute(
                        select(PersonalKnowledgeORM)
                        .where(PersonalKnowledgeORM.domain == norm_domain)
                        .where(PersonalKnowledgeORM.category == candidate.category)
                        .where(PersonalKnowledgeORM.status.in_(("active", "user_confirmed")))
                        .limit(25)
                    )
                ).scalars().all()
                norm_val = " ".join(clean_value.lower().split())
                norm_cont = " ".join(clean_content.lower().split())
                for cand_row in same_scope_rows:
                    prev_val = " ".join((cand_row.value or "").lower().split())
                    prev_cont = " ".join((cand_row.content or "").lower().split())
                    if (
                        (norm_val and prev_val and SequenceMatcher(None, norm_val, prev_val).ratio() >= 0.85)
                        or (norm_cont and prev_cont and SequenceMatcher(None, norm_cont, prev_cont).ratio() >= 0.85)
                    ):
                        existing = cand_row
                        norm_key = cand_row.key
                        break
            now = utc_now()
            if existing is not None:
                if existing.source_type in EXPLICIT_TRUSTED_SOURCES and not is_trusted:
                    return {
                        "updated": False,
                        "key": norm_key,
                        "reason": "Preserved explicit user-provided fact over inference.",
                    }

                # Duplicate reprocessing guard: identical message/value never inflates evidence or confidence
                same_message = bool(
                    message_id and existing.message_id and message_id == existing.message_id
                )
                same_text = (
                    existing.value.strip().lower() == clean_value.lower()
                    and existing.content.strip().lower() == clean_content.lower()
                )
                if same_message and same_text:
                    return {
                        "updated": False,
                        "key": norm_key,
                        "action": "duplicate_skipped",
                        "id": existing.id,
                        "reason": "Duplicate message already consolidated without inflating confidence.",
                    }

                # Contradiction detection (never silently overwrite prior confirmed claims, except explicit user corrections like user.name)
                conflict_reason = (
                    detect_knowledge_contradiction(existing.content, clean_content)
                    if norm_key not in ("user.name", "user.location", "user.role")
                    else None
                )
                if conflict_reason is not None and existing.source_type in EXPLICIT_TRUSTED_SOURCES:
                    existing.contradiction_count = int(existing.contradiction_count or 0) + 1
                    existing.validation_status = "conflicting"
                    existing.status = "needs_review"
                    existing.review_reason = conflict_reason
                    existing.last_reviewed_at = now
                    existing.updated_at = now
                    profile.version += 1
                    profile.updated_at = now
                    await self._record_version_tx(
                        session,
                        version_number=profile.version,
                        change_summary=f"Flagged conflict on '{norm_key}': {conflict_reason}",
                        changed_by="domain_consolidator",
                        profile=profile,
                    )
                    return {
                        "updated": False,
                        "conflict": True,
                        "key": norm_key,
                        "id": existing.id,
                        "reason": conflict_reason,
                    }

                changed = (
                    existing.value != clean_value
                    or existing.content != clean_content
                    or existing.category != candidate.category
                    or existing.domain != norm_domain
                    or existing.scope != candidate.scope
                )
                new_ev_count = int(existing.evidence_count or 1)
                if (conversation_id and conversation_id != existing.conversation_id) or (
                    message_id and message_id != existing.message_id
                ):
                    new_ev_count += 1

                computed_tier = classify_proficiency_tier(
                    category=candidate.category,
                    text=f"{candidate.title} {clean_value} {clean_content}",
                    source_type=source_type,
                    evidence_count=new_ev_count,
                    explicit_tier=explicit_tier_arg,
                )
                existing.category = candidate.category
                existing.domain = norm_domain
                existing.title = candidate.title.strip()[:200]
                existing.value = clean_value
                existing.content = clean_content
                existing.source_type = source_type
                existing.scope = candidate.scope
                existing.status = target_status
                existing.proficiency_tier = computed_tier
                existing.validation_status = (
                    "user_confirmed"
                    if is_trusted
                    else ("evidence_backed" if new_ev_count >= 2 else "unverified")
                )
                existing.evidence_count = new_ev_count
                existing.last_reviewed_at = now
                existing.confidence = round(max(float(existing.confidence), target_conf) if not is_trusted else target_conf, 3)
                existing.conversation_id = conversation_id or existing.conversation_id
                existing.message_id = message_id or existing.message_id
                existing.updated_at = now
                if changed and is_trusted:
                    profile.version += 1
                    profile.updated_at = now
                    await self._record_version_tx(
                        session,
                        version_number=profile.version,
                        change_summary=f"Updated {candidate.category} fact '{norm_key}' ({source_type}).",
                        changed_by="user" if source_type == "user_reported" else "explicit_extractor",
                        profile=profile,
                    )
                return {"updated": True, "key": norm_key, "action": "updated", "id": existing.id}

            computed_tier = classify_proficiency_tier(
                category=candidate.category,
                text=f"{candidate.title} {clean_value} {clean_content}",
                source_type=source_type,
                evidence_count=1,
                explicit_tier=explicit_tier_arg,
            )
            new_id = str(uuid.uuid4())
            session.add(
                PersonalKnowledgeORM(
                    id=new_id,
                    key=norm_key,
                    category=candidate.category,
                    domain=norm_domain,
                    title=candidate.title.strip()[:200],
                    value=clean_value,
                    content=clean_content,
                    source_type=source_type,
                    scope=candidate.scope,
                    confidence=round(target_conf, 3),
                    status=target_status,
                    proficiency_tier=computed_tier,
                    validation_status="user_confirmed" if is_trusted else "unverified",
                    evidence_count=1,
                    contradiction_count=0,
                    last_reviewed_at=now,
                    conversation_id=conversation_id,
                    message_id=message_id,
                    created_at=now,
                    updated_at=now,
                )
            )
            if is_trusted:
                profile.version += 1
                profile.updated_at = now
                await self._record_version_tx(
                    session,
                    version_number=profile.version,
                    change_summary=f"Stored {candidate.category} fact '{norm_key}' ({source_type}).",
                    changed_by="user" if source_type == "user_reported" else "explicit_extractor",
                    profile=profile,
                )
            return {"updated": True, "key": norm_key, "action": "created", "id": new_id}

    async def create_manual_knowledge(
        self, payload: ManualKnowledgeCreateRequest
    ) -> PersonalKnowledgeResponse:
        """Manually add a user-reported identity fact, domain experience, expertise, or preference."""
        await self.ensure_seeded()
        norm_domain = self.classifier.slugify(payload.domain or "general")[:48]
        default_scope = (
            "global"
            if payload.category in ("identity", "communication_preference", "learning_preference")
            or norm_domain == "general"
            else "domain"
        )
        scope = payload.scope or default_scope
        raw_key = payload.key or f"{norm_domain}.{payload.category}.{payload.title}"
        cand = CandidateKnowledge(
            key=self.classifier.normalize_knowledge_key(raw_key),
            category=payload.category,
            domain=norm_domain,
            title=payload.title.strip(),
            value=payload.value.strip(),
            content=(payload.content or f"{payload.title.strip()}: {payload.value.strip()}").strip(),
            scope=scope,  # type: ignore[arg-type]
        )
        res = await self.upsert_personal_knowledge(
            cand,
            source_type="user_reported",
            confidence=1.0,
            status="user_confirmed",
        )
        async with self.db.session() as session:
            item = await session.get(PersonalKnowledgeORM, res["id"])
            assert item is not None
            return _knowledge_orm_to_response(item)

    async def update_manual_knowledge(
        self, knowledge_id: str, payload: ManualKnowledgePatchRequest
    ) -> PersonalKnowledgeResponse | None:
        """Edit a stored personal knowledge or domain experience/preference entry."""
        await self.ensure_seeded()
        async with self.db.session() as session:
            item = await session.get(PersonalKnowledgeORM, knowledge_id)
            if item is None:
                return None
            profile = await session.get(UserProfileORM, 1)
            assert profile is not None
            now = utc_now()

            if payload.category is not None:
                item.category = payload.category
            if payload.domain is not None:
                item.domain = self.classifier.slugify(payload.domain)[:48]
            if payload.title is not None:
                item.title = payload.title.strip()[:200]
            if payload.value is not None:
                item.value = payload.value.strip()[:500]
                if payload.content is None:
                    item.content = f"{item.title}: {item.value}"[:1000]
            if payload.content is not None:
                item.content = payload.content.strip()[:1000]
            if payload.scope is not None:
                item.scope = payload.scope

            item.source_type = "user_reported"
            item.status = "user_confirmed"
            item.confidence = 1.0
            item.updated_at = now

            profile.version += 1
            profile.updated_at = now
            await self._record_version_tx(
                session,
                version_number=profile.version,
                change_summary=f"User updated knowledge '{item.key}'.",
                changed_by="user",
                profile=profile,
            )
            await session.flush()
            return _knowledge_orm_to_response(item)

    async def delete_knowledge(self, knowledge_id: str) -> bool:
        """Delete a stored personal knowledge record safely."""
        await self.ensure_seeded()
        async with self.db.session() as session:
            item = await session.get(PersonalKnowledgeORM, knowledge_id)
            if item is None:
                return False
            profile = await session.get(UserProfileORM, 1)
            assert profile is not None
            deleted_key = item.key
            await session.delete(item)
            profile.version += 1
            profile.updated_at = utc_now()
            await self._record_version_tx(
                session,
                version_number=profile.version,
                change_summary=f"User deleted knowledge '{deleted_key}'.",
                changed_by="user",
                profile=profile,
            )
            return True

    async def create_manual_observation(
        self, payload: ManualObservationCreateRequest
    ) -> ObservationResponse:
        """Manually add a user-reported behavioral pattern, reasoning pattern, or possible bias."""
        await self.ensure_seeded()
        slug = self.classifier.slugify(payload.label)
        clean_domains = [self.classifier.slugify(d) for d in payload.domains if d.strip()] or ["general"]
        async with self.db.session() as session:
            profile = await session.get(UserProfileORM, 1)
            assert profile is not None
            now = utc_now()

            existing = (
                await session.execute(
                    select(ProfileObservationORM).where(ProfileObservationORM.slug == slug)
                )
            ).scalar_one_or_none()

            if existing is not None:
                slug = f"{slug}_{uuid.uuid4().hex[:6]}"

            obs_id = str(uuid.uuid4())
            status_val = "user_confirmed" if payload.confirmed else "tentative"
            conf_val = 0.95 if payload.confirmed else 0.45
            obs = ProfileObservationORM(
                id=obs_id,
                slug=slug,
                category=payload.category,
                label=payload.label.strip()[:200],
                description=payload.description.strip()[:800],
                domains_json=json.dumps(clean_domains[:8]),
                confidence=conf_val,
                status=status_val,
                evidence_count=1,
                contradiction_count=0,
                first_observed_at=now,
                last_observed_at=now,
                created_at=now,
                updated_at=now,
            )
            session.add(obs)
            session.add(
                ProfileEvidenceORM(
                    id=str(uuid.uuid4()),
                    observation_id=obs_id,
                    conversation_id=None,
                    message_id=None,
                    evidence_type="user_feedback",
                    domain=clean_domains[0],
                    excerpt=payload.description.strip()[:350],
                    rationale="Self-reported by user in Cognitive Profile dashboard.",
                    created_at=now,
                )
            )
            profile.version += 1
            profile.updated_at = now
            await self._record_version_tx(
                session,
                version_number=profile.version,
                change_summary=f"User added {payload.category} '{obs.label}'.",
                changed_by="user",
                profile=profile,
            )
            await session.flush()
            refreshed = (
                await session.execute(
                    select(ProfileObservationORM)
                    .options(selectinload(ProfileObservationORM.evidence_items))
                    .where(ProfileObservationORM.id == obs_id)
                )
            ).scalar_one()
            return _observation_orm_to_response(refreshed)

    async def delete_observation(self, observation_id: str) -> bool:
        """Delete an observation cleanly when requested by the user."""
        await self.ensure_seeded()
        async with self.db.session() as session:
            obs = await session.get(ProfileObservationORM, observation_id)
            if obs is None:
                return False
            profile = await session.get(UserProfileORM, 1)
            assert profile is not None
            label = obs.label
            await session.delete(obs)
            profile.version += 1
            profile.updated_at = utc_now()
            await self._record_version_tx(
                session,
                version_number=profile.version,
                change_summary=f"User deleted observation '{label}'.",
                changed_by="user",
                profile=profile,
            )
            return True

    async def restore_record(
        self,
        record_type: Literal["observation", "personal_knowledge"],
        record_id: str,
    ) -> RestoreRecordResponse | None:
        """Reversibly restore an archived or needs_review observation or knowledge record."""
        await self.ensure_seeded()
        async with self.db.session() as session:
            profile = await session.get(UserProfileORM, 1)
            assert profile is not None
            now = utc_now()

            if record_type == "observation":
                row = await session.get(ProfileObservationORM, record_id)
                if row is None:
                    return None
                prev = row.previous_status
                target_status = (
                    prev
                    if prev in ("seeded_hypothesis", "tentative", "repeated", "user_confirmed")
                    else "tentative"
                )
                prior_cur = row.status
                row.status = target_status
                row.review_reason = None
                row.previous_status = None
                row.updated_at = now
                profile.version += 1
                profile.updated_at = now
                await self._record_version_tx(
                    session,
                    version_number=profile.version,
                    change_summary=f"Restored observation '{row.label}' ({prior_cur} -> {target_status}).",
                    changed_by="user",
                    profile=profile,
                )
                return RestoreRecordResponse(
                    restored=True,
                    record_type="observation",
                    record_id=row.id,
                    previous_status=prior_cur,
                    restored_status=target_status,
                    profile_version=profile.version,
                )

            krow = await session.get(PersonalKnowledgeORM, record_id)
            if krow is None:
                return None
            kprev = krow.previous_status
            target_kstatus = (
                kprev
                if kprev in ("active", "user_confirmed")
                else ("user_confirmed" if krow.source_type in EXPLICIT_TRUSTED_SOURCES else "active")
            )
            kprior = krow.status
            krow.status = target_kstatus
            krow.review_reason = None
            krow.previous_status = None
            krow.updated_at = now
            profile.version += 1
            profile.updated_at = now
            await self._record_version_tx(
                session,
                version_number=profile.version,
                change_summary=f"Restored knowledge '{krow.key}' ({kprior} -> {target_kstatus}).",
                changed_by="user",
                profile=profile,
            )
            return RestoreRecordResponse(
                restored=True,
                record_type="personal_knowledge",
                record_id=krow.id,
                previous_status=kprior,
                restored_status=target_kstatus,
                profile_version=profile.version,
            )

    async def _record_version_tx(
        self,
        session: Any,
        *,
        version_number: int,
        change_summary: str,
        changed_by: str,
        profile: UserProfileORM,
    ) -> None:
        obs_counts = (
            await session.execute(
                select(ProfileObservationORM.status, func.count(ProfileObservationORM.id)).group_by(
                    ProfileObservationORM.status
                )
            )
        ).all()
        snapshot = {
            "version": version_number,
            "preferred_depth": profile.preferred_depth,
            "technical_level": profile.technical_level,
            "challenge_openness": profile.challenge_openness,
            "observation_counts": {status: count for status, count in obs_counts},
        }
        session.add(
            ProfileVersionORM(
                id=str(uuid.uuid4()),
                version_number=version_number,
                change_summary=change_summary,
                changed_by=changed_by,
                snapshot_json=json.dumps(snapshot),
                created_at=utc_now(),
            )
        )

    async def set_learning_paused(self, paused: bool) -> bool:
        """Persist automatic continuous-learning pause/resume preference without altering chat or memory."""
        await self.ensure_seeded()
        async with self.db.session() as session:
            profile = await session.get(UserProfileORM, 1)
            assert profile is not None
            profile.learning_paused = bool(paused)
            profile.updated_at = utc_now()
            return bool(profile.learning_paused)

    async def refresh_temporal_aging(self, *, stale_days: int = 90) -> int:
        """Reversibly flag stale unconfirmed observations without decaying user_confirmed facts."""
        await self.ensure_seeded()
        cutoff = utc_now() - timedelta(days=max(1, stale_days))
        updated = 0
        async with self.db.session() as session:
            rows = (
                await session.execute(
                    select(ProfileObservationORM).where(
                        ProfileObservationORM.status == "tentative"
                    )
                )
            ).scalars().all()
            for obs in rows:
                last_ts = obs.last_observed_at
                if last_ts.tzinfo is None:
                    last_ts = last_ts.replace(tzinfo=cutoff.tzinfo)
                if last_ts < cutoff and obs.temporal_state == "current":
                    obs.temporal_state = "unknown"
                    obs.temporal_note = (
                        f"No reinforcing evidence in >{stale_days} days; unconfirmed signal status unknown."
                    )
                    obs.updated_at = utc_now()
                    updated += 1
        return updated
