"""Personal Cognitive Model (PCM) consolidation, versioning, diffing, and retrieval engine."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import selectinload

from app.db.database import DatabaseManager
from app.db.models import (
    CognitiveDiscoverySessionORM,
    DomainProfileORM,
    LearningMetricsORM,
    PersonalCognitiveModelVersionORM,
    PersonalKnowledgeORM,
    ProfileObservationORM,
    ProfileVersionORM,
    UserFeedbackORM,
    UserProfileORM,
    utc_now,
)
from app.personalization.bias_classifier import BiasClassificationEngine
from app.personalization.domain_consolidator import DomainConsolidationEngine
from app.personalization.memory_manager import MemoryManager, _safe_domains
from app.personalization.pattern_extractor import _parse_json_object
from app.personalization.profile_manager import (
    ProfileManager,
    _knowledge_orm_to_response,
    _safe_json_loads,
)
from app.personalization.schemas import (
    BIAS_CATEGORIES,
    EXPLICIT_TRUSTED_SOURCES,
    PCMConsolidationStatusResponse,
    PCMDimensionName,
    PCMDimensionSection,
    PCMDomainCognitiveProfile,
    PCMFindingItem,
    PCMGeneralProfile,
    PCMVersionDiffResponse,
    PCMVersionSummary,
    PersonalCognitiveModelResponse,
)
from app.services.ollama_service import OllamaService

logger = logging.getLogger(__name__)

_DECISION_KW_RE = re.compile(
    r"\b(decision|roi|risk|tradeoff|position sizing|stop[- ]loss|exit|abandon|commitment|expected value|short[- ]term|long[- ]term)\b",
    re.IGNORECASE,
)
_PROBLEM_KW_RE = re.compile(
    r"\b(problem|debug|root[- ]cause|architecture|practical|structure|experiment|refactor|simplicity|verification|failure recovery)\b",
    re.IGNORECASE,
)

_DIMENSION_TITLES: dict[PCMDimensionName, str] = {
    "reasoning": "General Reasoning Profile",
    "decision_making": "Decision-Making Profile",
    "problem_solving": "Problem-Solving Profile",
    "learning": "Learning Profile",
    "behavioral": "Behavioral Profile",
    "cognitive_bias": "Cognitive Bias Profile",
}


def classify_pcm_dimension(category: str, slug: str, label: str, description: str) -> PCMDimensionName:
    """Map a PCI observation deterministically into one of the six PCM dimensions."""
    if category in BIAS_CATEGORIES:
        return "cognitive_bias"
    if category in ("learning_preference", "communication_preference"):
        return "learning"
    if category in ("behavioral_pattern", "behavioural_pattern"):
        return "behavioral"
    text_blob = f"{slug} {label} {description}"
    if category in ("risk_tendency", "personal_value") or _DECISION_KW_RE.search(text_blob):
        return "decision_making"
    if _PROBLEM_KW_RE.search(text_blob):
        return "problem_solving"
    return "reasoning"


def _strip_volatile_timestamps(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_volatile_timestamps(v)
            for k, v in obj.items()
            if k not in ("last_reviewed_at",)
        }
    if isinstance(obj, list):
        return [_strip_volatile_timestamps(v) for v in obj]
    return obj


def _compute_pcm_hash(payload_obj: dict[str, Any]) -> str:
    canonical = json.dumps(
        _strip_volatile_timestamps(payload_obj),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:48]


def _extract_model_index(model_dict: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Flatten findings across Level 1 and Level 2 by unique slug|scope key for diffing."""
    index: dict[str, dict[str, Any]] = {}
    gp = model_dict.get("general_profile") or {}
    for dim_key in ("reasoning", "decision_making", "problem_solving", "learning", "behavioral", "cognitive_biases"):
        sec = gp.get(dim_key) or {}
        for bucket in ("confirmed_items", "validated_items", "provisional_hypotheses"):
            for item in sec.get(bucket) or []:
                slug = str(item.get("slug", ""))
                if slug:
                    index[f"general:{dim_key}:{slug}"] = item

    for dom_name, dom_prof in (model_dict.get("domain_profiles") or {}).items():
        for bucket in (
            "reasoning_patterns",
            "decision_patterns",
            "problem_solving_patterns",
            "learning_patterns",
            "behavioral_patterns",
            "potential_biases",
            "provisional_hypotheses",
        ):
            for item in dom_prof.get(bucket) or []:
                slug = str(item.get("slug", ""))
                if slug:
                    index[f"domain:{dom_name}:{slug}"] = item
    return index


class PersonalCognitiveModelEngine:
    """Consolidates identity, personal knowledge, domain profiles, discovery, and PCI evidence into versioned PCM."""

    def __init__(
        self,
        db: DatabaseManager,
        profile_manager: ProfileManager,
        memory_manager: MemoryManager,
        ollama_service: OllamaService | None = None,
    ) -> None:
        self.db = db
        self.profile_manager = profile_manager
        self.memory_manager = memory_manager
        self.ollama = ollama_service
        self._slugify = BiasClassificationEngine.slugify
        self._dirty: bool = False

    def mark_dirty(self) -> None:
        """Signal that new evidence/feedback arrived and incremental PCM consolidation may run."""
        self._dirty = True

    @property
    def is_dirty(self) -> bool:
        return self._dirty

    async def get_status(self, *, worker_running: bool = False) -> PCMConsolidationStatusResponse:
        async with self.db.session() as session:
            total = (
                await session.execute(select(func.count(PersonalCognitiveModelVersionORM.id)))
            ).scalar_one()
            latest = (
                await session.execute(
                    select(PersonalCognitiveModelVersionORM)
                    .order_by(PersonalCognitiveModelVersionORM.version_number.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
        return PCMConsolidationStatusResponse(
            latest_version=latest.version_number if latest else 0,
            total_versions=int(total or 0),
            last_consolidated_at=latest.created_at.isoformat() if latest else None,
            consolidation_pending=self._dirty or latest is None,
            worker_running=worker_running,
            last_change_description=latest.change_description if latest else None,
        )

    async def get_current_model(self, *, auto_initialize: bool = True) -> PersonalCognitiveModelResponse | None:
        """Return latest consolidated PCM snapshot without calling live LLMs."""
        async with self.db.session() as session:
            latest = (
                await session.execute(
                    select(PersonalCognitiveModelVersionORM)
                    .order_by(PersonalCognitiveModelVersionORM.version_number.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
        if latest is not None:
            return self._orm_to_response(latest)
        if auto_initialize:
            return await self.consolidate(force=True, use_llm_summary=False, triggered_by="auto_init")
        return None

    async def list_versions(self, *, limit: int = 25) -> list[PCMVersionSummary]:
        async with self.db.session() as session:
            rows = (
                await session.execute(
                    select(PersonalCognitiveModelVersionORM)
                    .order_by(PersonalCognitiveModelVersionORM.version_number.desc())
                    .limit(max(1, min(limit, 100)))
                )
            ).scalars().all()
        return [
            PCMVersionSummary(
                version_id=r.id,
                version_number=r.version_number,
                previous_version_id=r.previous_version_id,
                model_hash=r.model_hash,
                summary=r.summary,
                change_description=r.change_description,
                consolidation_method=r.consolidation_method,
                confidence_score=round(float(r.confidence_score), 3),
                validation_metadata=_safe_json_loads(r.validation_metadata_json, {}),
                triggered_by=r.triggered_by,
                created_at=r.created_at.isoformat(),
            )
            for r in rows
        ]

    async def compare_versions(
        self,
        *,
        from_version: int | None = None,
        to_version: int | None = None,
    ) -> PCMVersionDiffResponse | None:
        """Compare any two PCM versions (defaults to comparing previous vs latest)."""
        async with self.db.session() as session:
            rows = (
                await session.execute(
                    select(PersonalCognitiveModelVersionORM).order_by(
                        PersonalCognitiveModelVersionORM.version_number.desc()
                    )
                )
            ).scalars().all()
        if not rows:
            return None
        by_num = {r.version_number: r for r in rows}
        target_to = to_version if to_version is not None else rows[0].version_number
        if from_version is None:
            nums = sorted(by_num.keys())
            idx = nums.index(target_to) if target_to in nums else len(nums) - 1
            target_from = nums[idx - 1] if idx > 0 else target_to
        else:
            target_from = from_version

        row_from = by_num.get(target_from)
        row_to = by_num.get(target_to)
        if row_from is None or row_to is None:
            return None

        dict_from = _safe_json_loads(row_from.structured_model_json, {})
        dict_to = _safe_json_loads(row_to.structured_model_json, {})
        idx_from = _extract_model_index(dict_from)
        idx_to = _extract_model_index(dict_to)

        added: list[str] = []
        removed: list[str] = []
        promoted: list[str] = []
        status_changes: list[str] = []
        conf_changes: list[str] = []

        for key, item_to in idx_to.items():
            label = f"{item_to.get('label', key)} ({item_to.get('domain', 'general')})"
            if key not in idx_from:
                added.append(label)
                continue
            item_from = idx_from[key]
            st_from = str(item_from.get("validation_status", ""))
            st_to = str(item_to.get("validation_status", ""))
            if st_from != st_to:
                status_changes.append(f"{label}: {st_from} -> {st_to}")
                if st_from == "tentative" and st_to in ("repeated", "user_confirmed"):
                    promoted.append(label)
            c_from = float(item_from.get("confidence", 0.0))
            c_to = float(item_to.get("confidence", 0.0))
            if abs(c_from - c_to) >= 0.01:
                conf_changes.append(f"{label}: {round(c_from * 100)}% -> {round(c_to * 100)}%")

        for key, item_from in idx_from.items():
            if key not in idx_to:
                removed.append(f"{item_from.get('label', key)} ({item_from.get('domain', 'general')})")

        ev_from = set(_safe_json_loads(row_from.evidence_refs_json, []))
        ev_to = set(_safe_json_loads(row_to.evidence_refs_json, []))
        new_ev = sorted(ev_to - ev_from)

        return PCMVersionDiffResponse(
            from_version=target_from,
            to_version=target_to,
            added_items=added,
            removed_items=removed,
            promoted_items=promoted,
            status_changes=status_changes,
            confidence_changes=conf_changes,
            new_evidence_refs=new_ev[:30],
            change_description=row_to.change_description,
        )

    async def consolidate(
        self,
        *,
        force: bool = False,
        use_llm_summary: bool = False,
        triggered_by: str = "manual",
    ) -> PersonalCognitiveModelResponse:
        """Consolidate eligible evidence into a structured, hierarchical, versioned PCM snapshot."""
        await self.profile_manager.ensure_seeded()
        await DomainConsolidationEngine(self.db).consolidate_all(record_version=False)

        domain_summaries = await self.memory_manager.get_domain_profiles()
        async with self.db.session() as session:
            profile_orm = await session.get(UserProfileORM, 1)
            assert profile_orm is not None

            know_rows = (
                await session.execute(
                    select(PersonalKnowledgeORM).order_by(PersonalKnowledgeORM.updated_at.desc())
                )
            ).scalars().all()
            obs_rows = (
                await session.execute(
                    select(ProfileObservationORM)
                    .options(selectinload(ProfileObservationORM.evidence_items))
                    .order_by(ProfileObservationORM.confidence.desc())
                )
            ).scalars().all()
            fb_rows = (
                await session.execute(
                    select(UserFeedbackORM).order_by(UserFeedbackORM.created_at.desc())
                )
            ).scalars().all()
            disc_sessions = (
                await session.execute(
                    select(CognitiveDiscoverySessionORM).where(
                        CognitiveDiscoverySessionORM.status == "completed"
                    )
                )
            ).scalars().all()

        # Index user feedback & discovery alternative interpretations per observation
        fb_by_obs: dict[str, list[str]] = {}
        for fb in fb_rows:
            if fb.observation_id and fb.comment:
                fb_by_obs.setdefault(fb.observation_id, []).append(fb.comment[:200])

        alts_by_slug: dict[str, list[str]] = {}
        for ds in disc_sessions:
            raw_hyps = _safe_json_loads(ds.hypotheses_json, [])
            if isinstance(raw_hyps, list):
                for h in raw_hyps:
                    if isinstance(h, dict) and h.get("slug"):
                        slug = str(h["slug"])
                        for alt in h.get("alternative_interpretations") or []:
                            if alt and str(alt) not in alts_by_slug.setdefault(slug, []):
                                alts_by_slug[slug].append(str(alt))

        rejected_excluded = sum(1 for o in obs_rows if o.status == "rejected") + sum(
            1 for k in know_rows if k.status == "rejected"
        )
        archived_excluded = sum(1 for o in obs_rows if o.status == "archived") + sum(
            1 for k in know_rows if k.status == "archived"
        )
        needs_review_count = sum(1 for o in obs_rows if o.status == "needs_review") + sum(
            1 for k in know_rows if k.status == "needs_review"
        )

        confirmed_identity = [
            _knowledge_orm_to_response(k)
            for k in know_rows
            if k.status in ("active", "user_confirmed")
            and (k.category == "identity" or k.scope == "global")
            and k.source_type in EXPLICIT_TRUSTED_SOURCES
        ]

        # Build Level 1 General vs Level 2 Domain items strictly excluding rejected/archived/needs_review
        active_obs = [
            o for o in obs_rows if o.status not in ("rejected", "archived", "needs_review")
        ]

        evidence_refs: list[str] = []
        general_buckets: dict[PCMDimensionName, dict[str, list[PCMFindingItem]]] = {
            dim: {"confirmed": [], "validated": [], "provisional": [], "contradictions": []}  # type: ignore[dict-item]
            for dim in ("reasoning", "decision_making", "problem_solving", "learning", "behavioral", "cognitive_bias")
        }
        domain_map: dict[str, PCMDomainCognitiveProfile] = {}
        for ds_prof in domain_summaries:
            domain_map[ds_prof.domain] = PCMDomainCognitiveProfile(
                domain=ds_prof.domain,
                display_name=ds_prof.display_name or ds_prof.domain.replace("_", " ").title(),
                parent_domain=ds_prof.parent_domain,
                confidence=ds_prof.confidence,
                validation_status=ds_prof.validation_status,
                knowledge_highlights=[
                    *ds_prof.professional_experience,
                    *ds_prof.practical_experience,
                    *ds_prof.theoretical_knowledge,
                    *ds_prof.learning_topics,
                ][:8],
                projects=ds_prof.projects[:5],
                decisions=ds_prof.decisions[:5],
                last_reviewed_at=ds_prof.last_reviewed_at,
            )

        for obs in active_obs:
            domains = _safe_domains(obs.domains_json)
            supp_evs = [e for e in (obs.evidence_items or []) if e.evidence_type in ("supporting", "seeded", "user_feedback")]
            non_seeded_supp = [e for e in supp_evs if e.evidence_type != "seeded"]
            contra_evs = [e for e in (obs.evidence_items or []) if e.evidence_type == "contradicting"]
            for e in obs.evidence_items or []:
                if e.id not in evidence_refs:
                    evidence_refs.append(e.id)

            distinct_sits = len(
                {e.conversation_id for e in non_seeded_supp if e.conversation_id}
                | {getattr(e, "discovery_session_id", None) for e in non_seeded_supp if getattr(e, "discovery_session_id", None)}
            )
            dim = classify_pcm_dimension(obs.category, obs.slug, obs.label, obs.description)
            base_finding = PCMFindingItem(
                id=obs.id,
                slug=obs.slug,
                category=obs.category,
                label=obs.label,
                description=obs.description,
                domain=domains[0] if domains else "general",
                domains=domains,
                validation_status=obs.status,
                user_confirmed=obs.status == "user_confirmed",
                confidence=round(float(obs.confidence), 3),
                supporting_count=int(obs.evidence_count or len(supp_evs)),
                contradicting_count=int(obs.contradiction_count or len(contra_evs)),
                independent_situations=max(1 if non_seeded_supp else 0, distinct_sits),
                supporting_evidence_ids=[e.id for e in supp_evs[:10]],
                contradicting_evidence_ids=[e.id for e in contra_evs[:10]],
                supporting_excerpts=[e.excerpt for e in supp_evs[:4] if e.excerpt],
                contradicting_excerpts=[e.excerpt for e in contra_evs[:4] if e.excerpt],
                alternative_interpretations=alts_by_slug.get(obs.slug, [])[:4],
                user_feedback_notes=fb_by_obs.get(obs.id, [])[:3],
                first_observed_at=obs.first_observed_at.isoformat(),
                last_observed_at=obs.last_observed_at.isoformat(),
                last_confirmed_at=(
                    obs.last_confirmed_at.isoformat()
                    if getattr(obs, "last_confirmed_at", None) is not None
                    else None
                ),
                temporal_state=getattr(obs, "temporal_state", "current") or "current",
                temporal_note=getattr(obs, "temporal_note", None),
                last_reviewed_at=obs.updated_at.isoformat(),
            )

            # Level 1 General Eligibility: must explicitly carry 'general' OR cross >= 2 distinct domains cleanly
            non_general_doms = [d for d in domains if d != "general"]
            general_eligible = (
                "general" in domains
                and (
                    obs.status in ("user_confirmed", "seeded_hypothesis")
                    or distinct_sits >= 2
                    or len(non_general_doms) >= 2
                    or obs.status == "tentative"
                )
            ) or len(non_general_doms) >= 2

            if general_eligible:
                # A seed alone MUST NEVER be promoted to validated_items; require user confirmation or >=2 genuine user evidence items
                if obs.status == "user_confirmed":
                    general_buckets[dim]["confirmed"].append(base_finding)
                elif obs.status == "repeated" and len(non_seeded_supp) >= 2 and len(non_seeded_supp) > len(contra_evs):
                    general_buckets[dim]["validated"].append(base_finding)
                else:
                    general_buckets[dim]["provisional"].append(base_finding)
                if contra_evs:
                    general_buckets[dim]["contradictions"].append(  # type: ignore[arg-type]
                        f"{obs.label}: {len(contra_evs)} contradicting signal(s) preserved alongside {len(supp_evs)} supporting."
                    )

            # Level 2 Domain-Specific Assignment: strictly scoped per domain
            for dom in non_general_doms:
                dom_prof = domain_map.setdefault(
                    dom,
                    PCMDomainCognitiveProfile(
                        domain=dom,
                        display_name=dom.replace("_", " ").title(),
                    ),
                )
                dom_finding = base_finding.model_copy(update={"domain": dom})
                if obs.status in ("tentative", "seeded_hypothesis"):
                    dom_prof.provisional_hypotheses.append(dom_finding)
                elif dim == "cognitive_bias":
                    dom_prof.potential_biases.append(dom_finding)
                elif dim == "decision_making":
                    dom_prof.decision_patterns.append(dom_finding)
                elif dim == "problem_solving":
                    dom_prof.problem_solving_patterns.append(dom_finding)
                elif dim == "learning":
                    dom_prof.learning_patterns.append(dom_finding)
                elif dim == "behavioral":
                    dom_prof.behavioral_patterns.append(dom_finding)
                else:
                    dom_prof.reasoning_patterns.append(dom_finding)
                if contra_evs:
                    dom_prof.uncertainties.append(
                        f"Conflicting evidence on '{obs.label}' in {dom} ({len(contra_evs)} counterexample(s))."
                    )

        # Build the 6 Level-1 Dimension sections with honest uncertainty reporting
        known_insufficiencies: list[str] = []
        overall_uncertainties: list[str] = []
        sections: dict[PCMDimensionName, PCMDimensionSection] = {}

        for dim, bucket in general_buckets.items():
            conf_items = bucket["confirmed"]
            val_items = bucket["validated"]
            prov_items = bucket["provisional"]
            contra_notes: list[str] = list(bucket["contradictions"])  # type: ignore[arg-type]
            uncerts: list[str] = []
            established_count = len(conf_items) + len(val_items)
            insufficient = established_count == 0
            if insufficient:
                msg = f"I do not have enough confirmed or multi-situation evidence yet to conclude patterns for {_DIMENSION_TITLES[dim]}."
                uncerts.append(msg)
                known_insufficiencies.append(msg)
            if prov_items:
                uncerts.append(
                    f"{len(prov_items)} tentative hypothesis/hypotheses await independent corroboration or user confirmation."
                )
            for c_note in contra_notes:
                overall_uncertainties.append(c_note)

            summary_txt = (
                f"{len(conf_items)} confirmed, {len(val_items)} evidence-backed, {len(prov_items)} provisional."
                if (established_count or prov_items)
                else "Insufficient independent evidence accumulated yet."
            )
            sections[dim] = PCMDimensionSection(
                dimension=dim,
                title=_DIMENSION_TITLES[dim],
                summary=summary_txt,
                confirmed_items=conf_items,
                validated_items=val_items,
                provisional_hypotheses=prov_items,
                contradictions=contra_notes,
                uncertainties=uncerts,
                insufficient_evidence=insufficient,
            )

        comm_style = _safe_json_loads(profile_orm.communication_style_json, {})
        if not isinstance(comm_style, dict):
            comm_style = {}
        comm_prefs = {
            "preferred_depth": profile_orm.preferred_depth,
            "technical_level": profile_orm.technical_level,
            "challenge_openness": profile_orm.challenge_openness,
            **{str(k): str(v) for k, v in comm_style.items()},
        }

        if needs_review_count > 0:
            overall_uncertainties.append(
                f"{needs_review_count} record(s) flagged 'needs_review' are excluded pending verification."
            )

        general_summary_text = (
            f"PCM covers {len(domain_map)} domain profile(s), "
            f"{sum(len(s.confirmed_items) for s in sections.values())} user-confirmed findings, "
            f"{sum(len(s.validated_items) for s in sections.values())} evidence-backed patterns, and "
            f"{sum(len(s.provisional_hypotheses) for s in sections.values())} provisional hypotheses."
        )

        # Optional LLM polish ONLY for readable overview summary (strictly failsafe & non-authoritative)
        if use_llm_summary and self.ollama is not None:
            try:
                llm_resp = await self.ollama.chat_step(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Summarize Srivan's Personal Cognitive Model in 2 factual sentences based ONLY on the JSON counts and confirmed findings below. "
                                "Return JSON: {\"summary\": \"...\"}. Never invent traits or overstate hypotheses."
                            ),
                        },
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "general_summary": general_summary_text,
                                    "domains": list(domain_map.keys()),
                                    "confirmed": [
                                        i.label for sec in sections.values() for i in sec.confirmed_items
                                    ][:8],
                                    "uncertainties": overall_uncertainties[:4],
                                }
                            ),
                        },
                    ],
                    tools=None,
                    temperature=0.1,
                    timeout_override=45.0,
                )
                parsed_sum = _parse_json_object(
                    str(llm_resp.get("message", {}).get("content", "") or "")
                )
                if parsed_sum and isinstance(parsed_sum.get("summary"), str) and len(parsed_sum["summary"].strip()) >= 15:
                    general_summary_text = parsed_sum["summary"].strip()[:600]
            except Exception as exc:
                logger.debug("PCM optional LLM summary skipped cleanly (%s)", type(exc).__name__)

        general_profile = PCMGeneralProfile(
            summary=general_summary_text,
            confirmed_identity=confirmed_identity,
            communication_preferences=comm_prefs,
            reasoning=sections["reasoning"],
            decision_making=sections["decision_making"],
            problem_solving=sections["problem_solving"],
            learning=sections["learning"],
            behavioral=sections["behavioral"],
            cognitive_biases=sections["cognitive_bias"],
            overall_uncertainties=overall_uncertainties,
            known_insufficiencies=known_insufficiencies,
        )

        # Deterministic aggregate confidence across established items
        all_confs = [
            i.confidence
            for sec in sections.values()
            for i in (*sec.confirmed_items, *sec.validated_items)
        ] + [d.confidence for d in domain_map.values() if d.confidence > 0]
        avg_conf = round(sum(all_confs) / len(all_confs), 3) if all_confs else 0.0

        val_metadata = {
            "confirmed_count": sum(len(s.confirmed_items) for s in sections.values()),
            "validated_count": sum(len(s.validated_items) for s in sections.values()),
            "provisional_count": sum(len(s.provisional_hypotheses) for s in sections.values()),
            "domain_count": len(domain_map),
            "rejected_excluded_count": rejected_excluded,
            "archived_excluded_count": archived_excluded,
            "needs_review_count": needs_review_count,
            "evidence_count": len(evidence_refs),
        }

        structured_dict = {
            "general_profile": general_profile.model_dump(),
            "domain_profiles": {k: v.model_dump() for k, v in sorted(domain_map.items())},
            "validation_metadata": val_metadata,
        }
        model_hash = _compute_pcm_hash(structured_dict)

        async with self.db.session() as session:
            latest = (
                await session.execute(
                    select(PersonalCognitiveModelVersionORM)
                    .order_by(PersonalCognitiveModelVersionORM.version_number.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()

            # Idempotency guard: avoid creating redundant PCM versions when nothing meaningful changed
            if latest is not None and latest.model_hash == model_hash and not force:
                self._dirty = False
                m_row = await session.get(LearningMetricsORM, 1)
                if m_row is None:
                    m_row = LearningMetricsORM(id=1, noop_consolidations=1, updated_at=utc_now())
                    session.add(m_row)
                else:
                    m_row.noop_consolidations = int(m_row.noop_consolidations or 0) + 1
                    m_row.updated_at = utc_now()
                return self._orm_to_response(latest)

            next_ver_num = (latest.version_number + 1) if latest else 1
            prev_id = latest.id if latest else None

            change_desc = f"Initialized Personal Cognitive Model v{next_ver_num}."
            if latest is not None:
                prev_dict = _safe_json_loads(latest.structured_model_json, {})
                prev_idx = _extract_model_index(prev_dict)
                cur_idx = _extract_model_index(structured_dict)
                added = [v["label"] for k, v in cur_idx.items() if k not in prev_idx]
                removed = [v["label"] for k, v in prev_idx.items() if k not in cur_idx]
                st_changed = [
                    f"{v['label']} ({prev_idx[k].get('validation_status')} -> {v.get('validation_status')})"
                    for k, v in cur_idx.items()
                    if k in prev_idx and prev_idx[k].get("validation_status") != v.get("validation_status")
                ]
                parts: list[str] = []
                if added:
                    parts.append(f"+{len(added)} finding(s)")
                if removed:
                    parts.append(f"-{len(removed)} removed/excluded")
                if st_changed:
                    parts.append(f"{len(st_changed)} status update(s)")
                change_desc = (
                    f"PCM v{next_ver_num}: " + ", ".join(parts)
                    if parts
                    else f"PCM v{next_ver_num} refreshed ({triggered_by})."
                )

            now = utc_now()
            new_row = PersonalCognitiveModelVersionORM(
                id=str(uuid.uuid4()),
                version_number=next_ver_num,
                previous_version_id=prev_id,
                model_hash=model_hash,
                summary=general_summary_text,
                structured_model_json=json.dumps(structured_dict),
                evidence_refs_json=json.dumps(sorted(evidence_refs)),
                change_description=change_desc,
                consolidation_method="pcm_v1",
                confidence_score=avg_conf,
                validation_metadata_json=json.dumps(val_metadata),
                triggered_by=triggered_by[:48],
                created_at=now,
            )
            session.add(new_row)

            # Sync summary on canonical UserProfileORM; record ProfileVersionORM only for genuine post-init evolutions
            prof_row = await session.get(UserProfileORM, 1)
            if prof_row is not None and next_ver_num > 1:
                prof_row.summary = general_summary_text
                prof_row.version += 1
                prof_row.updated_at = now
                session.add(
                    ProfileVersionORM(
                        id=str(uuid.uuid4()),
                        version_number=prof_row.version,
                        change_summary=change_desc,
                        changed_by="pcm_consolidator",
                        snapshot_json=json.dumps({"pcm_version": next_ver_num, **val_metadata}),
                        created_at=now,
                    )
                )

            m_row = await session.get(LearningMetricsORM, 1)
            if m_row is None:
                m_row = LearningMetricsORM(id=1, pcm_updates=1, updated_at=now)
                session.add(m_row)
            else:
                m_row.pcm_updates = int(m_row.pcm_updates or 0) + 1
                m_row.updated_at = now

        self._dirty = False
        async with self.db.session() as session:
            saved = await session.get(PersonalCognitiveModelVersionORM, new_row.id)
            assert saved is not None
            return self._orm_to_response(saved)

    async def get_reasoning_context(self, domain: str = "general") -> dict[str, Any]:
        """Clean retrieval interface for Part 08 Personalised Reasoning & Adaptive Communication."""
        pcm = await self.get_current_model(auto_initialize=True)
        assert pcm is not None
        norm_dom = self._slugify(domain or "general")
        dom_prof = pcm.domain_profiles.get(norm_dom)
        return {
            "pcm_version": pcm.version_number,
            "general_reasoning": [
                i.model_dump()
                for i in (
                    *pcm.general_profile.reasoning.confirmed_items,
                    *pcm.general_profile.reasoning.validated_items,
                )
            ],
            "communication_preferences": pcm.general_profile.communication_preferences,
            "domain_profile": dom_prof.model_dump() if dom_prof else None,
            "uncertainties": (
                [*pcm.general_profile.overall_uncertainties, *(dom_prof.uncertainties if dom_prof else [])]
            )[:8],
        }

    async def get_simulation_context(self, domain: str = "general") -> dict[str, Any]:
        """Clean retrieval interface for Part 09 Cognitive Twin decision simulation."""
        pcm = await self.get_current_model(auto_initialize=True)
        assert pcm is not None
        norm_dom = self._slugify(domain or "general")
        dom_prof = pcm.domain_profiles.get(norm_dom)
        return {
            "pcm_version": pcm.version_number,
            "decision_making_patterns": [
                i.model_dump()
                for i in (
                    *pcm.general_profile.decision_making.confirmed_items,
                    *pcm.general_profile.decision_making.validated_items,
                    *(dom_prof.decision_patterns if dom_prof else []),
                )
            ],
            "domain_reasoning": [i.model_dump() for i in (dom_prof.reasoning_patterns if dom_prof else [])],
            "historical_decisions": [d.model_dump() for d in (dom_prof.decisions if dom_prof else [])],
            "confidence": dom_prof.confidence if dom_prof else pcm.confidence_score,
            "uncertainties": dom_prof.uncertainties if dom_prof else pcm.general_profile.overall_uncertainties,
        }

    def _orm_to_response(self, row: PersonalCognitiveModelVersionORM) -> PersonalCognitiveModelResponse:
        structured = _safe_json_loads(row.structured_model_json, {})
        gp = PCMGeneralProfile.model_validate(structured["general_profile"])
        doms = {
            k: PCMDomainCognitiveProfile.model_validate(v)
            for k, v in (structured.get("domain_profiles") or {}).items()
        }
        return PersonalCognitiveModelResponse(
            version_id=row.id,
            version_number=row.version_number,
            previous_version_id=row.previous_version_id,
            model_hash=row.model_hash,
            consolidation_method=row.consolidation_method,
            confidence_score=round(float(row.confidence_score), 3),
            summary=row.summary,
            general_profile=gp,
            domain_profiles=doms,
            evidence_refs=_safe_json_loads(row.evidence_refs_json, []),
            validation_metadata=_safe_json_loads(row.validation_metadata_json, {}),
            change_description=row.change_description,
            triggered_by=row.triggered_by,
            created_at=row.created_at.isoformat(),
        )
