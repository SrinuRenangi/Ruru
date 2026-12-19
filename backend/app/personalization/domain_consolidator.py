"""Domain Consolidation Engine unifying knowledge, historical insights, observations, and evidence."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.db.database import DatabaseManager
from app.db.models import (
    ConversationInsightORM,
    DomainProfileORM,
    PersonalKnowledgeORM,
    ProfileObservationORM,
    ProfileVersionORM,
    UserProfileORM,
    utc_now,
)
from app.personalization.bias_classifier import BiasClassificationEngine
from app.personalization.domain_taxonomy import (
    CANONICAL_DOMAIN_SPECS,
    DOMAIN_SPEC_MAP,
    classify_proficiency_tier,
    detect_domain_from_specs,
    get_parent_domain,
)
from app.personalization.schemas import (
    EXPLICIT_TRUSTED_SOURCES,
    DomainConsolidationReportResponse,
)

_CONTRA_BEGINNER_RE = re.compile(
    r"\b(beginner|no experience|never (?:used|built|traded|worked)|don't know|completely new)\b",
    re.IGNORECASE,
)
_CONTRA_EXPERIENCED_RE = re.compile(
    r"\b(\d+\+?\s*years?\s+of|professional experience|senior|extensively|built production)\b",
    re.IGNORECASE,
)
_YEARS_NUM_RE = re.compile(r"\b(\d+)\+?\s*(?:years?|yrs?)\b", re.IGNORECASE)


def _norm_token_stem(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def detect_knowledge_contradiction(existing_content: str, new_content: str) -> str | None:
    """Detect direct polarity or numeric experience contradictions between two domain claims."""
    old_txt = (existing_content or "").strip()
    new_txt = (new_content or "").strip()
    if not old_txt or not new_txt:
        return None
    if (
        (_CONTRA_EXPERIENCED_RE.search(old_txt) and _CONTRA_BEGINNER_RE.search(new_txt))
        or (_CONTRA_BEGINNER_RE.search(old_txt) and _CONTRA_EXPERIENCED_RE.search(new_txt))
    ):
        return "Conflicting experience level reported across statements."
    old_years = _YEARS_NUM_RE.search(old_txt)
    new_years = _YEARS_NUM_RE.search(new_txt)
    if old_years and new_years:
        y1, y2 = int(old_years.group(1)), int(new_years.group(1))
        if abs(y1 - y2) >= 2:
            return f"Conflicting duration claims ({y1} vs {y2} years); flagged for review."
    return None


class DomainConsolidationEngine:
    """Consolidates domain knowledge, insights, and observations into hierarchy-aware DomainProfileORM rows."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self._slugify = BiasClassificationEngine.slugify

    async def ensure_canonical_domains(self) -> None:
        """Seed baseline hierarchy metadata into domain_profiles safely without overwriting active state."""
        async with self.db.session() as session:
            existing = {
                row.domain: row
                for row in (await session.execute(select(DomainProfileORM))).scalars().all()
            }
            now = utc_now()
            for spec in CANONICAL_DOMAIN_SPECS:
                if spec.domain in existing:
                    row = existing[spec.domain]
                    # Fill parent_domain / description if missing while preserving dynamic timestamps
                    if row.parent_domain is None and spec.parent_domain is not None:
                        row.parent_domain = spec.parent_domain
                    if not row.description:
                        row.description = spec.description
                    if row.related_subjects_json == "[]":
                        row.related_subjects_json = json.dumps(list(spec.related_subjects))
                    continue
                session.add(
                    DomainProfileORM(
                        domain=spec.domain,
                        display_name=spec.display_name,
                        parent_domain=spec.parent_domain,
                        description=spec.description,
                        related_subjects_json=json.dumps(list(spec.related_subjects)),
                        confidence=0.0,
                        validation_status="unknown",
                        is_dynamic=False,
                        created_at=now,
                        updated_at=now,
                    )
                )

    async def consolidate_all(self, *, record_version: bool = True) -> DomainConsolidationReportResponse:
        """Reconcile personal_knowledge, conversation_insights, and observations into domain profiles."""
        await self.ensure_canonical_domains()
        now = utc_now()

        domains_processed = 0
        dynamic_created = 0
        knowledge_updated = 0
        insights_linked = 0
        expertise_promotions = 0
        conflicts_flagged = 0
        profile_version: int | None = None

        async with self.db.session() as session:
            know_rows = (
                await session.execute(
                    select(PersonalKnowledgeORM)
                    .where(PersonalKnowledgeORM.status.notin_(("archived", "rejected")))
                    .order_by(PersonalKnowledgeORM.updated_at.desc())
                )
            ).scalars().all()

            insight_rows = (
                await session.execute(
                    select(ConversationInsightORM)
                    .where(ConversationInsightORM.source_role == "user")
                    .order_by(ConversationInsightORM.created_at.asc())
                )
            ).scalars().all()

            obs_rows = (
                await session.execute(
                    select(ProfileObservationORM)
                    .options(selectinload(ProfileObservationORM.evidence_items))
                    .where(
                        ProfileObservationORM.status.notin_(
                            ("rejected", "archived", "needs_review")
                        )
                    )
                )
            ).scalars().all()

            domain_rows: dict[str, DomainProfileORM] = {
                row.domain: row
                for row in (await session.execute(select(DomainProfileORM))).scalars().all()
            }

            # 1. Reconcile proficiency_tier & evidence-gated expertise on personal_knowledge
            # Group supporting insights per domain so multi-conversation project/experience usage can corroborate skill
            insights_by_domain: dict[str, list[ConversationInsightORM]] = {}
            for ins in insight_rows:
                dom = self._slugify(ins.domain or detect_domain_from_specs(f"{ins.title} {ins.summary}"))
                insights_by_domain.setdefault(dom, []).append(ins)

            for k in know_rows:
                if k.category == "identity" or k.status == "needs_review":
                    continue
                k_dom = self._slugify(k.domain or "general")
                # Check child domain promotion only if item fits specific canonical child strongly
                blob = f"{k.title} {k.value} {k.content}"
                matching_insights = [
                    ins
                    for ins in insights_by_domain.get(k_dom, [])
                    if _norm_token_stem(k.value) and _norm_token_stem(k.value) in _norm_token_stem(f"{ins.title} {ins.summary}")
                ]
                distinct_insight_convs = len({ins.conversation_id for ins in matching_insights})
                effective_ev = max(int(k.evidence_count or 1), 1 + distinct_insight_convs)

                recalc_explicit = (
                    None
                    if k.category in ("domain_expertise", "domain_experience")
                    else (k.proficiency_tier if k.proficiency_tier != "unknown" else None)
                )
                computed_tier = classify_proficiency_tier(
                    category=k.category,
                    text=blob,
                    source_type=k.source_type,
                    evidence_count=effective_ev,
                    explicit_tier=recalc_explicit,
                )

                # Promote to 'expertise' strictly when substantial multi-source evidence supports it
                old_tier = k.proficiency_tier
                if computed_tier != old_tier:
                    k.proficiency_tier = computed_tier
                    if computed_tier == "expertise" and old_tier != "expertise":
                        expertise_promotions += 1
                    knowledge_updated += 1

                if effective_ev > int(k.evidence_count or 1):
                    k.evidence_count = effective_ev
                    knowledge_updated += 1

                # Validation status reconciliation
                if int(k.contradiction_count or 0) > 0:
                    if k.validation_status != "conflicting":
                        k.validation_status = "conflicting"
                        conflicts_flagged += 1
                elif k.source_type in EXPLICIT_TRUSTED_SOURCES and k.status == "user_confirmed":
                    k.validation_status = "user_confirmed"
                elif effective_ev >= 2:
                    k.validation_status = "evidence_backed"

                k.last_reviewed_at = now

            # 2. Identify candidate domains (canonical + multi-evidence dynamic domains)
            signal_counts: dict[str, int] = {}
            for k in know_rows:
                if k.category == "identity" or k.status != "active" and k.status != "user_confirmed":
                    continue
                d = self._slugify(k.domain)
                if d and d != "general":
                    signal_counts[d] = signal_counts.get(d, 0) + 1
            for ins in insight_rows:
                d = self._slugify(ins.domain)
                if d and d != "general":
                    signal_counts[d] = signal_counts.get(d, 0) + 1
                    insights_linked += 1
            for obs in obs_rows:
                try:
                    doms = json.loads(obs.domains_json or "[]")
                except Exception:
                    doms = []
                for raw_d in doms:
                    d = self._slugify(str(raw_d))
                    if d and d != "general":
                        signal_counts[d] = signal_counts.get(d, 0) + 1

            # Create dynamic DomainProfileORM ONLY when >= 2 signals justify a coherent non-canonical domain
            for dom, count in signal_counts.items():
                if dom in domain_rows:
                    continue
                if count < 2:
                    continue
                inferred_parent = get_parent_domain(dom) or detect_domain_from_specs(
                    dom.replace("_", " ")
                )
                if inferred_parent in ("general", dom):
                    inferred_parent = None
                new_dom = DomainProfileORM(
                    domain=dom,
                    display_name=dom.replace("_", " ").title(),
                    parent_domain=inferred_parent,
                    description=f"Dynamically consolidated domain profile for {dom.replace('_', ' ')}.",
                    related_subjects_json="[]",
                    confidence=0.45,
                    validation_status="evidence_backed",
                    is_dynamic=True,
                    first_observed_at=now,
                    last_observed_at=now,
                    last_reviewed_at=now,
                    created_at=now,
                    updated_at=now,
                )
                session.add(new_dom)
                domain_rows[dom] = new_dom
                dynamic_created += 1

            # 3. Recompute domain-level aggregates, timestamps, confidence, and validation status
            changed_profiles = False
            for dom, drow in domain_rows.items():
                dom_know = [
                    k
                    for k in know_rows
                    if k.category != "identity"
                    and k.status in ("active", "user_confirmed")
                    and self._slugify(k.domain) == dom
                ]
                dom_ins = [
                    ins for ins in insight_rows if self._slugify(ins.domain) == dom
                ]
                dom_obs = [
                    o
                    for o in obs_rows
                    if dom in [self._slugify(str(x)) for x in json.loads(o.domains_json or "[]")]
                ]
                if not dom_know and not dom_ins and not dom_obs:
                    if drow.confidence != 0.0 or drow.validation_status != "unknown":
                        drow.confidence = 0.0
                        drow.validation_status = "unknown"
                    continue

                domains_processed += 1
                supp_convs: set[str] = set()
                contra_total = 0
                timestamps: list[datetime] = []
                subjects: list[str] = []

                spec = DOMAIN_SPEC_MAP.get(dom)
                if spec:
                    subjects.extend(spec.related_subjects)

                for k in dom_know:
                    if k.conversation_id:
                        supp_convs.add(k.conversation_id)
                    contra_total += int(k.contradiction_count or 0)
                    timestamps.extend([k.created_at, k.updated_at])
                    if k.value and len(k.value) <= 60 and k.value not in subjects:
                        subjects.append(k.value)

                for ins in dom_ins:
                    supp_convs.add(ins.conversation_id)
                    timestamps.append(ins.message_timestamp or ins.created_at)

                for o in dom_obs:
                    contra_total += int(o.contradiction_count or 0)
                    timestamps.extend([o.first_observed_at, o.last_observed_at])
                    for ev in (o.evidence_items or []):
                        if ev.conversation_id:
                            supp_convs.add(ev.conversation_id)

                confirmed_count = sum(
                    1
                    for k in dom_know
                    if k.source_type in EXPLICIT_TRUSTED_SOURCES
                ) + sum(1 for o in dom_obs if o.status in ("user_confirmed", "repeated"))

                # Bounded confidence calculation: requires distinct evidence & attenuates on contradictions
                raw_conf = min(
                    0.96,
                    0.28
                    + 0.14 * min(4, len(supp_convs) or 1)
                    + 0.08 * min(4, len(dom_know) + len(dom_ins))
                    + 0.06 * min(3, confirmed_count)
                    - 0.12 * min(3, contra_total),
                )
                new_conf = round(max(0.15, raw_conf), 3)

                if contra_total > 0 and any(k.validation_status == "conflicting" for k in dom_know):
                    new_vstatus = "conflicting"
                elif confirmed_count >= 1:
                    new_vstatus = "user_confirmed"
                elif (len(dom_know) + len(dom_ins)) >= 2 or len(supp_convs) >= 2:
                    new_vstatus = "evidence_backed"
                else:
                    new_vstatus = "tentative"

                min_ts = min(timestamps) if timestamps else now
                max_ts = max(timestamps) if timestamps else now

                if (
                    abs(float(drow.confidence) - new_conf) > 0.005
                    or drow.validation_status != new_vstatus
                ):
                    changed_profiles = True

                drow.confidence = new_conf
                drow.validation_status = new_vstatus
                drow.related_subjects_json = json.dumps(subjects[:12])
                drow.first_observed_at = min_ts
                drow.last_observed_at = max_ts
                drow.last_reviewed_at = now
                drow.updated_at = now

            profile = await session.get(UserProfileORM, 1)
            if profile is not None and record_version and (
                changed_profiles or dynamic_created > 0 or expertise_promotions > 0 or knowledge_updated > 0
            ):
                profile.version += 1
                profile.updated_at = now
                profile_version = profile.version
                session.add(
                    ProfileVersionORM(
                        id=str(uuid.uuid4()),
                        version_number=profile.version,
                        change_summary=(
                            f"Domain consolidation: updated {domains_processed} domains "
                            f"({dynamic_created} dynamic, {expertise_promotions} expertise promotions, "
                            f"{conflicts_flagged} conflicts flagged)."
                        ),
                        changed_by="domain_consolidator",
                        snapshot_json=json.dumps(
                            {
                                "version": profile.version,
                                "domains_processed": domains_processed,
                                "dynamic_domains_created": dynamic_created,
                                "expertise_promotions": expertise_promotions,
                                "conflicts_flagged": conflicts_flagged,
                            }
                        ),
                        created_at=now,
                    )
                )
            elif profile is not None:
                profile_version = profile.version

        return DomainConsolidationReportResponse(
            domains_processed=domains_processed,
            dynamic_domains_created=dynamic_created,
            knowledge_items_consolidated=knowledge_updated,
            insights_linked=insights_linked,
            duplicates_skipped=0,
            conflicts_flagged=conflicts_flagged,
            expertise_promotions=expertise_promotions,
            profile_version=profile_version,
        )
