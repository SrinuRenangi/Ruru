"""Three-layer Memory Manager separating Conversation, Global/Domain Knowledge, and Cognitive Profile memory."""

from __future__ import annotations

import json
import re
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.orm import selectinload

from app.core.identity import get_configured_identity
from app.db.database import DatabaseManager
from app.db.models import (
    ConversationInsightORM,
    ConversationORM,
    DomainProfileORM,
    MessageORM,
    PersonalKnowledgeORM,
    ProfileEvidenceORM,
    ProfileObservationORM,
    UserProfileORM,
)
from app.db.repository import ConversationRepository
from app.personalization.bias_classifier import BiasClassificationEngine
from app.personalization.domain_consolidator import DomainConsolidationEngine
from app.personalization.domain_taxonomy import (
    DEFAULT_PROFILE_DOMAINS,
    DOMAIN_SPEC_MAP,
    get_child_domains,
)
from app.personalization.profile_manager import (
    _knowledge_orm_to_response,
    _observation_orm_to_response,
)
from app.personalization.schemas import (
    BIAS_CATEGORIES,
    EXPLICIT_TRUSTED_SOURCES,
    ConversationInsightResponse,
    DomainProfileSummaryResponse,
    HistoricalSearchHitResponse,
    HistoricalSearchResponse,
)

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{3,}")
_HISTORY_STOPWORDS: frozenset[str] = frozenset(
    {
        "what",
        "when",
        "where",
        "which",
        "about",
        "have",
        "this",
        "that",
        "with",
        "from",
        "your",
        "mine",
        "earlier",
        "before",
        "previous",
        "conversation",
        "remember",
        "tell",
        "ruru",
        "srivan",
    }
)

SUPPORTED_DOMAINS: tuple[str, ...] = DEFAULT_PROFILE_DOMAINS


def _insight_orm_to_response(ins: ConversationInsightORM) -> ConversationInsightResponse:
    ts = ins.message_timestamp or ins.created_at
    return ConversationInsightResponse(
        id=ins.id,
        conversation_id=ins.conversation_id,
        message_id=ins.message_id,
        source_role=ins.source_role or "user",
        insight_type=ins.insight_type,
        domain=ins.domain,
        title=ins.title,
        summary=ins.summary,
        source_excerpt="",
        extraction_method=ins.extraction_method,
        confidence=round(float(ins.confidence), 3),
        status="active",
        created_at=ts.isoformat(),
        updated_at=ins.created_at.isoformat(),
    )


def _safe_domains(raw: str | None) -> list[str]:
    if not raw:
        return ["general"]
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list) and parsed:
            return [BiasClassificationEngine.slugify(str(d)) for d in parsed]
    except Exception:
        pass
    return ["general"]


class MemoryManager:
    """Provides isolated read helpers across Conversation, Global/Domain Personal Knowledge, and Cognitive Profile."""

    def __init__(
        self,
        db: DatabaseManager,
        conversation_repo: ConversationRepository | None = None,
    ) -> None:
        self.db = db
        self.conversation_repo = conversation_repo or ConversationRepository(db)
        self._slugify = BiasClassificationEngine.slugify

    async def get_conversation_memory(
        self,
        conversation_id: str,
        *,
        limit: int = 12,
    ) -> list[dict[str, str]]:
        """Layer 1: Retrieve bounded message history scoped strictly to one conversation."""
        history = await self.conversation_repo.get_completed_history_messages(
            conversation_id, limit=limit
        )
        return [{"role": item.role, "content": item.content} for item in history]

    async def get_confirmed_user_name(self) -> str:
        """Retrieve confirmed user.name from SQLite or fall back to configured default user."""
        fallback = get_configured_identity().user_name
        try:
            async with self.db.session() as session:
                row = (
                    await session.execute(
                        select(PersonalKnowledgeORM)
                        .where(PersonalKnowledgeORM.key == "user.name")
                        .where(PersonalKnowledgeORM.status.in_(("active", "user_confirmed")))
                    )
                ).scalar_one_or_none()
                if row is not None:
                    val = (row.value or "").strip()
                    if val:
                        return val
        except Exception:
            pass
        return fallback

    async def get_global_identity_memory(self, *, limit: int = 12) -> list[dict[str, Any]]:
        """Layer 2A: Retrieve global identity & cross-conversation user facts regardless of domain."""
        async with self.db.session() as session:
            rows = (
                await session.execute(
                    select(PersonalKnowledgeORM)
                    .where(PersonalKnowledgeORM.status.in_(("active", "user_confirmed")))
                    .order_by(PersonalKnowledgeORM.updated_at.desc())
                )
            ).scalars().all()

        selected: list[tuple[int, PersonalKnowledgeORM]] = []
        for row in rows:
            if row.category == "identity" or row.scope == "global":
                trust_rank = 2 if row.source_type in EXPLICIT_TRUSTED_SOURCES else 1
                cat_rank = 2 if row.category == "identity" else 1
                selected.append((trust_rank * 10 + cat_rank, row))

        selected.sort(key=lambda pair: (pair[0], pair[1].confidence), reverse=True)
        return [
            {
                "id": row.id,
                "key": row.key,
                "category": row.category,
                "domain": row.domain,
                "title": row.title,
                "value": row.value or row.content,
                "content": row.content,
                "source_type": row.source_type,
                "scope": row.scope,
                "status": row.status,
                "confidence": round(float(row.confidence), 3),
            }
            for _, row in selected[:limit]
        ]

    async def get_personal_knowledge(
        self,
        *,
        domain: str = "general",
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Layer 2B: Retrieve domain-scoped personal knowledge strictly matching active domain."""
        norm_domain = self._slugify(domain or "general")
        async with self.db.session() as session:
            rows = (
                await session.execute(
                    select(PersonalKnowledgeORM)
                    .where(PersonalKnowledgeORM.status.in_(("active", "user_confirmed")))
                    .order_by(PersonalKnowledgeORM.confidence.desc(), PersonalKnowledgeORM.updated_at.desc())
                )
            ).scalars().all()

        relevant: list[tuple[int, PersonalKnowledgeORM]] = []
        for row in rows:
            # Global identity is handled separately so domain slots aren't crowded out or leaked
            if row.category == "identity":
                continue
            if row.domain == norm_domain:
                trust_bonus = 2 if row.source_type in EXPLICIT_TRUSTED_SOURCES else 0
                relevant.append((10 + trust_bonus, row))
            elif norm_domain == "general" and row.scope == "global":
                relevant.append((5, row))

        relevant.sort(key=lambda pair: (pair[0], pair[1].confidence), reverse=True)
        return [
            {
                "id": row.id,
                "key": row.key,
                "category": row.category,
                "domain": row.domain,
                "title": row.title,
                "value": row.value or row.content,
                "content": row.content,
                "source_type": row.source_type,
                "scope": row.scope,
                "status": row.status,
                "proficiency_tier": getattr(row, "proficiency_tier", "unknown") or "unknown",
                "validation_status": getattr(row, "validation_status", "unverified") or "unverified",
                "evidence_count": int(getattr(row, "evidence_count", 1) or 1),
                "confidence": round(float(row.confidence), 3),
            }
            for _, row in relevant[:limit]
        ]

    async def get_cognitive_profile_context(
        self,
        *,
        domain: str = "general",
        max_observations: int = 6,
    ) -> dict[str, Any]:
        """Layer 3: Retrieve profile preferences and domain-relevant active cognitive/behavioral patterns."""
        norm_domain = self._slugify(domain or "general")
        async with self.db.session() as session:
            profile = await session.get(UserProfileORM, 1)
            obs_rows = (
                await session.execute(
                    select(ProfileObservationORM)
                    .where(
                        ProfileObservationORM.status.notin_(
                            ("rejected", "archived", "needs_review")
                        )
                    )
                    .order_by(
                        ProfileObservationORM.confidence.desc(),
                        ProfileObservationORM.evidence_count.desc(),
                    )
                )
            ).scalars().all()

        scored: list[tuple[float, dict[str, Any]]] = []
        for obs in obs_rows:
            domains = _safe_domains(obs.domains_json)
            domain_exact = norm_domain in domains
            # Only general communication/learning/reasoning styles apply across domains;
            # domain-specific biases or domain experience stay scoped strictly to their domain.
            is_general_style = (
                "general" in domains
                and obs.category not in BIAS_CATEGORIES
                and obs.category not in ("domain_experience", "domain_expertise", "domain_preference")
            )
            if not (domain_exact or is_general_style):
                continue

            status_weight = {
                "user_confirmed": 1.35,
                "repeated": 1.15,
                "seeded_hypothesis": 0.95,
                "tentative": 0.65,
            }.get(obs.status, 0.5)
            domain_boost = 0.45 if domain_exact else 0.0
            score = float(obs.confidence) * status_weight + domain_boost

            scored.append(
                (
                    score,
                    {
                        "id": obs.id,
                        "slug": obs.slug,
                        "category": obs.category,
                        "label": obs.label,
                        "description": obs.description,
                        "domains": domains,
                        "confidence": round(float(obs.confidence), 3),
                        "status": obs.status,
                        "is_bias": obs.category in BIAS_CATEGORIES,
                        "contradiction_count": obs.contradiction_count,
                    },
                )
            )

        scored.sort(key=lambda pair: pair[0], reverse=True)
        selected = [item for _, item in scored[:max_observations]]

        return {
            "version": profile.version if profile else 1,
            "preferred_depth": profile.preferred_depth if profile else "balanced",
            "technical_level": profile.technical_level if profile else "advanced",
            "challenge_openness": profile.challenge_openness if profile else "high",
            "observations": selected,
        }

    async def get_domain_profile(self, domain: str) -> DomainProfileSummaryResponse | None:
        """Retrieve a single enriched domain profile by domain ID/slug."""
        norm = self._slugify(domain)
        all_profiles = await self.get_domain_profiles()
        for prof in all_profiles:
            if prof.domain == norm:
                return prof
        return None

    async def get_domain_profiles(self) -> list[DomainProfileSummaryResponse]:
        """Build isolated hierarchy-aware domain profiles with proficiency tiers, projects, and evidence."""
        await DomainConsolidationEngine(self.db).ensure_canonical_domains()
        async with self.db.session() as session:
            dom_meta_rows = (
                await session.execute(select(DomainProfileORM))
            ).scalars().all()
            know_rows = (
                await session.execute(
                    select(PersonalKnowledgeORM)
                    .where(PersonalKnowledgeORM.status.in_(("active", "user_confirmed")))
                    .order_by(PersonalKnowledgeORM.updated_at.desc())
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
                    .order_by(ProfileObservationORM.confidence.desc())
                )
            ).scalars().all()
            insight_rows = (
                await session.execute(
                    select(ConversationInsightORM)
                    .where(ConversationInsightORM.source_role == "user")
                    .order_by(ConversationInsightORM.created_at.desc())
                )
            ).scalars().all()

        meta_map: dict[str, DomainProfileORM] = {row.domain: row for row in dom_meta_rows}
        known_parents: dict[str, str | None] = {
            row.domain: row.parent_domain for row in dom_meta_rows
        }

        seen_domains: list[str] = list(SUPPORTED_DOMAINS)
        for d in meta_map:
            if d not in seen_domains and d != "general":
                seen_domains.append(d)
        for k in know_rows:
            d = self._slugify(k.domain)
            if d not in seen_domains and d != "general":
                seen_domains.append(d)
        for ins in insight_rows:
            d = self._slugify(ins.domain)
            if d not in seen_domains and d != "general":
                seen_domains.append(d)
        for o in obs_rows:
            for d in _safe_domains(o.domains_json):
                if d not in seen_domains and d != "general":
                    seen_domains.append(d)

        summaries: list[DomainProfileSummaryResponse] = []
        for dom in seen_domains:
            dom_know = [k for k in know_rows if self._slugify(k.domain) == dom and k.category != "identity"]
            dom_obs = [o for o in obs_rows if dom in _safe_domains(o.domains_json)]
            dom_ins = [ins for ins in insight_rows if self._slugify(ins.domain) == dom]
            if not dom_know and not dom_obs and not dom_ins:
                continue

            meta = meta_map.get(dom)
            spec = DOMAIN_SPEC_MAP.get(dom)
            related_subjects: list[str] = []
            if meta is not None and meta.related_subjects_json:
                try:
                    parsed_subj = json.loads(meta.related_subjects_json)
                    if isinstance(parsed_subj, list):
                        related_subjects = [str(x) for x in parsed_subj]
                except Exception:
                    related_subjects = []
            elif spec is not None:
                related_subjects = list(spec.related_subjects)

            interests = [
                _knowledge_orm_to_response(k)
                for k in dom_know
                if k.category == "domain_interest" or getattr(k, "proficiency_tier", "") == "interest"
            ]
            learning_topics = [
                _knowledge_orm_to_response(k)
                for k in dom_know
                if k.category == "domain_learning" or getattr(k, "proficiency_tier", "") == "learning"
            ]
            theoretical_know = [
                _knowledge_orm_to_response(k)
                for k in dom_know
                if getattr(k, "proficiency_tier", "") == "theoretical_knowledge"
            ]
            practical_exp = [
                _knowledge_orm_to_response(k)
                for k in dom_know
                if getattr(k, "proficiency_tier", "") == "practical_experience"
            ]
            professional_exp = [
                _knowledge_orm_to_response(k)
                for k in dom_know
                if getattr(k, "proficiency_tier", "") == "professional_experience"
            ]
            skills = [
                _knowledge_orm_to_response(k)
                for k in dom_know
                if k.category == "domain_expertise"
            ]

            experience = [_knowledge_orm_to_response(k) for k in dom_know if k.category == "domain_experience"]
            expertise = [
                _knowledge_orm_to_response(k)
                for k in dom_know
                if k.category == "domain_expertise" or getattr(k, "proficiency_tier", "") == "expertise"
            ]
            preferences = [
                _knowledge_orm_to_response(k)
                for k in dom_know
                if k.category in ("domain_preference", "communication_preference", "learning_preference")
            ]
            other_know = [
                _knowledge_orm_to_response(k)
                for k in dom_know
                if k.category not in (
                    "domain_experience",
                    "domain_expertise",
                    "domain_preference",
                    "communication_preference",
                    "learning_preference",
                    "domain_interest",
                    "domain_learning",
                )
            ]

            projects = [_insight_orm_to_response(i) for i in dom_ins if i.insight_type == "project"]
            goals = [_insight_orm_to_response(i) for i in dom_ins if i.insight_type == "goal"]
            decisions = [_insight_orm_to_response(i) for i in dom_ins if i.insight_type == "decision"]

            behavioral = [
                _observation_orm_to_response(o)
                for o in dom_obs
                if o.category in ("behavioral_pattern", "behavioural_pattern", "risk_tendency", "domain_tendency")
            ]
            reasoning = [
                _observation_orm_to_response(o)
                for o in dom_obs
                if o.category in ("reasoning_pattern", "learning_preference", "communication_preference", "domain_experience", "domain_expertise", "domain_preference")
            ]
            biases = [
                _observation_orm_to_response(o)
                for o in dom_obs
                if o.category in BIAS_CATEGORIES
            ]

            supp_ev_count = sum(int(getattr(k, "evidence_count", 1) or 1) for k in dom_know) + len(dom_ins) + sum(
                int(o.evidence_count or 0) for o in dom_obs
            )
            contra_ev_count = sum(int(getattr(k, "contradiction_count", 0) or 0) for k in dom_know) + sum(
                int(o.contradiction_count or 0) for o in dom_obs
            )
            computed_conf = round(
                float(meta.confidence)
                if meta is not None and float(meta.confidence) > 0.0
                else min(0.85, 0.3 + 0.1 * (len(dom_know) + len(dom_ins) + len(dom_obs))),
                3,
            )

            summaries.append(
                DomainProfileSummaryResponse(
                    domain=dom,
                    display_name=(meta.display_name if meta else dom.replace("_", " ").title()),
                    parent_domain=(meta.parent_domain if meta else (spec.parent_domain if spec else None)),
                    child_domains=get_child_domains(dom, known_parents),
                    description=(meta.description if meta else (spec.description if spec else "")),
                    related_subjects=related_subjects,
                    confidence=computed_conf,
                    validation_status=(meta.validation_status if meta and meta.validation_status != "unknown" else ("evidence_backed" if supp_ev_count >= 2 else "tentative")),
                    is_dynamic=bool(meta.is_dynamic) if meta else (spec is None),
                    first_observed_at=(meta.first_observed_at.isoformat() if meta and meta.first_observed_at else None),
                    last_observed_at=(meta.last_observed_at.isoformat() if meta and meta.last_observed_at else None),
                    last_reviewed_at=(meta.last_reviewed_at.isoformat() if meta and meta.last_reviewed_at else None),
                    supporting_evidence_count=supp_ev_count,
                    contradictory_evidence_count=contra_ev_count,
                    interests=interests,
                    learning_topics=learning_topics,
                    theoretical_knowledge=theoretical_know,
                    skills=skills,
                    practical_experience=practical_exp,
                    professional_experience=professional_exp,
                    experience=experience,
                    expertise=expertise,
                    preferences=preferences,
                    knowledge=other_know,
                    projects=projects,
                    goals=goals,
                    decisions=decisions,
                    behavioral_patterns=behavioral,
                    reasoning_patterns=reasoning,
                    potential_biases=biases,
                )
            )

        return summaries

    async def search_historical_memories(
        self,
        query: str,
        *,
        domain: str | None = None,
        limit: int = 8,
        exclude_conversation_id: str | None = None,
    ) -> HistoricalSearchResponse:
        """Search historical insights, FTS messages, and observation evidence preserving full provenance."""
        clean_q = (query or "").strip()
        if not clean_q:
            return HistoricalSearchResponse(query="", domain=domain, total=0, hits=[])

        tokens = [
            t.lower()
            for t in _FTS_TOKEN_RE.findall(clean_q)
            if t.lower() not in _HISTORY_STOPWORDS
        ]
        if not tokens:
            tokens = [t.lower() for t in _FTS_TOKEN_RE.findall(clean_q)][:4]

        norm_domain = self._slugify(domain) if domain else None
        safe_limit = max(1, min(limit, 30))
        hits: list[HistoricalSearchHitResponse] = []
        seen_keys: set[str] = set()

        async with self.db.session() as session:
            # Build conversation title lookup
            conv_titles = {
                row[0]: row[1]
                for row in (
                    await session.execute(select(ConversationORM.id, ConversationORM.title))
                ).all()
            }

            # 1. Structured user-origin insights
            insight_stmt = select(ConversationInsightORM).order_by(
                ConversationInsightORM.confidence.desc(),
                ConversationInsightORM.created_at.desc(),
            )
            if norm_domain and norm_domain != "general":
                insight_stmt = insight_stmt.where(
                    ConversationInsightORM.domain.in_((norm_domain, "general"))
                )
            insight_rows = (await session.execute(insight_stmt.limit(120))).scalars().all()
            for ins in insight_rows:
                if exclude_conversation_id and ins.conversation_id == exclude_conversation_id:
                    continue
                blob = f"{ins.title} {ins.summary} {ins.domain}".lower()
                matched = sum(1 for t in tokens if t in blob)
                if matched == 0 and clean_q.lower() not in blob:
                    continue
                dedup_k = f"insight:{ins.message_id or ins.id}:{ins.insight_type}"
                if dedup_k in seen_keys:
                    continue
                seen_keys.add(dedup_k)
                score = float(matched) * 2.0 + float(ins.confidence) + (1.0 if ins.source_role == "user" else 0.0)
                ts = ins.message_timestamp or ins.created_at
                hits.append(
                    HistoricalSearchHitResponse(
                        kind="insight",
                        conversation_id=ins.conversation_id,
                        conversation_title=conv_titles.get(ins.conversation_id),
                        message_id=ins.message_id,
                        insight_id=ins.id,
                        source_role=ins.source_role or "user",
                        domain=ins.domain,
                        title=ins.title,
                        snippet=ins.summary[:360],
                        timestamp=ts.isoformat(),
                        score=round(score, 3),
                    )
                )

            # 2. Historical message full-text search via SQLite FTS5 (parameterized LIKE fallback)
            fts_terms = " OR ".join(f'"{t}"' for t in tokens[:6]) if tokens else ""
            msg_rows: list[tuple[str, str, str, str, Any]] = []
            used_fts = False
            if fts_terms:
                try:
                    fts_sql = text(
                        "SELECT m.id, m.conversation_id, m.role, m.content, m.created_at "
                        "FROM messages_fts f "
                        "JOIN messages m ON m.id = f.message_id "
                        "JOIN conversations c ON c.id = m.conversation_id "
                        "WHERE messages_fts MATCH :q AND c.is_archived = 0 "
                        "ORDER BY bm25(messages_fts), m.created_at DESC "
                        "LIMIT :lim"
                    )
                    rows = (
                        await session.execute(fts_sql, {"q": fts_terms, "lim": safe_limit * 3})
                    ).all()
                    msg_rows = [(r[0], r[1], r[2], r[3], r[4]) for r in rows]
                    used_fts = True
                except Exception:
                    used_fts = False

            if not used_fts and tokens:
                like_term = f"%{tokens[0]}%"
                like_stmt = (
                    select(
                        MessageORM.id,
                        MessageORM.conversation_id,
                        MessageORM.role,
                        MessageORM.content,
                        MessageORM.created_at,
                    )
                    .join(ConversationORM, ConversationORM.id == MessageORM.conversation_id)
                    .where(ConversationORM.is_archived.is_(False))
                    .where(MessageORM.content.ilike(like_term))
                    .order_by(MessageORM.created_at.desc())
                    .limit(safe_limit * 3)
                )
                msg_rows = [tuple(r) for r in (await session.execute(like_stmt)).all()]

            for msg_id, conv_id, role, content, created_at in msg_rows:
                if exclude_conversation_id and conv_id == exclude_conversation_id:
                    continue
                if f"msg:{msg_id}" in seen_keys:
                    continue
                seen_keys.add(f"msg:{msg_id}")
                lower_content = (content or "").lower()
                matched = sum(1 for t in tokens if t in lower_content)
                role_weight = 1.4 if role == "user" else 0.7
                ts_str = created_at.isoformat() if hasattr(created_at, "isoformat") else str(created_at)
                hits.append(
                    HistoricalSearchHitResponse(
                        kind="message",
                        conversation_id=conv_id,
                        conversation_title=conv_titles.get(conv_id),
                        message_id=msg_id,
                        source_role=role,
                        domain=norm_domain or "general",
                        title=f"{role.title()} turn in {conv_titles.get(conv_id) or 'conversation'}",
                        snippet=(content or "").strip()[:360],
                        timestamp=ts_str,
                        score=round(float(max(1, matched)) * role_weight, 3),
                    )
                )

            # 3. Supporting observation evidence provenance
            ev_rows = (
                await session.execute(
                    select(ProfileEvidenceORM, ProfileObservationORM)
                    .join(
                        ProfileObservationORM,
                        ProfileObservationORM.id == ProfileEvidenceORM.observation_id,
                    )
                    .where(
                        ProfileObservationORM.status.notin_(
                            ("rejected", "archived", "needs_review")
                        )
                    )
                    .order_by(ProfileEvidenceORM.created_at.desc())
                    .limit(100)
                )
            ).all()
            for ev, obs in ev_rows:
                if exclude_conversation_id and ev.conversation_id == exclude_conversation_id:
                    continue
                blob = f"{obs.label} {obs.description} {ev.excerpt} {ev.rationale}".lower()
                matched = sum(1 for t in tokens if t in blob)
                if matched == 0:
                    continue
                dedup_ev = f"obs:{obs.id}:{ev.message_id or ev.id}"
                if dedup_ev in seen_keys:
                    continue
                seen_keys.add(dedup_ev)
                hits.append(
                    HistoricalSearchHitResponse(
                        kind="observation_evidence",
                        conversation_id=ev.conversation_id or "",
                        conversation_title=(
                            conv_titles.get(ev.conversation_id) if ev.conversation_id else "Cognitive Profile"
                        ),
                        message_id=ev.message_id,
                        observation_id=obs.id,
                        source_role=getattr(ev, "source_role", "user") or "user",
                        domain=ev.domain,
                        title=obs.label,
                        snippet=ev.excerpt[:300],
                        timestamp=ev.created_at.isoformat(),
                        score=round(float(matched) * 1.2 + float(obs.confidence), 3),
                    )
                )

        hits.sort(key=lambda h: h.score, reverse=True)
        selected = hits[:safe_limit]
        return HistoricalSearchResponse(
            query=clean_q,
            domain=norm_domain,
            total=len(selected),
            hits=selected,
        )
