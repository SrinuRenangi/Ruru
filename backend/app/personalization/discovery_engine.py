"""Guided Cognitive Discovery Engine integrated with PCI, domain profiles, and orchestrator."""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.personalization.pcm_consolidator import PersonalCognitiveModelEngine

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.db.database import DatabaseManager
from app.db.models import (
    CognitiveDiscoverySessionORM,
    CognitiveDiscoveryTurnORM,
    ProfileEvidenceORM,
    ProfileObservationORM,
    UserProfileORM,
    utc_now,
)
from app.personalization.bias_classifier import BiasClassificationEngine
from app.personalization.domain_taxonomy import detect_domain_from_specs
from app.personalization.memory_manager import MemoryManager
from app.personalization.pattern_extractor import _parse_json_object
from app.personalization.profile_manager import (
    ProfileManager,
    _observation_orm_to_response,
    _safe_json_loads,
)
from app.personalization.schemas import (
    BIAS_CATEGORIES,
    CandidateObservation,
    DiscoveryAnswerRequest,
    DiscoveryHypothesisState,
    DiscoverySessionResponse,
    DiscoveryStartRequest,
    DiscoverySummaryResponse,
    DiscoveryTurnResponse,
    DiscoveryValidateRequest,
    ObservationResponse,
)
from app.services.ollama_service import OllamaService

logger = logging.getLogger(__name__)

# Explicit user discovery-session requests (kept distinct from ordinary informational questions)
_DISCOVERY_TRIGGER_RE = re.compile(
    r"(?:"
    r"(?:help me |want to |let'?s |can you )?(?:identify|discover|analyse|analyze|investigate|understand|assess|explore)\s+"
    r"(?:my |how i )?(?:cognitive bias(?:es)?|decision[- ]making patterns?|thinking patterns?|risk[- ]taking|"
    r"problem[- ]solving patterns?|approach (?:to )?[a-z ]+decisions?|mindset|blind ?spots?)|"
    r"ask me questions to (?:understand|see|learn|explore) how i (?:think|decide|reason)|"
    r"(?:start|begin|run)\s+(?:a\s+)?(?:guided\s+)?(?:cognitive\s+)?discovery"
    r")",
    re.IGNORECASE,
)

_INFORMATIONAL_ONLY_RE = re.compile(
    r"^\s*(?:what (?:is|are)|define|explain|meaning of|give examples of|tell me about)\s+",
    re.IGNORECASE,
)

_CONTROL_PAUSE_RE = re.compile(
    r"^\s*(?:pause|stop for now|take a break|hold on)\b.*(?:discovery|assessment|session)?",
    re.IGNORECASE,
)
_CONTROL_RESUME_RE = re.compile(
    r"^\s*(?:resume|continue)\s+(?:my\s+)?(?:cognitive\s+)?(?:discovery|assessment|session)\b",
    re.IGNORECASE,
)
_CONTROL_CANCEL_RE = re.compile(
    r"^\s*(?:cancel|abort|quit|discard)\s+(?:the\s+)?(?:cognitive\s+)?(?:discovery|assessment|session)\b",
    re.IGNORECASE,
)
_CONTROL_COMPLETE_RE = re.compile(
    r"^\s*(?:finish|end|complete|wrap up|show summary|give me the summary)\b",
    re.IGNORECASE,
)

_BIAS_LABEL_LEAK_RE = re.compile(
    r"\b(confirmation bias|anchoring bias|availability heuristic|recency bias|overconfidence bias|"
    r"loss aversion|sunk[- ]cost fallacy|escalation of commitment|planning fallacy|optimism bias|"
    r"status quo bias|survivorship bias|outcome bias|hindsight bias|ambiguity aversion|"
    r"are you biased|admit that you|wouldn'?t you agree)\b",
    re.IGNORECASE,
)

_NON_BIAS_GUARD_RE = re.compile(
    r"\b(risk management|stop[- ]loss|position sizing|roi|return on investment|expected value|"
    r"realistic decision|rejected an opportunity|walked away|changed my mind|updated my view)\b",
    re.IGNORECASE,
)

_FALLBACK_SCENARIOS: dict[str, list[dict[str, str]]] = {
    "trading": [
        {
            "type": "scenario",
            "slug": "position_evaluation_process",
            "text": (
                "Imagine you have researched a swing trade setup in detail, entered the position, and two days later "
                "new market data appears that weakens your original thesis—yet price is only slightly below your entry. "
                "Walk me through what goes through your mind, what alternatives you weigh, and what exact signal would make you exit versus hold."
            ),
        },
        {
            "type": "counterexample",
            "slug": "confirmation_vs_evidence_updating",
            "text": (
                "Think back to a past trade or financial decision where evidence conflicted with your initial view: "
                "did you change your decision after reviewing the opposing data, or stick with your thesis? What drove that reaction?"
            ),
        },
        {
            "type": "scenario",
            "slug": "entry_reference_anchor",
            "text": (
                "Suppose an asset you wanted to buy at 100 suddenly drops to 82 on mixed news. "
                "How do you decide whether 82 is an opportunity versus waiting for fresh fundamentals, ignoring the old 100 price?"
            ),
        },
        {
            "type": "counterexample",
            "slug": "risk_sizing_after_streak",
            "text": (
                "After three winning decisions in a row versus two losing ones, how does your confidence, risk sizing, "
                "and willingness to take the next setup change—if at all?"
            ),
        },
    ],
    "software_engineering": [
        {
            "type": "scenario",
            "slug": "architecture_pivot_tradeoff",
            "text": (
                "Suppose you have spent two weeks implementing a custom backend architecture, and right before integration "
                "you discover a cleaner, simpler pattern that requires rewriting 60% of what you built. "
                "How do you weigh finishing the current path versus switching, and what evidence decides it?"
            ),
        },
        {
            "type": "counterexample",
            "slug": "estimate_and_debugging_assumptions",
            "text": (
                "When debugging a stubborn production or integration bug, what makes you challenge your first hypothesis "
                "early versus digging deeper along that same path?"
            ),
        },
        {
            "type": "scenario",
            "slug": "tooling_choice_uncertainty",
            "text": (
                "When choosing between a familiar stack you already know well and a newer tool that fits the problem slightly better "
                "but has limited benchmarks, what criteria matter most in your decision?"
            ),
        },
        {
            "type": "counterexample",
            "slug": "past_decision_reversal",
            "text": (
                "Can you recall a technical or project decision where you changed course after someone or new data challenged your design? "
                "What convinced you?"
            ),
        },
    ],
    "business": [
        {
            "type": "scenario",
            "slug": "opportunity_evaluation_roi",
            "text": (
                "Imagine two business opportunities: one has an exciting high-upside pitch backed mainly by recent success stories, "
                "and another has modest, predictable unit economics with slower growth. How do you evaluate them and what would make you reject either?"
            ),
        },
        {
            "type": "counterexample",
            "slug": "continuing_vs_stopping_initiative",
            "text": (
                "Suppose an initiative you personally championed misses its first two milestones despite strong effort. "
                "What distinguishes healthy persistence from continuing past the point where evidence suggests pivoting?"
            ),
        },
        {
            "type": "scenario",
            "slug": "contrary_customer_feedback",
            "text": (
                "If early users love a product feature you expected to be secondary, while ignoring the core workflow you built around, "
                "how do you respond and test which interpretation is right?"
            ),
        },
        {
            "type": "counterexample",
            "slug": "decision_postmortem_style",
            "text": (
                "When a past business or resource-allocation decision turned out poorly despite sound upfront reasoning, "
                "how do you evaluate whether the decision process itself was flawed or just an unlucky outcome?"
            ),
        },
    ],
    "general": [
        {
            "type": "scenario",
            "slug": "high_stakes_uncertainty",
            "text": (
                "Think of an important decision you have to make with incomplete data and limited time. "
                "How do you structure your options, test your assumptions, and decide what level of risk is acceptable?"
            ),
        },
        {
            "type": "counterexample",
            "slug": "challenging_initial_belief",
            "text": (
                "When you hold a strong opinion on a topic and encounter credible evidence against it, "
                "what does your evaluation process look like—and can you share a time you revised a strongly held view?"
            ),
        },
        {
            "type": "scenario",
            "slug": "effort_vs_pivot_threshold",
            "text": (
                "When you have invested substantial time and energy into a goal that starts showing diminishing returns, "
                "how do you decide between doubling down and redirecting your effort elsewhere?"
            ),
        },
        {
            "type": "counterexample",
            "slug": "outcome_vs_process_evaluation",
            "text": (
                "Looking back at a past decision that had an unexpected outcome, what criteria tell you whether your original reasoning was sound?"
            ),
        },
    ],
}
_FALLBACK_SCENARIOS["finance"] = _FALLBACK_SCENARIOS["trading"]
_FALLBACK_SCENARIOS["entrepreneurship"] = _FALLBACK_SCENARIOS["business"]
_FALLBACK_SCENARIOS["personal_decision_making"] = _FALLBACK_SCENARIOS["general"]
_FALLBACK_SCENARIOS["technology"] = _FALLBACK_SCENARIOS["software_engineering"]
_FALLBACK_SCENARIOS["ai_ml"] = _FALLBACK_SCENARIOS["software_engineering"]


@dataclass(frozen=True)
class DiscoveryIntent:
    action: str  # start | control_pause | control_resume | control_cancel | control_complete
    domain: str
    focus_area: str


def detect_discovery_intent(
    message: str,
    *,
    has_active_session: bool = False,
    has_paused_session: bool = False,
) -> DiscoveryIntent | None:
    """Distinguish genuine guided-discovery or session-control requests from normal queries."""
    cleaned = (message or "").strip()
    if not cleaned or len(cleaned) < 4:
        return None

    if has_active_session:
        if _CONTROL_CANCEL_RE.match(cleaned):
            return DiscoveryIntent(action="control_cancel", domain="general", focus_area="")
        if _CONTROL_PAUSE_RE.match(cleaned):
            return DiscoveryIntent(action="control_pause", domain="general", focus_area="")
        if _CONTROL_COMPLETE_RE.match(cleaned):
            return DiscoveryIntent(action="control_complete", domain="general", focus_area="")

    if has_paused_session and _CONTROL_RESUME_RE.match(cleaned):
        return DiscoveryIntent(action="control_resume", domain="general", focus_area="")

    if _INFORMATIONAL_ONLY_RE.match(cleaned) and not _DISCOVERY_TRIGGER_RE.search(cleaned):
        return None

    if _DISCOVERY_TRIGGER_RE.search(cleaned):
        domain = detect_domain_from_specs(cleaned, include_children=False)
        if domain == "general":
            low = cleaned.lower()
            if "risk" in low:
                domain = "personal_decision_making"
            elif "project" in low:
                domain = "software_engineering"
        return DiscoveryIntent(
            action="start",
            domain=domain,
            focus_area=cleaned[:140],
        )
    return None


def _sanitize_question(raw_question: str) -> str | None:
    """Reject leading or bias-revealing phrasing so scenarios stay neutral and natural."""
    q = (raw_question or "").strip()
    if len(q) < 25:
        return None
    if _BIAS_LABEL_LEAK_RE.search(q):
        return None
    return q[:1200]


def _serialize_session(
    row: CognitiveDiscoverySessionORM,
    candidate_observations: list[ObservationResponse] | None = None,
) -> DiscoverySessionResponse:
    raw_hyps = _safe_json_loads(row.hypotheses_json, [])
    hyps = []
    if isinstance(raw_hyps, list):
        for item in raw_hyps:
            if isinstance(item, dict):
                try:
                    hyps.append(DiscoveryHypothesisState.model_validate(item))
                except Exception:
                    continue

    raw_sum = _safe_json_loads(row.summary_json, {})
    if not isinstance(raw_sum, dict):
        raw_sum = {}
    summary = DiscoverySummaryResponse(
        headline=str(raw_sum.get("headline", "")),
        candidate_observations=candidate_observations or [],
        supporting_examples=[str(x) for x in raw_sum.get("supporting_examples", []) if x],
        contradictory_examples=[str(x) for x in raw_sum.get("contradictory_examples", []) if x],
        domain_scope=str(raw_sum.get("domain_scope", row.domain)),
        confidence_notes=str(raw_sum.get("confidence_notes", "")),
        alternative_interpretations=[
            str(x) for x in raw_sum.get("alternative_interpretations", []) if x
        ],
        unknowns=[str(x) for x in raw_sum.get("unknowns", []) if x],
    )

    turns_resp: list[DiscoveryTurnResponse] = []
    current_q: str | None = None
    for t in sorted(row.turns or [], key=lambda x: x.turn_number):
        analysis = _safe_json_loads(t.reasoning_analysis_json, {})
        if not isinstance(analysis, dict):
            analysis = {}
        turns_resp.append(
            DiscoveryTurnResponse(
                id=t.id,
                session_id=t.session_id,
                turn_number=t.turn_number,
                question_type=t.question_type,
                target_hypothesis_slug=t.target_hypothesis_slug,
                question_text=t.question_text,
                question_message_id=t.question_message_id,
                user_answer_text=t.user_answer_text,
                answer_message_id=t.answer_message_id,
                reasoning_analysis=analysis,
                created_at=t.created_at.isoformat(),
                answered_at=t.answered_at.isoformat() if t.answered_at else None,
            )
        )
        if t.user_answer_text is None:
            current_q = t.question_text

    return DiscoverySessionResponse(
        id=row.id,
        conversation_id=row.conversation_id,
        domain=row.domain,
        focus_area=row.focus_area,
        status=row.status,  # type: ignore[arg-type]
        target_questions=row.target_questions,
        asked_questions=row.asked_questions,
        started_by=row.started_by,
        last_error=row.last_error,
        hypotheses=hyps,
        turns=turns_resp,
        summary=summary,
        current_question=current_q,
        created_at=row.created_at.isoformat(),
        updated_at=row.updated_at.isoformat(),
        completed_at=row.completed_at.isoformat() if row.completed_at else None,
    )


class GuidedDiscoveryEngine:
    """Adaptive scenario-based Guided Cognitive Discovery engine tightly integrated with PCI."""

    def __init__(
        self,
        db: DatabaseManager,
        profile_manager: ProfileManager,
        memory_manager: MemoryManager,
        ollama_service: OllamaService,
        *,
        pcm_engine: PersonalCognitiveModelEngine | None = None,
    ) -> None:
        self.db = db
        self.profile_manager = profile_manager
        self.memory_manager = memory_manager
        self.ollama = ollama_service
        self.pcm_engine = pcm_engine
        self.classifier = BiasClassificationEngine()

    async def list_sessions(
        self,
        *,
        conversation_id: str | None = None,
        status: str | None = None,
        limit: int = 20,
    ) -> list[DiscoverySessionResponse]:
        async with self.db.session() as session:
            stmt = (
                select(CognitiveDiscoverySessionORM)
                .options(selectinload(CognitiveDiscoverySessionORM.turns))
                .order_by(CognitiveDiscoverySessionORM.updated_at.desc())
                .limit(max(1, min(limit, 50)))
            )
            if conversation_id:
                stmt = stmt.where(CognitiveDiscoverySessionORM.conversation_id == conversation_id)
            if status:
                stmt = stmt.where(CognitiveDiscoverySessionORM.status == status)
            rows = (await session.execute(stmt)).scalars().all()
            out: list[DiscoverySessionResponse] = []
            for r in rows:
                obs_list = await self._load_session_observations(session, r.id)
                out.append(_serialize_session(r, obs_list))
            return out

    async def get_session(self, session_id: str) -> DiscoverySessionResponse | None:
        async with self.db.session() as session:
            row = (
                await session.execute(
                    select(CognitiveDiscoverySessionORM)
                    .options(selectinload(CognitiveDiscoverySessionORM.turns))
                    .where(CognitiveDiscoverySessionORM.id == session_id)
                )
            ).scalar_one_or_none()
            if row is None:
                return None
            obs_list = await self._load_session_observations(session, row.id)
            return _serialize_session(row, obs_list)

    async def get_active_session_for_conversation(
        self,
        conversation_id: str,
        *,
        include_paused: bool = False,
    ) -> CognitiveDiscoverySessionORM | None:
        statuses = ("active", "paused") if include_paused else ("active",)
        async with self.db.session() as session:
            return (
                await session.execute(
                    select(CognitiveDiscoverySessionORM)
                    .options(selectinload(CognitiveDiscoverySessionORM.turns))
                    .where(CognitiveDiscoverySessionORM.conversation_id == conversation_id)
                    .where(CognitiveDiscoverySessionORM.status.in_(statuses))
                    .order_by(CognitiveDiscoverySessionORM.updated_at.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()

    async def _load_session_observations(
        self,
        session: Any,
        discovery_session_id: str,
    ) -> list[ObservationResponse]:
        ev_obs_ids = list(
            (
                await session.execute(
                    select(ProfileEvidenceORM.observation_id)
                    .where(ProfileEvidenceORM.discovery_session_id == discovery_session_id)
                    .distinct()
                )
            )
            .scalars()
            .all()
        )
        stmt = (
            select(ProfileObservationORM)
            .options(selectinload(ProfileObservationORM.evidence_items))
            .where(
                (ProfileObservationORM.discovery_session_id == discovery_session_id)
                | (ProfileObservationORM.id.in_(ev_obs_ids) if ev_obs_ids else False)
            )
            .order_by(ProfileObservationORM.confidence.desc())
        )
        rows = (await session.execute(stmt)).scalars().all()
        return [_observation_orm_to_response(o) for o in rows]

    async def start_session(
        self,
        payload: DiscoveryStartRequest,
        *,
        started_by: str = "explicit_user",
        model: str | None = None,
    ) -> DiscoverySessionResponse:
        """Create a persistent Guided Cognitive Discovery session and generate its opening scenario."""
        await self.profile_manager.ensure_seeded()
        norm_domain = self.classifier.slugify(payload.domain or "general")
        if payload.domain and norm_domain == "general" and payload.initial_prompt:
            norm_domain = detect_domain_from_specs(payload.initial_prompt)

        focus = (payload.focus_area or payload.initial_prompt or f"{norm_domain} decision & thinking patterns").strip()[:160]
        session_id = str(uuid.uuid4())
        now = utc_now()

        domain_ctx = await self._build_domain_context(norm_domain, focus)
        q_info = await self._generate_next_question(
            domain=norm_domain,
            focus_area=focus,
            turn_number=1,
            domain_ctx=domain_ctx,
            prior_turns=[],
            hypotheses=[],
            model=model,
        )

        async with self.db.session() as session:
            sess_orm = CognitiveDiscoverySessionORM(
                id=session_id,
                conversation_id=payload.conversation_id,
                domain=norm_domain,
                focus_area=focus,
                status="active",
                target_questions=payload.target_questions,
                asked_questions=1,
                hypotheses_json=json.dumps([]),
                summary_json=json.dumps({"domain_scope": norm_domain}),
                started_by=started_by,
                created_at=now,
                updated_at=now,
            )
            session.add(sess_orm)
            session.add(
                CognitiveDiscoveryTurnORM(
                    id=str(uuid.uuid4()),
                    session_id=session_id,
                    turn_number=1,
                    question_type=q_info["question_type"],
                    target_hypothesis_slug=q_info["target_hypothesis_slug"],
                    question_text=q_info["question_text"],
                    created_at=now,
                )
            )

        created = await self.get_session(session_id)
        assert created is not None
        return created

    async def submit_answer(
        self,
        session_id: str,
        payload: DiscoveryAnswerRequest,
        *,
        model: str | None = None,
    ) -> DiscoverySessionResponse | None:
        """Analyze natural-language reasoning, record PCI evidence/counterevidence, and adapt or conclude."""
        await self.profile_manager.ensure_seeded()
        async with self.db.session() as session:
            sess_orm = (
                await session.execute(
                    select(CognitiveDiscoverySessionORM)
                    .options(selectinload(CognitiveDiscoverySessionORM.turns))
                    .where(CognitiveDiscoverySessionORM.id == session_id)
                )
            ).scalar_one_or_none()
            if sess_orm is None:
                return None
            if sess_orm.status not in ("active", "paused"):
                obs_list = await self._load_session_observations(session, sess_orm.id)
                return _serialize_session(sess_orm, obs_list)

            turns_sorted = sorted(sess_orm.turns or [], key=lambda x: x.turn_number)
            open_turn = next((t for t in reversed(turns_sorted) if t.user_answer_text is None), None)
            domain = sess_orm.domain
            focus_area = sess_orm.focus_area
            conv_id = sess_orm.conversation_id
            hyps_raw = _safe_json_loads(sess_orm.hypotheses_json, [])
            if not isinstance(hyps_raw, list):
                hyps_raw = []
            target_q = sess_orm.target_questions
            asked_q = sess_orm.asked_questions
            open_question_text = open_turn.question_text if open_turn else ""
            open_q_type = open_turn.question_type if open_turn else "scenario"
            open_target_slug = open_turn.target_hypothesis_slug if open_turn else ""
            open_turn_id = open_turn.id if open_turn else None

        domain_ctx = await self._build_domain_context(domain, payload.answer)
        analysis = await self._analyze_user_answer(
            domain=domain,
            question_text=open_question_text,
            question_type=open_q_type,
            target_slug=open_target_slug,
            user_answer=payload.answer,
            domain_ctx=domain_ctx,
            prior_hypotheses=hyps_raw,
            model=model,
        )

        # Persist candidate observations/counterevidence strictly through ProfileManager & ProfileValidator
        updated_hyps: dict[str, dict[str, Any]] = {
            str(h.get("slug")): dict(h)
            for h in hyps_raw
            if isinstance(h, dict) and h.get("slug")
        }
        applied_obs_ids: list[str] = []

        for raw_cand in analysis.get("candidates", []):
            if not isinstance(raw_cand, CandidateObservation):
                continue
            classified = self.classifier.classify_candidate(raw_cand)
            if self.classifier.is_bare_category_slug(classified.slug):
                continue

            res = await self.profile_manager.apply_validated_observation(
                classified,
                conversation_id=conv_id,
                message_id=payload.answer_message_id,
                domain=domain,
                source_role="user",
                extraction_method="discovery_v1",
                discovery_session_id=session_id,
            )
            slug = classified.slug
            hyp = updated_hyps.setdefault(
                slug,
                {
                    "slug": slug,
                    "category": classified.category,
                    "label": classified.label,
                    "domain": domain,
                    "supporting_turns": 0,
                    "contradicting_turns": 0,
                    "counterprobe_asked": False,
                    "alternative_interpretations": list(analysis.get("alternative_interpretations", []))[:3],
                    "observation_id": None,
                    "status": str(res.get("status", "tentative")),
                },
            )
            if classified.signal_type == "contradicting":
                hyp["contradicting_turns"] = int(hyp.get("contradicting_turns", 0)) + 1
            elif res.get("applied"):
                hyp["supporting_turns"] = int(hyp.get("supporting_turns", 0)) + 1
            if open_q_type == "counterexample" and open_target_slug in (slug, ""):
                hyp["counterprobe_asked"] = True
            hyp["status"] = str(res.get("status", hyp.get("status", "tentative")))
            for alt in analysis.get("alternative_interpretations", []):
                if alt and alt not in hyp["alternative_interpretations"]:
                    hyp["alternative_interpretations"].append(alt)

        now = utc_now()
        should_complete = asked_q >= target_q

        # Save answer analysis & either create next adaptive question OR finalize summary
        async with self.db.session() as session:
            sess_orm = (
                await session.execute(
                    select(CognitiveDiscoverySessionORM)
                    .options(selectinload(CognitiveDiscoverySessionORM.turns))
                    .where(CognitiveDiscoverySessionORM.id == session_id)
                )
            ).scalar_one()
            if open_turn_id is not None:
                for t in sess_orm.turns:
                    if t.id == open_turn_id:
                        t.user_answer_text = payload.answer.strip()[:4000]
                        t.answer_message_id = payload.answer_message_id
                        t.reasoning_analysis_json = json.dumps(
                            {
                                "reasoning_summary": analysis.get("reasoning_summary", ""),
                                "alternatives_considered": analysis.get("alternatives_considered", []),
                                "evidence_type_found": analysis.get("evidence_type_found", "neutral"),
                                "alternative_interpretations": analysis.get(
                                    "alternative_interpretations", []
                                ),
                                "candidate_slugs": [
                                    c.slug for c in analysis.get("candidates", []) if isinstance(c, CandidateObservation)
                                ],
                            }
                        )
                        t.answered_at = now
                        break

            # Link observation IDs cleanly onto hypothesis map
            obs_rows = await self._load_session_observations(session, session_id)
            obs_by_slug = {o.slug: o for o in obs_rows}
            for slug, hyp in updated_hyps.items():
                if slug in obs_by_slug:
                    hyp["observation_id"] = obs_by_slug[slug].id
                    hyp["status"] = obs_by_slug[slug].status
                    applied_obs_ids.append(obs_by_slug[slug].id)

            sess_orm.hypotheses_json = json.dumps(list(updated_hyps.values()))
            sess_orm.status = "completed" if should_complete else "active"
            sess_orm.updated_at = now

            if should_complete:
                sess_orm.completed_at = now
                sess_orm.summary_json = json.dumps(
                    self._build_summary_dict(sess_orm, list(updated_hyps.values()), obs_rows)
                )

        if not should_complete:
            # Reload prior turns cleanly and generate adaptive next scenario/counterprobe
            cur_sess = await self.get_session(session_id)
            assert cur_sess is not None
            next_q = await self._generate_next_question(
                domain=domain,
                focus_area=focus_area,
                turn_number=asked_q + 1,
                domain_ctx=domain_ctx,
                prior_turns=cur_sess.turns,
                hypotheses=list(updated_hyps.values()),
                model=model,
            )
            async with self.db.session() as session:
                sess_orm = await session.get(CognitiveDiscoverySessionORM, session_id)
                if sess_orm is not None and sess_orm.status == "active":
                    sess_orm.asked_questions += 1
                    sess_orm.updated_at = utc_now()
                    session.add(
                        CognitiveDiscoveryTurnORM(
                            id=str(uuid.uuid4()),
                            session_id=session_id,
                            turn_number=sess_orm.asked_questions,
                            question_type=next_q["question_type"],
                            target_hypothesis_slug=next_q["target_hypothesis_slug"],
                            question_text=next_q["question_text"],
                            created_at=utc_now(),
                        )
                    )

        if should_complete and self.pcm_engine is not None:
            await self.pcm_engine.consolidate(
                force=False,
                use_llm_summary=False,
                triggered_by="discovery_complete",
            )

        return await self.get_session(session_id)

    async def control_session(
        self,
        session_id: str,
        action: str,
        *,
        model: str | None = None,
    ) -> DiscoverySessionResponse | None:
        """Pause, resume, complete, or cancel an active/paused discovery session."""
        async with self.db.session() as session:
            sess_orm = (
                await session.execute(
                    select(CognitiveDiscoverySessionORM)
                    .options(selectinload(CognitiveDiscoverySessionORM.turns))
                    .where(CognitiveDiscoverySessionORM.id == session_id)
                )
            ).scalar_one_or_none()
            if sess_orm is None:
                return None

            now = utc_now()
            if action == "pause" and sess_orm.status == "active":
                sess_orm.status = "paused"
            elif action == "resume" and sess_orm.status == "paused":
                sess_orm.status = "active"
            elif action == "cancel" and sess_orm.status in ("active", "paused"):
                sess_orm.status = "cancelled"
                sess_orm.completed_at = now
            elif action == "complete" and sess_orm.status in ("active", "paused"):
                sess_orm.status = "completed"
                sess_orm.completed_at = now
                hyps = _safe_json_loads(sess_orm.hypotheses_json, [])
                obs_rows = await self._load_session_observations(session, sess_orm.id)
                sess_orm.summary_json = json.dumps(
                    self._build_summary_dict(
                        sess_orm,
                        hyps if isinstance(hyps, list) else [],
                        obs_rows,
                    )
                )
            sess_orm.updated_at = now

        res = await self.get_session(session_id)
        # If resuming a session that had no unanswered turn yet, generate the next question
        if res is not None and action == "resume" and res.status == "active" and not res.current_question:
            domain_ctx = await self._build_domain_context(res.domain, res.focus_area)
            next_q = await self._generate_next_question(
                domain=res.domain,
                focus_area=res.focus_area,
                turn_number=res.asked_questions + 1,
                domain_ctx=domain_ctx,
                prior_turns=res.turns,
                hypotheses=[h.model_dump() for h in res.hypotheses],
                model=model,
            )
            async with self.db.session() as session:
                srow = await session.get(CognitiveDiscoverySessionORM, session_id)
                if srow is not None:
                    srow.asked_questions += 1
                    srow.updated_at = utc_now()
                    session.add(
                        CognitiveDiscoveryTurnORM(
                            id=str(uuid.uuid4()),
                            session_id=session_id,
                            turn_number=srow.asked_questions,
                            question_type=next_q["question_type"],
                            target_hypothesis_slug=next_q["target_hypothesis_slug"],
                            question_text=next_q["question_text"],
                            created_at=utc_now(),
                        )
                    )
            res = await self.get_session(session_id)
        if action == "complete" and res is not None and self.pcm_engine is not None:
            await self.pcm_engine.consolidate(
                force=False,
                use_llm_summary=False,
                triggered_by="discovery_complete",
            )
        return res

    async def validate_observation(
        self,
        session_id: str,
        payload: DiscoveryValidateRequest,
    ) -> ObservationResponse | None:
        """Apply explicit user validation/correction/domain-scoping/investigate-more to an observation."""
        await self.profile_manager.ensure_seeded()
        from app.personalization.schemas import ObservationPatchRequest

        if payload.action in ("confirm", "reject", "correct"):
            patch = ObservationPatchRequest(
                action=payload.action,  # type: ignore[arg-type]
                label=payload.label,
                description=payload.description,
                domains=[self.classifier.slugify(payload.domain)] if payload.domain else None,
                comment=payload.context_note,
            )
            obs_res = await self.profile_manager.patch_observation(payload.observation_id, patch)
            if obs_res is not None and self.pcm_engine is not None:
                await self.pcm_engine.consolidate(
                    force=False,
                    use_llm_summary=False,
                    triggered_by="user_validation",
                )
            return obs_res

        if payload.action == "mark_domain_specific":
            target_dom = self.classifier.slugify(payload.domain or "general")
            patch = ObservationPatchRequest(
                action="correct",
                domains=[target_dom],
                comment=payload.context_note or f"Scoped specifically to domain '{target_dom}'.",
            )
            obs_res = await self.profile_manager.patch_observation(payload.observation_id, patch)
            if obs_res is not None and self.pcm_engine is not None:
                await self.pcm_engine.consolidate(
                    force=False,
                    use_llm_summary=False,
                    triggered_by="user_validation",
                )
            return obs_res

        # 'leave_unconfirmed' or 'investigate_more': preserve provisional 'tentative' status cleanly
        async with self.db.session() as session:
            obs = (
                await session.execute(
                    select(ProfileObservationORM)
                    .options(selectinload(ProfileObservationORM.evidence_items))
                    .where(ProfileObservationORM.id == payload.observation_id)
                )
            ).scalar_one_or_none()
            if obs is None:
                return None
            now = utc_now()
            if obs.status not in ("rejected",):
                obs.status = "tentative"
            obs.review_reason = (
                "Flagged by Srivan for deeper counterevidence investigation."
                if payload.action == "investigate_more"
                else "Left unconfirmed/provisional by user."
            )
            obs.updated_at = now
            if payload.context_note:
                session.add(
                    ProfileEvidenceORM(
                        id=str(uuid.uuid4()),
                        observation_id=obs.id,
                        conversation_id=None,
                        message_id=None,
                        evidence_type="user_feedback",
                        discovery_session_id=session_id,
                        domain=self.classifier.slugify(payload.domain or "general"),
                        source_role="user",
                        excerpt=payload.context_note[:350],
                        rationale=f"Discovery action: {payload.action}",
                        created_at=now,
                    )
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

    async def handle_chat_turn(
        self,
        *,
        conversation_id: str,
        user_message: str,
        user_message_id: str | None = None,
        model: str | None = None,
    ) -> tuple[str, DiscoverySessionResponse] | None:
        """Route explicit discovery chat requests or active-session replies seamlessly."""
        active = await self.get_active_session_for_conversation(conversation_id, include_paused=False)
        paused = None if active else await self.get_active_session_for_conversation(conversation_id, include_paused=True)

        intent = detect_discovery_intent(
            user_message,
            has_active_session=active is not None,
            has_paused_session=paused is not None and paused.status == "paused",
        )

        # Control commands on an active/paused session
        if intent and intent.action == "control_cancel" and active is not None:
            updated = await self.control_session(active.id, "cancel", model=model)
            assert updated is not None
            return (
                "Guided Cognitive Discovery cancelled for now. All previously confirmed facts remain unchanged.",
                updated,
            )
        if intent and intent.action == "control_pause" and active is not None:
            updated = await self.control_session(active.id, "pause", model=model)
            assert updated is not None
            return (
                "Paused your Guided Cognitive Discovery session. Whenever you're ready, say **\"Resume discovery\"** or open **Cognitive Profile -> Discovery** to pick up right where we left off.",
                updated,
            )
        if intent and intent.action == "control_complete" and active is not None:
            updated = await self.control_session(active.id, "complete", model=model)
            assert updated is not None
            return self._format_summary_markdown(updated), updated

        if intent and intent.action == "control_resume" and paused is not None:
            resumed = await self.control_session(paused.id, "resume", model=model)
            assert resumed is not None
            q_text = resumed.current_question or "Let's continue exploring your reasoning."
            reply = (
                f"**Resuming Guided Cognitive Discovery** *(Domain: `{resumed.domain}` | Question {resumed.asked_questions}/{resumed.target_questions})*\n\n"
                f"{q_text}"
            )
            return reply, resumed

        # If an active session exists in this chat and user sent a normal answer -> process answer!
        if active is not None:
            updated = await self.submit_answer(
                active.id,
                DiscoveryAnswerRequest(
                    answer=user_message,
                    answer_message_id=user_message_id,
                ),
                model=model,
            )
            assert updated is not None
            if updated.status == "completed":
                return self._format_summary_markdown(updated), updated
            next_q = updated.current_question or "Thank you — could you share a bit more about what shaped your view?"
            reply = (
                f"**Guided Cognitive Discovery** *(Domain: `{updated.domain}` | Question {updated.asked_questions}/{updated.target_questions})*\n\n"
                f"{next_q}\n\n"
                "*Answer naturally in your own words — or say \"pause discovery\", \"finish summary\", or \"cancel discovery\" anytime.*"
            )
            return reply, updated

        # Starting a brand-new discovery session explicitly requested by user
        if intent and intent.action == "start":
            started = await self.start_session(
                DiscoveryStartRequest(
                    domain=intent.domain,
                    focus_area=intent.focus_area,
                    conversation_id=conversation_id,
                    target_questions=4,
                    initial_prompt=user_message,
                ),
                started_by="explicit_user",
                model=model,
            )
            q_text = started.current_question or "Walk me through a concrete recent decision in this domain."
            reply = (
                f"Let's run a **Guided Cognitive Discovery** session focused on **`{started.domain}`**.\n\n"
                "I'll ask one realistic scenario at a time to understand your reasoning, risk assessment, and potential counterexamples—never forcing labels.\n\n"
                f"**Question 1/{started.target_questions}:**\n{q_text}\n\n"
                "*Reply naturally in your own words (you can also say \"pause discovery\" or \"finish summary\" anytime).*"
            )
            return reply, started

        return None

    async def _build_domain_context(self, domain: str, query_text: str) -> dict[str, Any]:
        dom_prof = await self.memory_manager.get_domain_profile(domain) if domain != "general" else None
        obs_list = await self.profile_manager.list_observations(
            domain=domain if domain != "general" else None,
            include_rejected=True,
            include_archived=False,
        )
        rejected_slugs = [o.slug for o in obs_list if o.status == "rejected"]
        active_obs = [o for o in obs_list if o.status != "rejected"]
        hist = await self.memory_manager.search_historical_memories(
            query_text or domain,
            domain=domain if domain != "general" else None,
            limit=4,
        )
        user_hist = [h for h in hist.hits if h.source_role == "user"]
        return {
            "domain": domain,
            "domain_profile": dom_prof,
            "active_observations": active_obs[:8],
            "rejected_slugs": rejected_slugs,
            "user_history_hits": user_hist[:4],
        }

    async def _generate_next_question(
        self,
        *,
        domain: str,
        focus_area: str,
        turn_number: int,
        domain_ctx: dict[str, Any],
        prior_turns: list[Any],
        hypotheses: list[dict[str, Any]],
        model: str | None = None,
    ) -> dict[str, str]:
        """Adaptively select either a realistic domain scenario or a counterevidence probe."""
        # Check if any active tentative hypothesis needs a counterevidence test
        counter_target = next(
            (
                h
                for h in hypotheses
                if int(h.get("supporting_turns", 0)) >= 1 and not h.get("counterprobe_asked", False)
            ),
            None,
        )
        mode = "counterexample" if counter_target is not None else "scenario"
        target_slug = str(counter_target.get("slug", "")) if counter_target else ""

        prior_summary = "\n".join(
            f"Q{t.turn_number}: {t.question_text[:220]}\nA{t.turn_number}: {(t.user_answer_text or '')[:300]}"
            for t in prior_turns[-3:]
        ) or "None yet."

        hist_hints = "\n".join(
            f"- {h.title}: {h.snippet[:160]}" for h in domain_ctx.get("user_history_hits", [])
        ) or "None retrieved."

        rejected_note = ", ".join(domain_ctx.get("rejected_slugs", [])) or "none"
        prompt = (
            "You are Ruru conducting a Guided Cognitive Discovery turn for Srivan.\n"
            "Generate ONE concise, realistic, non-leading scenario or follow-up question.\n\n"
            "STRICT RULES:\n"
            "1. Return strictly JSON: {\"question_type\": \"scenario|counterexample|clarification\", "
            "\"target_hypothesis_slug\": \"snake_case\", \"question_text\": \"...\"}.\n"
            "2. NEVER name or hint at any cognitive bias (e.g., never mention 'confirmation bias', 'loss aversion', "
            "'overconfidence', 'anchoring', 'sunk cost', or ask 'are you biased?').\n"
            "3. Ask ONE open-ended question exploring HOW Srivan reasons, what evidence matters, what alternatives he checks, "
            "and what would make him change his mind.\n"
            "4. If mode='counterexample', actively test whether Srivan adapts when faced with contradictory evidence or different outcomes.\n"
            f"5. Respect domain scope ('{domain}') and focus ('{focus_area}'). Never assume rejected traits ({rejected_note}).\n\n"
            f"Turn #{turn_number} | Suggested mode: {mode} | Hypothesis under test: {target_slug or 'open exploration'}\n"
            f"Relevant user history:\n{hist_hints}\n\n"
            f"Prior Q&A:\n{prior_summary}\n"
        )
        try:
            resp = await self.ollama.chat_step(
                messages=[{"role": "system", "content": prompt}],
                model=model,
                tools=None,
                temperature=0.35,
                timeout_override=120.0,
            )
            parsed = _parse_json_object(str(resp.get("message", {}).get("content", "") or ""))
            if parsed is not None:
                clean_q = _sanitize_question(str(parsed.get("question_text", "")))
                if clean_q:
                    q_type = str(parsed.get("question_type", mode))
                    if q_type not in ("scenario", "counterexample", "clarification"):
                        q_type = mode
                    return {
                        "question_type": q_type,
                        "target_hypothesis_slug": str(
                            parsed.get("target_hypothesis_slug", target_slug)
                        )[:96]
                        or target_slug,
                        "question_text": clean_q,
                    }
        except Exception as exc:
            logger.debug("Discovery LLM scenario fallback (%s)", type(exc).__name__)

        # Deterministic safe fallback bank
        bank = _FALLBACK_SCENARIOS.get(domain, _FALLBACK_SCENARIOS["general"])
        idx = (turn_number - 1) % len(bank)
        chosen = bank[idx]
        if counter_target is not None:
            counter_item = next((b for b in bank if b["type"] == "counterexample"), chosen)
            chosen = counter_item
        return {
            "question_type": chosen["type"] if not counter_target else "counterexample",
            "target_hypothesis_slug": target_slug or chosen["slug"],
            "question_text": chosen["text"],
        }

    async def _analyze_user_answer(
        self,
        *,
        domain: str,
        question_text: str,
        question_type: str,
        target_slug: str,
        user_answer: str,
        domain_ctx: dict[str, Any],
        prior_hypotheses: list[dict[str, Any]],
        model: str | None = None,
    ) -> dict[str, Any]:
        """Analyze natural-language reasoning and map strictly to non-diagnostic PCI candidates."""
        clean_ans = (user_answer or "").strip()
        rejected = set(domain_ctx.get("rejected_slugs", []))
        prior_text = ", ".join(
            f"{h.get('slug')} ({h.get('category')})" for h in prior_hypotheses
        ) or "none"

        system_prompt = (
            "Analyze Srivan's natural-language answer to a decision scenario.\n"
            "Return strictly JSON:\n"
            "{\n"
            '  "reasoning_summary": "concise summary of how he reasoned",\n'
            '  "alternatives_considered": ["..."],\n'
            '  "evidence_type_found": "supporting|contradicting|neutral",\n'
            '  "alternative_interpretations": ["legitimate strategy, risk preference, or domain norm"],\n'
            '  "candidates": [\n'
            "    {\n"
            '      "slug": "snake_case_identifier",\n'
            '      "category": "domain_preference|personal_value|risk_tendency|reasoning_pattern|behavioral_pattern|cognitive_bias|decision_bias",\n'
            '      "label": "Neutral descriptive label",\n'
            '      "description": "Hedged evidence-grounded description",\n'
            '      "domains": ["' + domain + '"],\n'
            '      "signal_type": "supporting|contradicting",\n'
            '      "excerpt": "short verbatim phrase from USER ANSWER <= 250 chars",\n'
            '      "rationale": "specific reasoning evidence in user answer"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "CRITICAL RULES:\n"
            "1. Risk management, stop-losses, ROI discipline, persistence/hard work, rejecting an opportunity, "
            "or changing mind on contradictory evidence are STRENGTHS/PREFERENCES/VALUES/REASONING PATTERNS — NEVER cognitive biases.\n"
            "2. Confirmation bias requires explicit evidence of ignoring/dismissing contradicting evidence.\n"
            "3. Sunk-cost requires continuing solely because resources are already spent despite clear failure.\n"
            "4. Never output bare slugs ('identity', 'decision_bias', 'cognitive_bias').\n"
            f"5. Prior hypotheses: {prior_text}. Question type: {question_type} (target: {target_slug or 'none'}).\n"
        )

        candidates: list[CandidateObservation] = []
        reasoning_summary = "Evaluated scenario response."
        alternatives_considered: list[str] = []
        alternative_interpretations: list[str] = []
        evidence_type_found = "neutral"

        try:
            resp = await self.ollama.chat_step(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": f"Scenario: {question_text}\nUser Answer: {clean_ans}",
                    },
                ],
                model=model,
                tools=None,
                temperature=0.1,
                timeout_override=120.0,
            )
            parsed = _parse_json_object(str(resp.get("message", {}).get("content", "") or ""))
            if parsed is not None:
                reasoning_summary = str(parsed.get("reasoning_summary", reasoning_summary))[:500]
                if isinstance(parsed.get("alternatives_considered"), list):
                    alternatives_considered = [str(x)[:160] for x in parsed["alternatives_considered"][:4]]
                if isinstance(parsed.get("alternative_interpretations"), list):
                    alternative_interpretations = [
                        str(x)[:200] for x in parsed["alternative_interpretations"][:4]
                    ]
                evidence_type_found = str(parsed.get("evidence_type_found", "neutral"))
                for raw_c in (parsed.get("candidates") or [])[:3]:
                    if not isinstance(raw_c, dict):
                        continue
                    try:
                        cand = CandidateObservation.model_validate(raw_c)
                        if cand.slug in rejected:
                            continue
                        candidates.append(cand)
                    except Exception:
                        continue
        except Exception as exc:
            logger.debug("Discovery answer LLM fallback (%s)", type(exc).__name__)

        # Deterministic reinforcement + counterevidence fallback if LLM unavailable or silent
        if not candidates:
            candidates, reasoning_summary, evidence_type_found, alt_list = (
                self._deterministic_answer_analysis(
                    domain=domain,
                    target_slug=target_slug,
                    user_answer=clean_ans,
                    prior_hypotheses=prior_hypotheses,
                )
            )
            for a in alt_list:
                if a not in alternative_interpretations:
                    alternative_interpretations.append(a)
        elif question_type == "counterexample" and _NON_BIAS_GUARD_RE.search(clean_ans):
            # Ensure counterevidence turns explicitly record contradicting evidence when user demonstrates adaptive flexibility
            if target_slug and not any(
                c.signal_type == "contradicting" and c.slug == target_slug for c in candidates
            ):
                candidates.append(
                    CandidateObservation(
                        slug=target_slug,
                        category="reasoning_pattern",
                        label=target_slug.replace("_", " ").title(),
                        description="Evidence of updating decisions when presented with contrary evidence.",
                        domains=[domain],
                        signal_type="contradicting",
                        excerpt=clean_ans[:250],
                        rationale="User described adjusting course or cutting exposure based on new evidence.",
                    )
                )
                evidence_type_found = "contradicting"

        if not alternative_interpretations:
            alternative_interpretations = [
                f"Context-appropriate strategy or preference within '{domain}' rather than a systematic distortion."
            ]

        return {
            "reasoning_summary": reasoning_summary,
            "alternatives_considered": alternatives_considered,
            "evidence_type_found": evidence_type_found,
            "alternative_interpretations": alternative_interpretations,
            "candidates": candidates,
        }

    def _deterministic_answer_analysis(
        self,
        *,
        domain: str,
        target_slug: str,
        user_answer: str,
        prior_hypotheses: list[dict[str, Any]],
    ) -> tuple[list[CandidateObservation], str, str, list[str]]:
        low = user_answer.lower()
        cands: list[CandidateObservation] = []
        alts: list[str] = []

        # 1. Explicit evidence-updating / adaptive decision reversal -> counterexample against confirmation/commitment biases
        if any(
            kw in low
            for kw in (
                "changed my mind",
                "change my mind",
                "pivot",
                "switch",
                "exit",
                "cut my loss",
                "cut the loss",
                "walk away",
                "reject the opportunity",
                "contradicts",
                "evidence shows",
                "updated my view",
            )
        ):
            cands.append(
                CandidateObservation(
                    slug="evidence_driven_updating",
                    category="reasoning_pattern",
                    label="Evidence-Driven Decision Updating",
                    description="Adjusts thesis or exits a path when credible contrary evidence emerges.",
                    domains=[domain],
                    signal_type="supporting",
                    excerpt=user_answer[:250],
                    rationale="Stated willingness to revise or exit decisions on contradicting data.",
                )
            )
            counter_slug = target_slug or next(
                (
                    str(h.get("slug"))
                    for h in prior_hypotheses
                    if "bias" in str(h.get("category", "")) or "confirmation" in str(h.get("slug", ""))
                ),
                "",
            )
            if counter_slug and counter_slug != "evidence_driven_updating":
                cands.append(
                    CandidateObservation(
                        slug=counter_slug,
                        category="reasoning_pattern",
                        label=counter_slug.replace("_", " ").title(),
                        description="Counterexample showing flexible updating rather than rigid bias.",
                        domains=[domain],
                        signal_type="contradicting",
                        excerpt=user_answer[:250],
                        rationale="User demonstrated evidence-based reversal in scenario response.",
                    )
                )
            alts.append("Disciplined thesis invalidation and adaptive updating.")
            return cands, "Prioritized evidence updating and thesis invalidation criteria.", "contradicting", alts

        # 2. Risk management / ROI focus -> reasoning_pattern / personal_value (NEVER loss_aversion / greed)
        if any(
            kw in low
            for kw in ("stop loss", "stop-loss", "risk management", "position sizing", "roi", "unit economics", "expected value")
        ):
            cands.append(
                CandidateObservation(
                    slug="structured_risk_and_roi_discipline",
                    category="reasoning_pattern",
                    label="Structured Risk & ROI Evaluation",
                    description="Evaluates decisions using explicit downside limits, sizing, or expected value.",
                    domains=[domain],
                    signal_type="supporting",
                    excerpt=user_answer[:250],
                    rationale="Cited concrete risk controls or expected return metrics.",
                )
            )
            alts.append("Deliberate risk budgeting and ROI prioritization, not irrational loss aversion.")
            return cands, "Grounded decision in explicit downside limits and expected return.", "supporting", alts

        # 3. Genuine sunk-cost indicator ONLY when explicitly continuing solely because time/money already spent
        if any(
            kw in low
            for kw in ("already spent so much", "can't quit now because", "too much invested to stop", "hold until it comes back")
        ):
            cands.append(
                CandidateObservation(
                    slug="possible_sunk_cost_pull",
                    category="decision_bias",
                    label="Possible Sunk-Cost Attachment",
                    description="Possible tendency to weigh past sunk effort heavily when deciding whether to exit.",
                    domains=[domain],
                    signal_type="supporting",
                    excerpt=user_answer[:250],
                    rationale="Cited prior invested time/capital as primary reason not to exit despite weak outlook.",
                )
            )
            alts.append("Could reflect justified strategic conviction if fundamentals remain intact.")
            return cands, "Cited prior investment heavily in continuation reasoning.", "supporting", alts

        # 4. Genuine confirmation-ignoring indicator
        if any(
            kw in low
            for kw in ("ignore opposing", "trust my gut over data", "dismiss critics", "stick with my original belief no matter")
        ):
            cands.append(
                CandidateObservation(
                    slug="possible_confirmation_anchoring",
                    category="cognitive_bias",
                    label="Possible Belief Persistence Under Disconfirming Cues",
                    description="Possible tendency to discount opposing signals once committed to an initial thesis.",
                    domains=[domain],
                    signal_type="supporting",
                    excerpt=user_answer[:250],
                    rationale="Expressed preference for sticking with initial thesis despite opposing indicators.",
                )
            )
            alts.append("High conviction when short-term noise is unreliable.")
            return cands, "Favored initial conviction over contrary indicators.", "supporting", alts

        # 5. Neutral thoughtful preference/pattern
        cands.append(
            CandidateObservation(
                slug=f"{domain}_deliberative_style",
                category="reasoning_pattern",
                label=f"{domain.replace('_', ' ').title()} Deliberative Reasoning",
                description="Explained decision approach in structured natural language without evident distortion.",
                domains=[domain],
                signal_type="supporting",
                excerpt=user_answer[:250],
                rationale="Provided contextual reasoning in discovery scenario.",
            )
        )
        return cands, "Provided balanced contextual reasoning.", "neutral", [
            "Normal domain-specific decision heuristic."
        ]

    def _build_summary_dict(
        self,
        sess_orm: CognitiveDiscoverySessionORM,
        hypotheses: list[dict[str, Any]],
        observations: list[ObservationResponse],
    ) -> dict[str, Any]:
        supp_examples: list[str] = []
        contra_examples: list[str] = []
        alt_interps: list[str] = []

        for obs in observations:
            for ev in obs.evidence:
                if ev.discovery_session_id and ev.discovery_session_id != sess_orm.id:
                    continue
                if ev.evidence_type == "contradicting" and ev.excerpt:
                    contra_examples.append(f"[{obs.label}] {ev.excerpt}")
                elif ev.evidence_type == "supporting" and ev.excerpt:
                    supp_examples.append(f"[{obs.label}] {ev.excerpt}")

        for h in hypotheses:
            for alt in h.get("alternative_interpretations", []) or []:
                if alt and alt not in alt_interps:
                    alt_interps.append(str(alt))

        unknowns = [
            f"Whether patterns observed in '{sess_orm.domain}' hold in unrelated domains.",
            "Longer-term consistency across real future decisions outside scenario discussions.",
        ]
        if not contra_examples:
            unknowns.append("Specific examples of past decisions that disproved an initial hypothesis.")

        bias_count = sum(1 for o in observations if o.is_bias_category)
        headline = (
            f"Completed {sess_orm.asked_questions} discovery turn(s) in '{sess_orm.domain}'. "
            f"Identified {len(observations)} provisional cognitive observation(s) "
            f"({bias_count} potential bias hypothesis/hypotheses) requiring your review."
        )
        return {
            "headline": headline,
            "supporting_examples": supp_examples[:8],
            "contradictory_examples": contra_examples[:8],
            "domain_scope": sess_orm.domain,
            "confidence_notes": (
                "All newly discovered bias hypotheses remain 'tentative' until validated by you or "
                "corroborated across independent real conversations."
            ),
            "alternative_interpretations": alt_interps[:6],
            "unknowns": unknowns,
        }

    def _format_summary_markdown(self, sess: DiscoverySessionResponse) -> str:
        s = sess.summary
        lines = [
            f"### Guided Cognitive Discovery Summary — `{sess.domain}`",
            s.headline or f"Completed {sess.asked_questions} question(s).",
            "",
        ]
        if s.candidate_observations:
            lines.append("**Candidate Observations (Provisional until confirmed):**")
            for obs in s.candidate_observations:
                lines.append(
                    f"- **{obs.label}** (`{obs.category}`, status: `{obs.status}`, "
                    f"confidence: {round(obs.confidence * 100)}%) — {obs.description}"
                )
        else:
            lines.append("- No strong cognitive distortions emerged; responses reflected balanced preferences/strategies.")

        if s.supporting_examples:
            lines.append("\n**Supporting Examples:**")
            for ex in s.supporting_examples[:4]:
                lines.append(f"- {ex}")

        if s.contradictory_examples:
            lines.append("\n**Contradictory Evidence / Counterexamples:**")
            for cx in s.contradictory_examples[:4]:
                lines.append(f"- {cx}")

        if s.alternative_interpretations:
            lines.append("\n**Alternative Interpretations:**")
            for alt in s.alternative_interpretations[:4]:
                lines.append(f"- {alt}")

        if s.unknowns:
            lines.append("\n**What Ruru Still Does Not Know:**")
            for unk in s.unknowns[:4]:
                lines.append(f"- {unk}")

        lines.append(
            "\n*You can confirm, reject, edit, scope to a specific domain, or request deeper investigation inside **Cognitive Profile -> Discovery**.*"
        )
        return "\n".join(lines)
