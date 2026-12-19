"""Cognitive Twin & Decision Prediction Engine grounded in PCM and real decision history."""

from __future__ import annotations

import json
import logging
import re
import uuid
from difflib import SequenceMatcher
from typing import Any

from sqlalchemy import select

from app.db.database import DatabaseManager
from app.db.models import (
    ConversationInsightORM,
    DecisionEpisodeORM,
    DecisionPredictionORM,
    utc_now,
)
from app.personalization.bias_classifier import BiasClassificationEngine
from app.personalization.memory_manager import MemoryManager
from app.personalization.pattern_extractor import _parse_json_object
from app.personalization.pcm_consolidator import PersonalCognitiveModelEngine
from app.personalization.personalizer import detect_domain
from app.personalization.profile_manager import ProfileManager, _safe_json_loads
from app.personalization.schemas import (
    DecisionEpisodeCreateRequest,
    DecisionEpisodeResponse,
    DecisionPredictionResponse,
    TwinCalibrationResponse,
    TwinCompareActualRequest,
    TwinSimulateRequest,
)
from app.services.ollama_service import OllamaService

logger = logging.getLogger(__name__)

_TWIN_QUERY_RE = re.compile(
    r"(?:"
    r"how (?:do you think\s+)?(?:i\s+(?:might|would)\s+|(?:might|would)\s+i\s+)(?:probably\s+)?(?:approach|handle|react|respond|decide|prioriti[sz]e)|"
    r"what would i (?:probably )?(?:prioriti[sz]e|choose|do)|"
    r"would i choose .{3,80} or .{3,80}|"
    r"how might my (?:usual )?reasoning (?:help|hurt)|"
    r"simulate (?:how i|my decision)|"
    r"predict my decision"
    r")",
    re.IGNORECASE,
)


def is_cognitive_twin_simulation_query(user_text: str) -> bool:
    """Return True when the user explicitly asks Ruru to simulate/predict how Srivan would decide."""
    return bool(_TWIN_QUERY_RE.search((user_text or "").strip()))


def _episode_to_response(row: DecisionEpisodeORM) -> DecisionEpisodeResponse:
    return DecisionEpisodeResponse(
        id=row.id,
        conversation_id=row.conversation_id,
        domain=row.domain,
        situation=row.situation,
        user_objective=row.user_objective,
        constraints=[str(x) for x in _safe_json_loads(row.constraints_json, [])],
        available_alternatives=[str(x) for x in _safe_json_loads(row.alternatives_json, [])],
        decision=row.decision,
        user_stated_reasons=row.user_stated_reasons,
        risk_considered=row.risk_considered,
        expected_outcome=row.expected_outcome,
        actual_outcome=row.actual_outcome,
        subsequent_reflection=row.subsequent_reflection,
        evidence_refs=[str(x) for x in _safe_json_loads(row.evidence_refs_json, [])],
        created_at=row.created_at.isoformat(),
        updated_at=row.updated_at.isoformat(),
    )


def _prediction_to_response(row: DecisionPredictionORM) -> DecisionPredictionResponse:
    return DecisionPredictionResponse(
        id=row.id,
        domain=row.domain,
        scenario=row.scenario,
        predicted_approach=row.predicted_approach,
        supporting_historical_examples=[str(x) for x in _safe_json_loads(row.supporting_examples_json, [])],
        alternative_possible_approaches=[str(x) for x in _safe_json_loads(row.alternatives_json, [])],
        uncertainties=[str(x) for x in _safe_json_loads(row.uncertainties_json, [])],
        missing_information=[str(x) for x in _safe_json_loads(row.missing_information_json, [])],
        confidence=round(float(row.confidence), 3),
        pcm_version=int(row.pcm_version or 0),
        is_prediction_not_fact=True,
        actual_decision=row.actual_decision,
        actual_outcome=row.actual_outcome,
        user_explanation=row.user_explanation,
        differences_summary=row.differences_summary,
        prediction_error=round(float(row.prediction_error), 3) if row.prediction_error is not None else None,
        calibration_match=row.calibration_match,
        compared_at=row.compared_at.isoformat() if row.compared_at else None,
        created_at=row.created_at.isoformat(),
    )


class CognitiveTwinEngine:
    """Simulates Srivan's likely decision framing with explicit evidence, uncertainty, and calibration."""

    def __init__(
        self,
        db: DatabaseManager,
        profile_manager: ProfileManager,
        memory_manager: MemoryManager,
        pcm_engine: PersonalCognitiveModelEngine,
        ollama_service: OllamaService | None = None,
    ) -> None:
        self.db = db
        self.profile_manager = profile_manager
        self.memory_manager = memory_manager
        self.pcm_engine = pcm_engine
        self.ollama = ollama_service
        self._slugify = BiasClassificationEngine.slugify

    async def create_episode(self, payload: DecisionEpisodeCreateRequest) -> DecisionEpisodeResponse:
        """Persist a structured decision episode scoped strictly to its domain."""
        norm_domain = self._slugify(payload.domain or detect_domain(payload.situation))
        now = utc_now()
        row = DecisionEpisodeORM(
            id=str(uuid.uuid4()),
            conversation_id=payload.conversation_id,
            domain=norm_domain,
            situation=payload.situation.strip()[:2000],
            user_objective=payload.user_objective.strip()[:1000],
            constraints_json=json.dumps([c.strip()[:200] for c in payload.constraints if c.strip()]),
            alternatives_json=json.dumps([a.strip()[:200] for a in payload.available_alternatives if a.strip()]),
            decision=payload.decision.strip()[:1500],
            user_stated_reasons=payload.user_stated_reasons.strip()[:1500],
            risk_considered=payload.risk_considered.strip()[:1000],
            expected_outcome=payload.expected_outcome.strip()[:1000],
            actual_outcome=payload.actual_outcome.strip()[:1000] if payload.actual_outcome else None,
            subsequent_reflection=payload.subsequent_reflection.strip()[:1500] if payload.subsequent_reflection else None,
            evidence_refs_json=json.dumps([str(r)[:100] for r in payload.evidence_refs]),
            created_at=now,
            updated_at=now,
        )
        async with self.db.session() as session:
            session.add(row)
        self.pcm_engine.mark_dirty()
        return _episode_to_response(row)

    async def list_episodes(self, *, domain: str | None = None, limit: int = 30) -> list[DecisionEpisodeResponse]:
        async with self.db.session() as session:
            stmt = select(DecisionEpisodeORM).order_by(DecisionEpisodeORM.created_at.desc()).limit(max(1, min(limit, 100)))
            if domain:
                stmt = stmt.where(DecisionEpisodeORM.domain == self._slugify(domain))
            rows = (await session.execute(stmt)).scalars().all()
        return [_episode_to_response(r) for r in rows]

    async def list_predictions(self, *, domain: str | None = None, limit: int = 30) -> list[DecisionPredictionResponse]:
        async with self.db.session() as session:
            stmt = select(DecisionPredictionORM).order_by(DecisionPredictionORM.created_at.desc()).limit(max(1, min(limit, 100)))
            if domain:
                stmt = stmt.where(DecisionPredictionORM.domain == self._slugify(domain))
            rows = (await session.execute(stmt)).scalars().all()
        return [_prediction_to_response(r) for r in rows]

    async def simulate_decision(self, payload: TwinSimulateRequest) -> DecisionPredictionResponse:
        """Generate an evidence-grounded, uncertainty-explicit Cognitive Twin decision prediction."""
        norm_domain = self._slugify(payload.domain) if payload.domain else detect_domain(payload.scenario)
        sim_ctx = await self.pcm_engine.get_simulation_context(domain=norm_domain)
        pcm_version = int(sim_ctx.get("pcm_version", 0) or 0)
        dom_knowledge = await self.memory_manager.get_personal_knowledge(domain=norm_domain, limit=6)

        async with self.db.session() as session:
            ep_rows = (
                await session.execute(
                    select(DecisionEpisodeORM)
                    .where(DecisionEpisodeORM.domain == norm_domain)
                    .order_by(DecisionEpisodeORM.created_at.desc())
                    .limit(8)
                )
            ).scalars().all()
            ins_rows = (
                await session.execute(
                    select(ConversationInsightORM)
                    .where(ConversationInsightORM.domain == norm_domain)
                    .where(ConversationInsightORM.insight_type == "decision")
                    .order_by(ConversationInsightORM.created_at.desc())
                    .limit(5)
                )
            ).scalars().all()

        # Ground supporting examples ONLY in real persisted history (never fabricate)
        examples: list[str] = []
        for ep in ep_rows[:4]:
            examples.append(
                f"Episode [{ep.domain}]: '{ep.situation[:120]}' -> chose '{ep.decision[:120]}'"
                + (f" (risk: {ep.risk_considered[:80]})" if ep.risk_considered else "")
            )
        for ins in ins_rows[:3]:
            examples.append(f"Historical decision insight [{ins.domain}]: {ins.title} — {ins.summary[:120]}")

        dec_patterns = list(sim_ctx.get("decision_making_patterns") or [])
        dom_profile = sim_ctx.get("domain_profile") or {}
        dom_dec_patterns = list(dom_profile.get("decision_patterns") or []) if isinstance(dom_profile, dict) else []
        for pat in [*dom_dec_patterns[:3], *dec_patterns[:3]]:
            label = pat.get("label", "")
            excerpts = pat.get("supporting_excerpts") or []
            ex_txt = f" (evidence: \"{excerpts[0][:100]}\")" if excerpts else ""
            if label:
                examples.append(f"Validated pattern [{pat.get('domain', norm_domain)}]: {label}{ex_txt}")

        missing_info: list[str] = []
        if not ep_rows and not ins_rows:
            missing_info.append(
                f"No prior recorded decision episodes exist in '{norm_domain}'; relying only on domain knowledge and general PCM patterns."
            )
        missing_info.extend(
            [
                "Exact personal constraints (time horizon, capital/resource stakes, and reversibility) for this specific scenario.",
                "Any new priorities or risk limits Srivan holds here that differ from past turns.",
            ]
        )

        uncertainties: list[str] = [
            "This is a probabilistic Cognitive Twin simulation—not a confirmed decision or guarantee.",
            *[str(u) for u in (sim_ctx.get("uncertainties") or [])[:3]],
        ]

        # Build deterministic evidence-grounded baseline prediction
        criteria_parts: list[str] = []
        if dom_knowledge:
            criteria_parts.append(
                f"domain background in {norm_domain} ({', '.join(k['title'] for k in dom_knowledge[:2])})"
            )
        if ep_rows:
            criteria_parts.append(
                f"precedent from {len(ep_rows)} past {norm_domain} decision episode(s)"
            )
        if dom_dec_patterns or dec_patterns:
            top_pats = [p["label"] for p in [*dom_dec_patterns, *dec_patterns][:2] if p.get("label")]
            if top_pats:
                criteria_parts.append(f"validated patterns ({', '.join(top_pats)})")

        if criteria_parts:
            predicted_approach = (
                f"Based on {', '.join(criteria_parts)}, Srivan would likely first clarify the core mechanics, "
                f"weigh concrete risk vs expected ROI/downside limits before committing, and prefer verifiable evidence over hype "
                f"for '{payload.scenario[:140]}'."
            )
        else:
            predicted_approach = (
                f"Insufficient domain-specific decision history in '{norm_domain}' to strongly predict a unique style. "
                f"Tentatively, Srivan would likely seek root-cause clarity, bound downside risk, and compare practical alternatives "
                f"before deciding on '{payload.scenario[:140]}'."
            )

        alternatives = [
            "Structured staged commitment: run a small reversible test or paper validation before full commitment.",
            "Pass / defer decision if downside risk or opportunity cost outweighs verifiable ROI.",
            "Long-term asymmetric bet if downside is strictly capped and evidence aligns.",
        ]

        if payload.use_llm and self.ollama is not None:
            try:
                llm_resp = await self.ollama.chat_step(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are Ruru's Cognitive Twin simulator for Srivan. Predict Srivan's likely decision approach "
                                "ONLY from the supplied real episodes, domain knowledge, and PCM context. NEVER invent past decisions. "
                                "Return strict JSON: {\"predicted_approach\": \"...\", \"alternatives\": [\"...\"]}."
                            ),
                        },
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "domain": norm_domain,
                                    "scenario": payload.scenario[:1200],
                                    "real_examples": examples[:6],
                                    "domain_knowledge": [k["content"] for k in dom_knowledge[:4]],
                                    "uncertainties": uncertainties[:3],
                                }
                            ),
                        },
                    ],
                    tools=None,
                    temperature=0.2,
                    timeout_override=60.0,
                )
                parsed = _parse_json_object(str(llm_resp.get("message", {}).get("content", "") or ""))
                if parsed and isinstance(parsed.get("predicted_approach"), str) and len(parsed["predicted_approach"].strip()) >= 20:
                    predicted_approach = parsed["predicted_approach"].strip()[:1800]
                if parsed and isinstance(parsed.get("alternatives"), list):
                    clean_alts = [str(a).strip()[:240] for a in parsed["alternatives"] if str(a).strip()][:4]
                    if clean_alts:
                        alternatives = clean_alts
            except Exception as exc:
                logger.debug("CognitiveTwin optional LLM synthesis skipped cleanly (%s)", type(exc).__name__)

        # Conservative calibrated confidence proportional to real evidence in THIS domain
        raw_conf = 0.25 + 0.12 * min(3, len(ep_rows)) + 0.08 * min(3, len(dom_dec_patterns) + len(dec_patterns)) + 0.05 * min(2, len(dom_knowledge))
        confidence = round(min(0.85, max(0.20, raw_conf)), 3)

        now = utc_now()
        pred_row = DecisionPredictionORM(
            id=str(uuid.uuid4()),
            domain=norm_domain,
            scenario=payload.scenario.strip()[:3000],
            predicted_approach=predicted_approach,
            supporting_examples_json=json.dumps(examples[:8]),
            alternatives_json=json.dumps(alternatives[:5]),
            uncertainties_json=json.dumps(uncertainties[:6]),
            missing_information_json=json.dumps(missing_info[:6]),
            confidence=confidence,
            pcm_version=pcm_version,
            created_at=now,
        )
        async with self.db.session() as session:
            session.add(pred_row)

        return _prediction_to_response(pred_row)

    async def compare_prediction_to_actual(
        self,
        prediction_id: str,
        payload: TwinCompareActualRequest,
    ) -> DecisionPredictionResponse | None:
        """Compare a previous Cognitive Twin prediction against Srivan's actual decision for calibration."""
        async with self.db.session() as session:
            row = await session.get(DecisionPredictionORM, prediction_id)
            if row is None:
                return None

            pred_norm = " ".join(row.predicted_approach.lower().split())
            act_norm = " ".join(payload.actual_decision.lower().split())
            seq_ratio = SequenceMatcher(None, pred_norm, act_norm).ratio()

            pred_tokens = set(re.findall(r"[a-z0-9]{4,}", pred_norm))
            act_tokens = set(re.findall(r"[a-z0-9]{4,}", act_norm))
            overlap = len(pred_tokens & act_tokens) / max(1, min(len(pred_tokens), len(act_tokens)))
            similarity = max(seq_ratio, overlap * 0.85)
            pred_error = round(max(0.0, min(1.0, 1.0 - similarity)), 3)
            matched = similarity >= 0.35

            diff_summary = (
                f"{'Aligned' if matched else 'Diverged'} (similarity={round(similarity * 100)}%, error={round(pred_error * 100)}%). "
                + (
                    f"User explanation: {payload.user_explanation.strip()[:300]}"
                    if payload.user_explanation
                    else "Recorded actual decision without modifying historical profile evidence."
                )
            )

            now = utc_now()
            row.actual_decision = payload.actual_decision.strip()[:1500]
            row.actual_outcome = payload.actual_outcome.strip()[:1000] if payload.actual_outcome else None
            row.user_explanation = payload.user_explanation.strip()[:1500] if payload.user_explanation else None
            row.differences_summary = diff_summary
            row.prediction_error = pred_error
            row.calibration_match = matched
            row.compared_at = now

            # Also record actual decision as a grounded DecisionEpisode (never altering historical predictions)
            session.add(
                DecisionEpisodeORM(
                    id=str(uuid.uuid4()),
                    domain=row.domain,
                    situation=row.scenario[:2000],
                    decision=row.actual_decision,
                    user_stated_reasons=row.user_explanation or "",
                    actual_outcome=row.actual_outcome,
                    evidence_refs_json=json.dumps([f"prediction:{row.id}"]),
                    created_at=now,
                    updated_at=now,
                )
            )

        return _prediction_to_response(row)

    async def get_calibration_metrics(self) -> TwinCalibrationResponse:
        """Compute honest Cognitive Twin calibration metrics across compared predictions."""
        async with self.db.session() as session:
            rows = (
                await session.execute(
                    select(DecisionPredictionORM).order_by(DecisionPredictionORM.created_at.desc())
                )
            ).scalars().all()

        if not rows:
            return TwinCalibrationResponse()

        compared = [r for r in rows if r.compared_at is not None]
        matched = [r for r in compared if r.calibration_match]
        mean_conf = round(sum(float(r.confidence) for r in rows) / len(rows), 3)
        acc = round(len(matched) / len(compared), 3) if compared else None
        mean_err = (
            round(sum(float(r.prediction_error or 0.0) for r in compared) / len(compared), 3)
            if compared
            else None
        )
        comp_conf = round(sum(float(r.confidence) for r in compared) / len(compared), 3) if compared else None
        gap = round((comp_conf - acc), 3) if (comp_conf is not None and acc is not None) else None

        by_dom: dict[str, dict[str, float | int]] = {}
        for r in rows:
            b = by_dom.setdefault(r.domain, {"total": 0, "compared": 0, "matched": 0})
            b["total"] = int(b["total"]) + 1
            if r.compared_at is not None:
                b["compared"] = int(b["compared"]) + 1
                if r.calibration_match:
                    b["matched"] = int(b["matched"]) + 1

        return TwinCalibrationResponse(
            total_predictions=len(rows),
            compared_count=len(compared),
            matched_count=len(matched),
            accuracy_rate=acc,
            mean_confidence=mean_conf,
            mean_error=mean_err,
            calibration_gap=gap,
            by_domain=by_dom,
        )

    def format_simulation_reply(self, pred: DecisionPredictionResponse) -> str:
        """Render a clear chat response separating prediction, real historical evidence, and uncertainty."""
        ex_block = (
            "\n".join(f"- {ex}" for ex in pred.supporting_historical_examples)
            if pred.supporting_historical_examples
            else "- No recorded decision episodes in this domain yet (baseline patterns only)."
        )
        alt_block = "\n".join(f"- {alt}" for alt in pred.alternative_possible_approaches)
        unc_block = "\n".join(f"- {u}" for u in [*pred.uncertainties, *pred.missing_information][:4])
        return (
            f"### Cognitive Twin Simulation ({pred.domain} • Confidence {round(pred.confidence * 100)}% • PCM v{pred.pcm_version})\n\n"
            f"> *Note: This is an evidence-backed simulation of how you might approach this decision — not a stated fact or guarantee.*\n\n"
            f"**Predicted Approach:**\n{pred.predicted_approach}\n\n"
            f"**Grounded Supporting Evidence:**\n{ex_block}\n\n"
            f"**Alternative Possible Approaches:**\n{alt_block}\n\n"
            f"**Uncertainties & Missing Information:**\n{unc_block}"
        )
