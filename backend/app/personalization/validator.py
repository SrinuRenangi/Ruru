"""Application-side validation rules gating cognitive profile promotion and confidence."""

from __future__ import annotations

from dataclasses import dataclass

from app.personalization.schemas import BIAS_CATEGORIES, CandidateObservation, ObservationStatus


@dataclass(frozen=True)
class ValidationDecision:
    """Result of validating a candidate observation against existing profile state."""

    accepted: bool
    new_status: ObservationStatus
    new_confidence: float
    new_evidence_count: int
    new_contradiction_count: int
    merged_domains: list[str]
    record_evidence: bool
    reason: str


class ProfileValidator:
    """Deterministic validator ensuring LLMs never unilaterally declare permanent traits or biases."""

    def validate_candidate(
        self,
        *,
        candidate: CandidateObservation,
        existing_status: ObservationStatus | None,
        existing_confidence: float | None,
        existing_evidence_count: int,
        existing_contradiction_count: int,
        existing_domains: list[str],
        distinct_supporting_conversations: int,
        is_new_conversation_evidence: bool,
        is_discovery_session: bool = False,
    ) -> ValidationDecision:
        """Compute updated confidence, status, and whether to record the candidate."""
        merged_domains = list(dict.fromkeys([*(existing_domains or []), *candidate.domains]))[:8]

        # Rule 1: User-rejected observations must never be overwritten or resurrected automatically.
        if existing_status == "rejected":
            return ValidationDecision(
                accepted=False,
                new_status="rejected",
                new_confidence=0.0,
                new_evidence_count=existing_evidence_count,
                new_contradiction_count=existing_contradiction_count,
                merged_domains=existing_domains or ["general"],
                record_evidence=False,
                reason="Observation was explicitly rejected by the user.",
            )

        is_bias = candidate.category in BIAS_CATEGORIES
        is_contradiction = candidate.signal_type == "contradicting"

        # New unseen observation (not seeded and not present yet)
        if existing_status is None:
            if is_contradiction:
                return ValidationDecision(
                    accepted=False,
                    new_status="tentative",
                    new_confidence=0.0,
                    new_evidence_count=0,
                    new_contradiction_count=0,
                    merged_domains=merged_domains,
                    record_evidence=False,
                    reason="Ignored standalone contradiction with no prior observation.",
                )

            # Single message NEVER establishes a permanent trait or cognitive bias.
            initial_conf = 0.28 if is_bias else 0.36
            return ValidationDecision(
                accepted=True,
                new_status="tentative",
                new_confidence=initial_conf,
                new_evidence_count=1,
                new_contradiction_count=0,
                merged_domains=merged_domains,
                record_evidence=True,
                reason="Created tentative observation from single-interaction evidence.",
            )

        # Existing observation update
        base_conf = float(existing_confidence if existing_confidence is not None else 0.4)
        new_supp = existing_evidence_count + (0 if is_contradiction else 1)
        new_contra = existing_contradiction_count + (1 if is_contradiction else 0)

        if is_contradiction:
            # Rule 2: User-confirmed status stays confirmed, though contradicting evidence is retained.
            if existing_status == "user_confirmed":
                return ValidationDecision(
                    accepted=True,
                    new_status="user_confirmed",
                    new_confidence=max(0.75, round(base_conf - 0.05, 3)),
                    new_evidence_count=new_supp,
                    new_contradiction_count=new_contra,
                    merged_domains=merged_domains,
                    record_evidence=True,
                    reason="Recorded counterexample while respecting user_confirmed status.",
                )

            decayed = round(max(0.15, base_conf - 0.12), 3)
            # Downgrade repeated -> tentative if contradictions outweigh or match support
            demote = existing_status == "repeated" and new_contra >= new_supp
            next_status: ObservationStatus = "tentative" if demote else existing_status
            return ValidationDecision(
                accepted=True,
                new_status=next_status,
                new_confidence=decayed,
                new_evidence_count=new_supp,
                new_contradiction_count=new_contra,
                merged_domains=merged_domains,
                record_evidence=True,
                reason="Recorded contradicting evidence and attenuated confidence.",
            )

        # Supporting signal on existing observation
        if existing_status == "user_confirmed":
            return ValidationDecision(
                accepted=True,
                new_status="user_confirmed",
                new_confidence=round(min(0.99, max(0.9, base_conf + 0.02)), 3),
                new_evidence_count=new_supp,
                new_contradiction_count=new_contra,
                merged_domains=merged_domains,
                record_evidence=True,
                reason="Reinforced user_confirmed observation with additional evidence.",
            )

        effective_distinct_convs = distinct_supporting_conversations + (
            1 if is_new_conversation_evidence else 0
        )

        # Rule 3: Repeated promotion requires independent conversations and net positive support.
        # Within Guided Discovery sessions, potential biases ALWAYS stay tentative until multi-session proof or user validation.
        required_convs = 2
        required_evidence = 2 if not is_bias else 3
        can_promote = (
            not (is_discovery_session and is_bias)
            and effective_distinct_convs >= required_convs
            and new_supp >= required_evidence
            and new_supp > new_contra
        )

        if can_promote:
            next_status = "repeated"
            conf_cap = 0.85 if is_bias else 0.90
            next_conf = round(min(conf_cap, max(0.66, base_conf + 0.12)), 3)
            reason = (
                f"Promoted to repeated after {new_supp} supporting observations across "
                f"{effective_distinct_convs} independent conversations."
            )
        else:
            next_status = existing_status
            # Keep single-conversation or counterbalanced observations conservatively capped
            cap = 0.58 if existing_status == "seeded_hypothesis" else 0.52
            step = 0.06 if is_new_conversation_evidence else 0.02
            next_conf = round(min(cap, base_conf + step), 3)
            reason = (
                "Retained status below repeated threshold (requires multi-conversation support)."
            )

        return ValidationDecision(
            accepted=True,
            new_status=next_status,
            new_confidence=next_conf,
            new_evidence_count=new_supp,
            new_contradiction_count=new_contra,
            merged_domains=merged_domains,
            record_evidence=True,
            reason=reason,
        )
