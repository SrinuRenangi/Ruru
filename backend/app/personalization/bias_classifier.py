"""Bias Classification Engine separating preferences/patterns from true cognitive biases."""

from __future__ import annotations

import re

from app.personalization.schemas import CandidateObservation, ObservationCategory

_PREFERENCE_PHRASES_RE = re.compile(
    r"\b(prefers?|simplicity|concise|brief|detailed|practical|hands[- ]on|"
    r"structure[- ]first|why[- ]first|example|format|tone|style|direct|step[- ]by[- ]step|"
    r"swing trading|day trading|strategy)\b",
    re.IGNORECASE,
)

_EXPERIENCE_PHRASES_RE = re.compile(
    r"\b(\d+\s*(?:\+\s*)?(?:years?|yrs?|months?)\s+(?:of\s+)?(?:[a-z0-9 /&+-]{1,35}\s+)?experience|"
    r"experience (?:in|with)|works? with|specializ(?:e|es|ing) in|skilled in|proficient in)\b",
    re.IGNORECASE,
)

_KNOWN_BIAS_MARKERS_RE = re.compile(
    r"\b(confirmation bias|anchoring|availability|framing effect|loss aversion|"
    r"disposition effect|sunk[- ]cost|escalation of commitment|planning fallacy|"
    r"optimism bias|overconfidence|status quo bias|hindsight bias|outcome bias|"
    r"ambiguity aversion|recency bias|survivorship bias|holding losing positions)\b",
    re.IGNORECASE,
)

_DIAGNOSTIC_CLAIMS_RE = re.compile(
    r"\b(user (?:definitely |clearly )?suffers from|diagnosed with|clinically|"
    r"confirmed bias in|always exhibits)\b",
    re.IGNORECASE,
)

_RISK_MANAGEMENT_RE = re.compile(
    r"\b(risk management|position sizing|stop[- ]loss|capital preservation|drawdown limit|hedg\w*|risk[- ]reward)\b",
    re.IGNORECASE,
)
_LOSS_AVERSION_EVIDENCE_RE = re.compile(
    r"(?<!without\s)(?<!no\s)(?<!not\s)\b(loss aversion|afraid of realizing losses|holds? losing positions?|"
    r"refuses? to cut losses|fears? any loss irrationally)\b",
    re.IGNORECASE,
)

_ROI_VALUE_RE = re.compile(
    r"\b(roi|return on investment|unit economics|realistic returns?|profitability|cost[- ]benefit|expected value)\b",
    re.IGNORECASE,
)

_ADAPTIVE_EVIDENCE_UPDATE_RE = re.compile(
    r"\b(changed (?:my|their) mind|updated (?:my|their) view|revised after evidence|"
    r"walked away from|rejected (?:an|the) opportunity|realistic decision)\b",
    re.IGNORECASE,
)

_RISK_TOLERANCE_RE = re.compile(
    r"\b(risk[- ]toleran\w*|high[- ]risk|calculated risk|willing to take risks?|risk appetite)\b",
    re.IGNORECASE,
)
_OVERCONFIDENCE_EVIDENCE_RE = re.compile(
    r"(?<!without\s)(?<!no\s)(?<!not\s)\b(overestimat\w+|blindly certain|ignores? warnings?|overconfiden\w*|dismisses? risk)\b",
    re.IGNORECASE,
)

_PERSISTENCE_RE = re.compile(
    r"\b(persisten\w*|determined|consistent|long[- ]term commitment|keeps? trying)\b",
    re.IGNORECASE,
)
_SUNK_COST_EVIDENCE_RE = re.compile(
    r"(?<!without\s)(?<!no\s)(?<!not\s)\b(sunk[- ]cost|already invested|can(?:'t| not) quit now|throwing good money|holding losing positions?)\b",
    re.IGNORECASE,
)

_STRONG_OPINION_RE = re.compile(
    r"\b(strong opinion|firm view|assertive|decisive|conviction)\b",
    re.IGNORECASE,
)
_CONFIRMATION_EVIDENCE_RE = re.compile(
    r"(?<!without\s)(?<!no\s)(?<!not\s)\b(confirmation bias|ignores? counterevidence|seeks? only confirming|cherry[- ]picks?|dismisses? opposing)\b",
    re.IGNORECASE,
)

_HIGH_EFFORT_RE = re.compile(
    r"\b(high effort|hard[- ]working|dedicated|work ethic|deep focus|intense effort)\b",
    re.IGNORECASE,
)
_OBSESSION_EVIDENCE_RE = re.compile(
    r"(?<!without\s)(?<!no\s)(?<!not\s)\b(compulsive|unable to stop|harmful obsession|pathological)\b",
    re.IGNORECASE,
)

_BARE_CATEGORY_SLUGS: frozenset[str] = frozenset(
    {
        "identity",
        "decision_bias",
        "cognitive_bias",
        "behavioral_pattern",
        "behavioural_pattern",
        "reasoning_pattern",
        "domain_experience",
        "domain_expertise",
        "domain_preference",
        "communication_preference",
        "learning_preference",
        "risk_tendency",
        "domain_tendency",
        "observation",
        "fact",
    }
)

DOMAIN_ALIASES: dict[str, str] = {
    "software": "software_engineering",
    "software_dev": "software_engineering",
    "software_development": "software_engineering",
    "programming": "technology",
    "tech": "technology",
    "ai": "ai_ml",
    "ml": "ai_ml",
    "machine_learning": "ai_ml",
    "artificial_intelligence": "ai_ml",
    "agentic": "agentic_ai",
    "news": "news_current_affairs",
    "current_affairs": "news_current_affairs",
    "startup": "entrepreneurship",
    "startups": "entrepreneurship",
    "marketing": "digital_marketing",
    "design": "creative_design",
    "creative_work": "creative_design",
    "decision_making": "personal_decision_making",
}


class BiasClassificationEngine:
    """Validates and normalizes observation categories without mistaking experience/preferences for biases."""

    @staticmethod
    def slugify(raw: str) -> str:
        cleaned = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
        mapped = DOMAIN_ALIASES.get(cleaned, cleaned)
        return mapped[:96] or "observation"

    @staticmethod
    def is_bare_category_slug(raw: str) -> bool:
        cleaned = re.sub(r"[^a-z0-9]+", "_", (raw or "").strip().lower()).strip("_")
        return cleaned in _BARE_CATEGORY_SLUGS

    @staticmethod
    def normalize_knowledge_key(raw: str) -> str:
        cleaned = re.sub(r"[^a-z0-9.]+", "_", raw.strip().lower()).strip("_.")
        cleaned = re.sub(r"\.{2,}", ".", cleaned)
        return cleaned[:115] or "fact"

    def classify_candidate(self, candidate: CandidateObservation) -> CandidateObservation:
        """Enforce non-diagnostic wording and separate experience/preferences from cognitive biases."""
        normalized_slug = self.slugify(candidate.slug or candidate.label)
        category: ObservationCategory = candidate.category
        text_blob = f"{candidate.label} {candidate.description}"

        # Ordinary experience, expertise, preferences, or benign traits must NEVER be misclassified as cognitive biases
        evidence_blob = f"{candidate.label} {candidate.description} {candidate.rationale} {candidate.excerpt}"
        if category in ("cognitive_bias", "decision_bias"):
            if _EXPERIENCE_PHRASES_RE.search(text_blob) and not _KNOWN_BIAS_MARKERS_RE.search(text_blob):
                category = "domain_experience"
            elif _PREFERENCE_PHRASES_RE.search(text_blob) and not _KNOWN_BIAS_MARKERS_RE.search(text_blob):
                if any(w in text_blob.lower() for w in ("trading", "strategy", "framework", "architecture")):
                    category = "domain_preference"
                elif any(w in text_blob.lower() for w in ("learn", "practical", "structure")):
                    category = "learning_preference"
                else:
                    category = "communication_preference"
            elif (
                "loss_aversion" in normalized_slug or _RISK_MANAGEMENT_RE.search(evidence_blob)
            ) and not _LOSS_AVERSION_EVIDENCE_RE.search(evidence_blob):
                category = "reasoning_pattern"
                if "loss_aversion" in normalized_slug:
                    normalized_slug = "structured_risk_management"
            elif (
                any(m in normalized_slug for m in ("greed", "overconfidence"))
                and _ROI_VALUE_RE.search(evidence_blob)
                and not _OVERCONFIDENCE_EVIDENCE_RE.search(evidence_blob)
            ):
                category = "personal_value"
                normalized_slug = "roi_and_expected_value_focus"
            elif (
                "overconfidence" in normalized_slug or _RISK_TOLERANCE_RE.search(evidence_blob)
            ) and not _OVERCONFIDENCE_EVIDENCE_RE.search(evidence_blob):
                category = "risk_tendency"
                if "overconfidence" in normalized_slug:
                    normalized_slug = "risk_tolerance_tendency"
            elif (
                any(m in normalized_slug for m in ("sunk_cost", "escalation_of_commitment"))
                or _PERSISTENCE_RE.search(evidence_blob)
            ) and not _SUNK_COST_EVIDENCE_RE.search(evidence_blob):
                category = "behavioral_pattern"
                if "sunk_cost" in normalized_slug or "escalation" in normalized_slug:
                    normalized_slug = "goal_persistence_pattern"
            elif (
                "confirmation_bias" in normalized_slug or _STRONG_OPINION_RE.search(evidence_blob)
            ) and not _CONFIRMATION_EVIDENCE_RE.search(evidence_blob):
                category = "reasoning_pattern"
                if "confirmation_bias" in normalized_slug:
                    normalized_slug = "decisive_conviction_style"
            elif (
                "obsession" in normalized_slug or _HIGH_EFFORT_RE.search(evidence_blob)
            ) and not _OBSESSION_EVIDENCE_RE.search(evidence_blob):
                category = "behavioral_pattern"
                if "obsession" in normalized_slug:
                    normalized_slug = "high_effort_commitment"
            elif _ADAPTIVE_EVIDENCE_UPDATE_RE.search(evidence_blob) and not _KNOWN_BIAS_MARKERS_RE.search(text_blob):
                category = "reasoning_pattern"

        # Neutralize diagnostic/absolute phrasing into hedged evidence-based language
        desc = _DIAGNOSTIC_CLAIMS_RE.sub("Shows a recurring tendency toward", candidate.description).strip()
        if category in ("cognitive_bias", "decision_bias") and not any(
            hedge in desc.lower() for hedge in ("possible", "potential", "may ", "tendency", "suggest")
        ):
            desc = f"Possible tendency: {desc[0].lower() + desc[1:] if len(desc) > 1 else desc}"

        clean_domains = []
        for d in candidate.domains:
            norm_d = self.slugify(d)
            if norm_d and norm_d not in clean_domains:
                clean_domains.append(norm_d)
        if not clean_domains:
            clean_domains = ["general"]

        return CandidateObservation(
            slug=normalized_slug,
            category=category,
            label=candidate.label.strip()[:180],
            description=desc[:800],
            domains=clean_domains[:6],
            signal_type=candidate.signal_type,
            excerpt=candidate.excerpt.strip()[:350],
            rationale=candidate.rationale.strip()[:500],
        )
