"""Pydantic schemas and strict taxonomies for Personal Cognitive Intelligence (PCI)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ObservationCategory = Literal[
    "identity",
    "domain_experience",
    "domain_expertise",
    "domain_preference",
    "personal_value",
    "behavioral_pattern",
    "behavioural_pattern",
    "reasoning_pattern",
    "cognitive_bias",
    "decision_bias",
    "communication_preference",
    "learning_preference",
    "risk_tendency",
    "domain_tendency",
]

KnowledgeCategory = Literal[
    "identity",
    "domain_experience",
    "domain_expertise",
    "domain_preference",
    "communication_preference",
    "learning_preference",
    "domain_knowledge",
    "domain_interest",
    "domain_learning",
    "domain_project",
]

ProficiencyTier = Literal[
    "interest",
    "learning",
    "theoretical_knowledge",
    "practical_experience",
    "professional_experience",
    "expertise",
    "preference",
    "unknown",
]

KnowledgeScope = Literal["global", "domain", "conversation"]

KnowledgeSourceType = Literal[
    "explicit_user_statement",
    "user_reported",
    "user_explicit",
    "inferred",
]

EXPLICIT_TRUSTED_SOURCES: frozenset[str] = frozenset(
    {"explicit_user_statement", "user_reported", "user_explicit"}
)

ObservationStatus = Literal[
    "seeded_hypothesis",
    "tentative",
    "repeated",
    "user_confirmed",
    "rejected",
    "needs_review",
    "archived",
]

InsightType = Literal[
    "project",
    "decision",
    "problem",
    "solution",
    "goal",
    "experience",
    "preference",
]

EvidenceType = Literal[
    "supporting",
    "contradicting",
    "user_feedback",
    "seeded",
]

FeedbackType = Literal[
    "helpful",
    "unhelpful",
    "too_detailed",
    "too_brief",
    "correction",
    "confirm_observation",
    "reject_observation",
    "preference_edit",
]

PreferredDepth = Literal["concise", "balanced", "detailed"]
ChallengeOpenness = Literal["low", "medium", "high"]

BIAS_CATEGORIES: frozenset[str] = frozenset({"cognitive_bias", "decision_bias"})


class CandidateObservation(BaseModel):
    """Proposed observation or contradiction extracted by PatternExtractor before validation."""

    slug: str = Field(..., min_length=2, max_length=100)
    category: ObservationCategory
    label: str = Field(..., min_length=3, max_length=180)
    description: str = Field(..., min_length=5, max_length=800)
    domains: list[str] = Field(default_factory=lambda: ["general"])
    signal_type: Literal["supporting", "contradicting"] = "supporting"
    excerpt: str = Field(default="", max_length=350)
    rationale: str = Field(default="", max_length=500)


class CandidateKnowledge(BaseModel):
    """Proposed stable personal/project knowledge item extracted from conversation."""

    key: str = Field(..., min_length=2, max_length=120)
    category: KnowledgeCategory = "domain_knowledge"
    domain: str = Field(default="general", max_length=48)
    title: str = Field(..., min_length=2, max_length=200)
    value: str = Field(default="", max_length=500)
    content: str = Field(..., min_length=2, max_length=1000)
    scope: KnowledgeScope = "domain"
    proficiency_tier: ProficiencyTier = "unknown"


class EvidenceRecordResponse(BaseModel):
    id: str
    observation_id: str
    conversation_id: str | None = None
    message_id: str | None = None
    evidence_type: EvidenceType
    domain: str
    discovery_session_id: str | None = None
    source_role: str = "user"
    source_hash: str = ""
    excerpt: str
    rationale: str
    created_at: str


class ObservationResponse(BaseModel):
    id: str
    slug: str
    category: ObservationCategory
    label: str
    description: str
    domains: list[str]
    confidence: float
    status: ObservationStatus
    review_reason: str | None = None
    extraction_method: str = "pci_v1"
    discovery_session_id: str | None = None
    evidence_count: int
    contradiction_count: int
    is_bias_category: bool
    first_observed_at: str
    last_observed_at: str
    last_confirmed_at: str | None = None
    temporal_state: Literal["current", "historical", "unknown", "superseded"] = "current"
    temporal_note: str | None = None
    created_at: str
    updated_at: str
    evidence: list[EvidenceRecordResponse] = Field(default_factory=list)


class PersonalKnowledgeResponse(BaseModel):
    id: str
    key: str
    category: str
    domain: str
    title: str
    value: str
    content: str
    source_type: str
    scope: str
    confidence: float
    status: str
    proficiency_tier: ProficiencyTier = "unknown"
    validation_status: str = "unverified"
    evidence_count: int = 1
    contradiction_count: int = 0
    last_reviewed_at: str | None = None
    review_reason: str | None = None
    conversation_id: str | None = None
    message_id: str | None = None
    created_at: str
    updated_at: str


class UserProfileResponse(BaseModel):
    version: int
    initial_seeded: bool
    summary: str
    preferred_depth: PreferredDepth
    technical_level: str
    challenge_openness: ChallengeOpenness
    learning_paused: bool = False
    communication_style: dict[str, str] = Field(default_factory=dict)
    observation_counts_by_status: dict[str, int] = Field(default_factory=dict)
    observation_counts_by_category: dict[str, int] = Field(default_factory=dict)
    personal_knowledge: list[PersonalKnowledgeResponse] = Field(default_factory=list)
    created_at: str
    updated_at: str


class ProfileVersionResponse(BaseModel):
    id: str
    version_number: int
    change_summary: str
    changed_by: str
    snapshot: dict[str, object] = Field(default_factory=dict)
    created_at: str


class ObservationPatchRequest(BaseModel):
    """User action to confirm, reject, or correct a cognitive observation."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["confirm", "reject", "correct"]
    label: str | None = Field(default=None, min_length=3, max_length=180)
    description: str | None = Field(default=None, min_length=5, max_length=800)
    category: ObservationCategory | None = None
    domains: list[str] | None = None
    comment: str | None = Field(default=None, max_length=500)


class ProfileFeedbackRequest(BaseModel):
    """Accepts answer rating, length preference, or profile correction feedback."""

    model_config = ConfigDict(extra="forbid")

    feedback_type: FeedbackType
    conversation_id: str | None = Field(default=None, max_length=64)
    message_id: str | None = Field(default=None, max_length=64)
    observation_id: str | None = Field(default=None, max_length=64)
    preferred_depth: PreferredDepth | None = None
    challenge_openness: ChallengeOpenness | None = None
    technical_level: str | None = Field(default=None, max_length=32)
    comment: str | None = Field(default=None, max_length=800)

    @field_validator("comment")
    @classmethod
    def clean_comment(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip()
        return cleaned or None


class ManualKnowledgeCreateRequest(BaseModel):
    """User-submitted personal fact, experience, expertise, or domain preference."""

    model_config = ConfigDict(extra="forbid")

    key: str | None = Field(default=None, max_length=120)
    category: KnowledgeCategory
    domain: str = Field(default="general", min_length=2, max_length=48)
    title: str = Field(..., min_length=2, max_length=180)
    value: str = Field(..., min_length=1, max_length=500)
    content: str | None = Field(default=None, max_length=1000)
    scope: KnowledgeScope | None = None


class ManualKnowledgePatchRequest(BaseModel):
    """Edit an existing manually reported or persisted knowledge entry."""

    model_config = ConfigDict(extra="forbid")

    category: KnowledgeCategory | None = None
    domain: str | None = Field(default=None, min_length=2, max_length=48)
    title: str | None = Field(default=None, min_length=2, max_length=180)
    value: str | None = Field(default=None, min_length=1, max_length=500)
    content: str | None = Field(default=None, min_length=2, max_length=1000)
    scope: KnowledgeScope | None = None


class ManualObservationCreateRequest(BaseModel):
    """User-submitted self-reported behavioural pattern, reasoning pattern, or possible bias."""

    model_config = ConfigDict(extra="forbid")

    category: ObservationCategory
    label: str = Field(..., min_length=3, max_length=180)
    description: str = Field(..., min_length=5, max_length=800)
    domains: list[str] = Field(default_factory=lambda: ["general"])
    confirmed: bool = True


class DomainProfileSummaryResponse(BaseModel):
    """Structured per-domain separation of knowledge, experience, expertise, preferences, projects, and biases."""

    domain: str
    display_name: str = ""
    parent_domain: str | None = None
    child_domains: list[str] = Field(default_factory=list)
    description: str = ""
    related_subjects: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    validation_status: str = "unknown"
    is_dynamic: bool = False
    first_observed_at: str | None = None
    last_observed_at: str | None = None
    last_reviewed_at: str | None = None
    supporting_evidence_count: int = 0
    contradictory_evidence_count: int = 0
    interests: list[PersonalKnowledgeResponse] = Field(default_factory=list)
    learning_topics: list[PersonalKnowledgeResponse] = Field(default_factory=list)
    theoretical_knowledge: list[PersonalKnowledgeResponse] = Field(default_factory=list)
    skills: list[PersonalKnowledgeResponse] = Field(default_factory=list)
    practical_experience: list[PersonalKnowledgeResponse] = Field(default_factory=list)
    professional_experience: list[PersonalKnowledgeResponse] = Field(default_factory=list)
    experience: list[PersonalKnowledgeResponse] = Field(default_factory=list)
    expertise: list[PersonalKnowledgeResponse] = Field(default_factory=list)
    preferences: list[PersonalKnowledgeResponse] = Field(default_factory=list)
    knowledge: list[PersonalKnowledgeResponse] = Field(default_factory=list)
    projects: list[ConversationInsightResponse] = Field(default_factory=list)
    goals: list[ConversationInsightResponse] = Field(default_factory=list)
    decisions: list[ConversationInsightResponse] = Field(default_factory=list)
    behavioral_patterns: list[ObservationResponse] = Field(default_factory=list)
    reasoning_patterns: list[ObservationResponse] = Field(default_factory=list)
    potential_biases: list[ObservationResponse] = Field(default_factory=list)


class DomainConsolidationReportResponse(BaseModel):
    domains_processed: int = 0
    dynamic_domains_created: int = 0
    knowledge_items_consolidated: int = 0
    insights_linked: int = 0
    duplicates_skipped: int = 0
    conflicts_flagged: int = 0
    expertise_promotions: int = 0
    profile_version: int | None = None


class LearningMetricsResponse(BaseModel):
    messages_processed: int = 0
    candidates_extracted: int = 0
    candidates_rejected: int = 0
    duplicate_candidates: int = 0
    valid_observations: int = 0
    provisional_observations: int = 0
    contradictions_detected: int = 0
    job_failures: int = 0
    retry_count: int = 0
    pcm_updates: int = 0
    noop_consolidations: int = 0
    total_duration_ms: int = 0
    last_run_at: str | None = None


class LearningJobResponse(BaseModel):
    id: str
    conversation_id: str
    user_message_id: str | None = None
    assistant_message_id: str
    domain: str
    priority: int = 2
    job_type: str = "turn_learning"
    status: str
    attempts: int
    max_attempts: int
    last_error: str | None = None
    result_summary: dict[str, object] = Field(default_factory=dict)
    created_at: str
    updated_at: str
    completed_at: str | None = None


class LearningStatusResponse(BaseModel):
    pending_count: int
    processing_count: int
    completed_count: int
    failed_count: int
    worker_running: bool
    learning_paused: bool = False
    ollama_available: bool | None = None
    latest_pcm_version: int = 0
    last_consolidation_at: str | None = None
    needs_review_count: int = 0
    metrics: LearningMetricsResponse = Field(default_factory=LearningMetricsResponse)
    recent_jobs: list[LearningJobResponse] = Field(default_factory=list)


class CandidateInsight(BaseModel):
    """Provenance-bound historical insight extracted strictly from user-origin turns."""

    insight_type: InsightType
    domain: str = Field(default="general", min_length=2, max_length=48)
    title: str = Field(..., min_length=3, max_length=180)
    summary: str = Field(..., min_length=5, max_length=1000)
    source_excerpt: str = Field(default="", max_length=400)
    source_role: Literal["user"] = "user"
    confidence: float = Field(default=0.72, ge=0.0, le=1.0)


class ConversationInsightResponse(BaseModel):
    id: str
    conversation_id: str
    message_id: str | None = None
    source_role: str
    insight_type: str
    domain: str
    title: str
    summary: str
    source_excerpt: str
    extraction_method: str
    confidence: float
    status: str
    created_at: str
    updated_at: str


class HistoricalSearchHitResponse(BaseModel):
    kind: Literal["insight", "message", "observation_evidence"]
    conversation_id: str
    conversation_title: str | None = None
    message_id: str | None = None
    observation_id: str | None = None
    insight_id: str | None = None
    source_role: str
    domain: str = "general"
    title: str = ""
    snippet: str
    timestamp: str
    score: float = 0.0


class HistoricalSearchResponse(BaseModel):
    query: str
    domain: str | None = None
    total: int
    hits: list[HistoricalSearchHitResponse] = Field(default_factory=list)


class HistoricalIngestionStatusResponse(BaseModel):
    run_id: str | None = None
    status: str
    total_conversations: int = 0
    processed_conversations: int = 0
    total_messages: int = 0
    processed_messages: int = 0
    insights_extracted: int = 0
    facts_extracted: int = 0
    observations_updated: int = 0
    error_count: int = 0
    last_error: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    pending_conversations: int = 0
    completed_conversations: int = 0
    failed_conversations: int = 0
    total_stored_insights: int = 0


class CleanupActionDetail(BaseModel):
    record_type: Literal["observation", "personal_knowledge"]
    record_id: str
    slug_or_key: str
    previous_status: str
    new_status: str
    reason: str


class CleanupReportResponse(BaseModel):
    backup_path: str | None = None
    archived_observations: int = 0
    flagged_observations: int = 0
    archived_knowledge: int = 0
    flagged_knowledge: int = 0
    preserved_user_facts: list[str] = Field(default_factory=list)
    details: list[CleanupActionDetail] = Field(default_factory=list)
    profile_version: int | None = None


class RestoreRecordResponse(BaseModel):
    restored: bool
    record_type: Literal["observation", "personal_knowledge"]
    record_id: str
    previous_status: str | None = None
    restored_status: str
    profile_version: int


DiscoverySessionStatus = Literal["active", "paused", "completed", "cancelled"]
DiscoveryQuestionType = Literal["scenario", "counterexample", "clarification", "summary"]
DiscoveryValidationAction = Literal[
    "confirm",
    "reject",
    "correct",
    "leave_unconfirmed",
    "mark_domain_specific",
    "investigate_more",
]


class DiscoveryStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: str = Field(default="general", min_length=2, max_length=64)
    focus_area: str | None = Field(default=None, max_length=160)
    conversation_id: str | None = Field(default=None, max_length=64)
    target_questions: int = Field(default=4, ge=1, le=8)
    initial_prompt: str | None = Field(default=None, max_length=1000)


class DiscoveryAnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(..., min_length=2, max_length=4000)
    answer_message_id: str | None = Field(default=None, max_length=64)


class DiscoveryControlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["pause", "resume", "complete", "cancel"]


class DiscoveryValidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observation_id: str = Field(..., min_length=3, max_length=64)
    action: DiscoveryValidationAction
    label: str | None = Field(default=None, min_length=3, max_length=180)
    description: str | None = Field(default=None, min_length=5, max_length=800)
    domain: str | None = Field(default=None, min_length=2, max_length=64)
    context_note: str | None = Field(default=None, max_length=600)


class DiscoveryTurnResponse(BaseModel):
    id: str
    session_id: str
    turn_number: int
    question_type: str
    target_hypothesis_slug: str
    question_text: str
    question_message_id: str | None = None
    user_answer_text: str | None = None
    answer_message_id: str | None = None
    reasoning_analysis: dict[str, object] = Field(default_factory=dict)
    created_at: str
    answered_at: str | None = None


class DiscoveryHypothesisState(BaseModel):
    slug: str
    category: str
    label: str
    domain: str
    supporting_turns: int = 0
    contradicting_turns: int = 0
    counterprobe_asked: bool = False
    alternative_interpretations: list[str] = Field(default_factory=list)
    observation_id: str | None = None
    status: str = "tentative"


class DiscoverySummaryResponse(BaseModel):
    headline: str = ""
    candidate_observations: list[ObservationResponse] = Field(default_factory=list)
    supporting_examples: list[str] = Field(default_factory=list)
    contradictory_examples: list[str] = Field(default_factory=list)
    domain_scope: str = "general"
    confidence_notes: str = ""
    alternative_interpretations: list[str] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)


class DiscoverySessionResponse(BaseModel):
    id: str
    conversation_id: str | None = None
    domain: str
    focus_area: str
    status: DiscoverySessionStatus
    target_questions: int
    asked_questions: int
    started_by: str
    last_error: str | None = None
    hypotheses: list[DiscoveryHypothesisState] = Field(default_factory=list)
    turns: list[DiscoveryTurnResponse] = Field(default_factory=list)
    summary: DiscoverySummaryResponse = Field(default_factory=DiscoverySummaryResponse)
    current_question: str | None = None
    created_at: str
    updated_at: str
    completed_at: str | None = None


PCMDimensionName = Literal[
    "reasoning",
    "decision_making",
    "problem_solving",
    "learning",
    "behavioral",
    "cognitive_bias",
]


class PCMFindingItem(BaseModel):
    """Evidence-backed cognitive observation or fact placed inside the Personal Cognitive Model."""

    id: str
    slug: str
    category: str
    label: str
    description: str
    domain: str = "general"
    domains: list[str] = Field(default_factory=lambda: ["general"])
    validation_status: str
    user_confirmed: bool = False
    confidence: float = 0.0
    supporting_count: int = 0
    contradicting_count: int = 0
    independent_situations: int = 0
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    contradicting_evidence_ids: list[str] = Field(default_factory=list)
    supporting_excerpts: list[str] = Field(default_factory=list)
    contradicting_excerpts: list[str] = Field(default_factory=list)
    alternative_interpretations: list[str] = Field(default_factory=list)
    user_feedback_notes: list[str] = Field(default_factory=list)
    first_observed_at: str | None = None
    last_observed_at: str | None = None
    last_confirmed_at: str | None = None
    temporal_state: str = "current"
    temporal_note: str | None = None
    last_reviewed_at: str | None = None


class PCMDimensionSection(BaseModel):
    dimension: PCMDimensionName
    title: str
    summary: str
    confirmed_items: list[PCMFindingItem] = Field(default_factory=list)
    validated_items: list[PCMFindingItem] = Field(default_factory=list)
    provisional_hypotheses: list[PCMFindingItem] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = False


class PCMGeneralProfile(BaseModel):
    """Level 1 cross-domain consolidated cognitive profile."""

    summary: str = ""
    confirmed_identity: list[PersonalKnowledgeResponse] = Field(default_factory=list)
    communication_preferences: dict[str, str] = Field(default_factory=dict)
    reasoning: PCMDimensionSection
    decision_making: PCMDimensionSection
    problem_solving: PCMDimensionSection
    learning: PCMDimensionSection
    behavioral: PCMDimensionSection
    cognitive_biases: PCMDimensionSection
    overall_uncertainties: list[str] = Field(default_factory=list)
    known_insufficiencies: list[str] = Field(default_factory=list)


class PCMDomainCognitiveProfile(BaseModel):
    """Level 2 strictly isolated domain-specific cognitive profile."""

    domain: str
    display_name: str
    parent_domain: str | None = None
    confidence: float = 0.0
    validation_status: str = "tentative"
    reasoning_patterns: list[PCMFindingItem] = Field(default_factory=list)
    decision_patterns: list[PCMFindingItem] = Field(default_factory=list)
    problem_solving_patterns: list[PCMFindingItem] = Field(default_factory=list)
    learning_patterns: list[PCMFindingItem] = Field(default_factory=list)
    behavioral_patterns: list[PCMFindingItem] = Field(default_factory=list)
    potential_biases: list[PCMFindingItem] = Field(default_factory=list)
    provisional_hypotheses: list[PCMFindingItem] = Field(default_factory=list)
    knowledge_highlights: list[PersonalKnowledgeResponse] = Field(default_factory=list)
    projects: list[ConversationInsightResponse] = Field(default_factory=list)
    decisions: list[ConversationInsightResponse] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    last_reviewed_at: str | None = None


class PersonalCognitiveModelResponse(BaseModel):
    """Full versioned Personal Cognitive Model combining Level 1 general & Level 2 domain profiles."""

    version_id: str
    version_number: int
    previous_version_id: str | None = None
    model_hash: str
    consolidation_method: str = "pcm_v1"
    confidence_score: float = 0.0
    summary: str
    general_profile: PCMGeneralProfile
    domain_profiles: dict[str, PCMDomainCognitiveProfile] = Field(default_factory=dict)
    evidence_refs: list[str] = Field(default_factory=list)
    validation_metadata: dict[str, int] = Field(default_factory=dict)
    change_description: str = ""
    triggered_by: str = "manual"
    created_at: str


class PCMVersionSummary(BaseModel):
    version_id: str
    version_number: int
    previous_version_id: str | None = None
    model_hash: str
    summary: str
    change_description: str
    consolidation_method: str
    confidence_score: float
    validation_metadata: dict[str, int] = Field(default_factory=dict)
    triggered_by: str
    created_at: str


class PCMVersionDiffResponse(BaseModel):
    from_version: int
    to_version: int
    added_items: list[str] = Field(default_factory=list)
    removed_items: list[str] = Field(default_factory=list)
    promoted_items: list[str] = Field(default_factory=list)
    status_changes: list[str] = Field(default_factory=list)
    confidence_changes: list[str] = Field(default_factory=list)
    new_evidence_refs: list[str] = Field(default_factory=list)
    change_description: str = ""


class PCMConsolidationStatusResponse(BaseModel):
    latest_version: int = 0
    total_versions: int = 0
    last_consolidated_at: str | None = None
    consolidation_pending: bool = False
    worker_running: bool = False
    last_change_description: str | None = None


class ReasoningPreviewResponse(BaseModel):
    query: str
    domain: str
    task_intent: str
    pcm_version: int = 0
    preferred_depth: str = "balanced"
    challenge_openness: str = "high"
    constructive_challenge_active: bool = False
    suppressed_irrelevant_count: int = 0
    applied_observation_slugs: list[str] = Field(default_factory=list)
    used_knowledge_keys: list[str] = Field(default_factory=list)
    global_identity_keys: list[str] = Field(default_factory=list)
    epistemic_boundaries: dict[str, list[str]] = Field(default_factory=dict)
    prompt_addendum: str = ""


class DecisionEpisodeCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: str = Field(default="general", min_length=2, max_length=48)
    situation: str = Field(..., min_length=5, max_length=2000)
    user_objective: str = Field(default="", max_length=1000)
    constraints: list[str] = Field(default_factory=list, max_length=12)
    available_alternatives: list[str] = Field(default_factory=list, max_length=12)
    decision: str = Field(..., min_length=2, max_length=1500)
    user_stated_reasons: str = Field(default="", max_length=1500)
    risk_considered: str = Field(default="", max_length=1000)
    expected_outcome: str = Field(default="", max_length=1000)
    actual_outcome: str | None = Field(default=None, max_length=1000)
    subsequent_reflection: str | None = Field(default=None, max_length=1500)
    evidence_refs: list[str] = Field(default_factory=list, max_length=15)
    conversation_id: str | None = Field(default=None, max_length=64)


class DecisionEpisodeResponse(BaseModel):
    id: str
    conversation_id: str | None = None
    domain: str
    situation: str
    user_objective: str = ""
    constraints: list[str] = Field(default_factory=list)
    available_alternatives: list[str] = Field(default_factory=list)
    decision: str
    user_stated_reasons: str = ""
    risk_considered: str = ""
    expected_outcome: str = ""
    actual_outcome: str | None = None
    subsequent_reflection: str | None = None
    evidence_refs: list[str] = Field(default_factory=list)
    created_at: str
    updated_at: str


class TwinSimulateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario: str = Field(..., min_length=8, max_length=3000)
    domain: str | None = Field(default=None, max_length=48)
    use_llm: bool = False


class TwinCompareActualRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actual_decision: str = Field(..., min_length=2, max_length=1500)
    actual_outcome: str | None = Field(default=None, max_length=1000)
    user_explanation: str | None = Field(default=None, max_length=1500)


class DecisionPredictionResponse(BaseModel):
    id: str
    domain: str
    scenario: str
    predicted_approach: str
    supporting_historical_examples: list[str] = Field(default_factory=list)
    alternative_possible_approaches: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    confidence: float
    pcm_version: int = 0
    is_prediction_not_fact: bool = True
    actual_decision: str | None = None
    actual_outcome: str | None = None
    user_explanation: str | None = None
    differences_summary: str | None = None
    prediction_error: float | None = None
    calibration_match: bool | None = None
    compared_at: str | None = None
    created_at: str


class TwinCalibrationResponse(BaseModel):
    total_predictions: int = 0
    compared_count: int = 0
    matched_count: int = 0
    accuracy_rate: float | None = None
    mean_confidence: float = 0.0
    mean_error: float | None = None
    calibration_gap: float | None = None
    by_domain: dict[str, dict[str, float | int]] = Field(default_factory=dict)
