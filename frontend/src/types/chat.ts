export type MessageRole = "user" | "assistant";

export interface ToolActivityItem {
  callId: string;
  toolName: string;
  arguments?: unknown;
  status: "running" | "success" | "error";
  output?: unknown;
  error?: string | null;
  durationMs?: number;
}

export type SourceClassification =
  | "primary_source"
  | "independent_reporting"
  | "secondary_reporting"
  | "unverified";

export type VerificationStatus =
  | "verified"
  | "qualified"
  | "conflicting"
  | "insufficient_evidence";

export interface ResearchCounts {
  total: number;
  fetched: number;
  discovered_only: number;
  failed: number;
  independent_fetched: number;
  syndicated: number;
}

export interface CitationSource {
  citation_number?: number;
  source_id: string;
  title: string;
  url: string;
  original_url?: string;
  publisher: string | null;
  description: string | null;
  published_at: string | null;
  updated_at: string | null;
  event_date: string | null;
  mentioned_dates?: string[];
  date_consistency_note?: string | null;
  age: string | null;
  is_breaking: boolean | null;
  source_type: "news" | "web";
  classification?: SourceClassification;
  classification_reason?: string | null;
  syndicated_from?: string | null;
  retrieved_at: string;
  fetch_status: "discovered" | "fetched" | "failed";
  fetch_method?: "http" | "playwright" | null;
  browser_rendered?: boolean;
  extracted_characters?: number;
  fetch_error: string | null;
}

export interface WeatherHourlyPoint {
  time: string;
  label: string;
  temp_c: number | null;
  humidity_pct: number | null;
  wind_speed_kmh: number | null;
  precip_prob_pct: number | null;
  condition: string;
  is_current?: boolean;
}

export interface WeatherForecastDay {
  date: string;
  condition: string;
  temp_max_c: number | null;
  temp_min_c: number | null;
  precipitation_probability_pct: number | null;
}

export interface WeatherWidgetData {
  requested_location: string;
  resolved_location: string;
  latitude: number;
  longitude: number;
  observed_at: string | null;
  timezone: string;
  condition: string;
  temperature_c: number | null;
  feels_like_c: number | null;
  humidity_pct: number | null;
  wind_speed_kmh: number | null;
  wind_direction_deg?: number | null;
  precipitation_mm: number | null;
  cloud_cover_pct: number | null;
  forecast_3day: WeatherForecastDay[];
  hourly_today: WeatherHourlyPoint[];
}

export interface ChatMessage {
  id: string;
  role: MessageRole;
  content: string;
  createdAt: string;
  status?: "completed" | "interrupted" | "failed" | "streaming";
  isStreaming?: boolean;
  agentStatus?: string;
  toolActivities?: ToolActivityItem[];
  sources?: CitationSource[];
  failedSources?: CitationSource[];
  verificationStatus?: VerificationStatus | null;
  researchCounts?: ResearchCounts | null;
  weatherWidget?: WeatherWidgetData | null;
  error?: string;
}

export interface ChatSession {
  id: string;
  title: string;
  messages: ChatMessage[];
  createdAt: string;
  updatedAt?: string;
  lastMessageAt?: string | null;
  messageCount?: number;
  isPersisted?: boolean;
}

export interface ConversationSummary {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  last_message_at: string | null;
  is_archived: boolean;
  metadata: Record<string, unknown>;
  message_count: number;
}

export interface PersistedMessage {
  id: string;
  conversation_id: string;
  role: MessageRole;
  content: string;
  created_at: string;
  status: "completed" | "interrupted" | "failed";
  sequence_number: number;
  tool_activities: ToolActivityItem[];
  verification_status: VerificationStatus | null;
  counts: ResearchCounts | null;
  model: string | null;
  error: string | null;
  weather_widget?: WeatherWidgetData | null;
  citations: CitationSource[];
  failed_sources: CitationSource[];
}

export interface ConversationDetail {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  last_message_at: string | null;
  is_archived: boolean;
  metadata: Record<string, unknown>;
  messages: PersistedMessage[];
}

export type ResearchMode = "auto" | "always_research" | "local_only";
export type NewsFreshnessPreference = "auto" | "24h" | "7d" | "30d";

export interface AppSettings {
  research_mode: ResearchMode;
  default_country: string;
  search_language: string;
  ui_language: string;
  timezone: string;
  default_news_freshness: NewsFreshnessPreference;
  default_search_results: number;
  enable_browser_fallback: boolean;
  updated_at: string;
}

export type AppSettingsPatch = Partial<Omit<AppSettings, "updated_at">>;

export interface HealthResponse {
  status: string;
  app: string;
  version: string;
  browser_enabled?: boolean;
  browser_available?: boolean;
  playwright_installed?: boolean;
  chromium_installed?: boolean;
  user_fallback_enabled?: boolean | null;
  browser_status?:
    | "operational"
    | "disabled_by_backend"
    | "disabled_by_user"
    | "chromium_missing"
    | "playwright_missing"
    | "unavailable";
}

export interface OllamaStatus {
  connected: boolean;
  ollama_base_url: string;
  configured_model: string;
  model_available: boolean;
  available_models: string[];
  error: string | null;
}

export interface SearchProviderStatus {
  provider: string;
  api_key_configured: boolean;
  available: boolean;
  status:
    | "available"
    | "missing_configuration"
    | "authentication_failed"
    | "insufficient_plan"
    | "rate_limited"
    | "provider_outage"
    | "unknown_error";
  capabilities: string[];
  message: string;
}

export interface OllamaModelInfo {
  name: string;
  model: string | null;
  size: number | null;
  digest: string | null;
  modified_at: string | null;
  parameter_size: string | null;
  quantization_level: string | null;
  family: string | null;
}

export interface OllamaModelsResponse {
  connected: boolean;
  configured_model: string;
  model_available: boolean;
  models: OllamaModelInfo[];
  error: string | null;
}

export interface ApiChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export type StreamEvent =
  | {
      type: "start";
      model: string;
      session_id?: string;
      conversation_id?: string;
      research_mode?: ResearchMode;
    }
  | { type: "status"; stage: string; message: string }
  | {
      type: "tool_call";
      call_id: string;
      tool_name: string;
      arguments: unknown;
      iteration: number;
    }
  | {
      type: "tool_result";
      call_id: string;
      tool_name: string;
      success: boolean;
      output?: unknown;
      error?: string | null;
      truncated?: boolean;
      duration_ms?: number;
    }
  | { type: "token"; content: string }
  | { type: "replace_content"; content: string }
  | {
      type: "sources";
      citations: CitationSource[];
      failed_sources?: CitationSource[];
      verification_status?: VerificationStatus | null;
      counts?: ResearchCounts;
      weather_widget?: WeatherWidgetData | null;
    }
  | {
      type: "done";
      model: string;
      session_id?: string;
      message_id?: string | null;
      iterations?: number;
      tool_calls_count?: number;
      sources_count?: number;
      verification_status?: VerificationStatus | null;
      eval_count?: number;
      total_duration?: number;
    }
  | { type: "error"; error: string };

export type ObservationCategory =
  | "identity"
  | "domain_experience"
  | "domain_expertise"
  | "domain_preference"
  | "behavioral_pattern"
  | "behavioural_pattern"
  | "reasoning_pattern"
  | "personal_value"
  | "cognitive_bias"
  | "decision_bias"
  | "communication_preference"
  | "learning_preference"
  | "risk_tendency"
  | "domain_tendency";

export type KnowledgeCategory =
  | "identity"
  | "domain_experience"
  | "domain_expertise"
  | "domain_preference"
  | "communication_preference"
  | "learning_preference"
  | "domain_knowledge"
  | "domain_interest"
  | "domain_learning"
  | "domain_project";

export type ProficiencyTier =
  | "interest"
  | "learning"
  | "theoretical_knowledge"
  | "practical_experience"
  | "professional_experience"
  | "expertise"
  | "preference"
  | "unknown";

export type ObservationStatus =
  | "seeded_hypothesis"
  | "tentative"
  | "repeated"
  | "user_confirmed"
  | "rejected"
  | "needs_review"
  | "archived";

export type FeedbackType =
  | "helpful"
  | "unhelpful"
  | "too_detailed"
  | "too_brief"
  | "correction"
  | "confirm_observation"
  | "reject_observation"
  | "preference_edit";

export type PreferredDepth = "concise" | "balanced" | "detailed";
export type ChallengeOpenness = "low" | "medium" | "high";

export interface EvidenceRecord {
  id: string;
  observation_id: string;
  conversation_id: string | null;
  message_id: string | null;
  evidence_type: "supporting" | "contradicting" | "user_feedback" | "seeded";
  domain: string;
  source_role?: string;
  source_hash?: string;
  excerpt: string;
  rationale: string;
  created_at: string;
}

export interface ProfileObservation {
  id: string;
  slug: string;
  category: ObservationCategory;
  label: string;
  description: string;
  domains: string[];
  confidence: number;
  status: ObservationStatus;
  review_reason?: string | null;
  extraction_method?: string;
  evidence_count: number;
  contradiction_count: number;
  is_bias_category: boolean;
  first_observed_at: string;
  last_observed_at: string;
  created_at: string;
  updated_at: string;
  evidence: EvidenceRecord[];
}

export interface PersonalKnowledgeItem {
  id: string;
  key: string;
  category: string;
  domain: string;
  title: string;
  value: string;
  content: string;
  source_type: string;
  scope: string;
  confidence: number;
  status: string;
  proficiency_tier?: ProficiencyTier;
  validation_status?: string;
  evidence_count?: number;
  contradiction_count?: number;
  last_reviewed_at?: string | null;
  review_reason?: string | null;
  conversation_id: string | null;
  message_id: string | null;
  created_at: string;
  updated_at: string;
}

export interface ManualKnowledgeCreatePayload {
  key?: string;
  category: KnowledgeCategory;
  domain: string;
  title: string;
  value: string;
  content?: string;
  scope?: "global" | "domain" | "conversation";
}

export interface ManualKnowledgePatchPayload {
  category?: KnowledgeCategory;
  domain?: string;
  title?: string;
  value?: string;
  content?: string;
  scope?: "global" | "domain" | "conversation";
}

export interface ManualObservationCreatePayload {
  category: ObservationCategory;
  label: string;
  description: string;
  domains: string[];
  confirmed?: boolean;
}

export interface ConversationInsightItem {
  id: string;
  conversation_id: string;
  message_id: string | null;
  source_role: string;
  insight_type: string;
  domain: string;
  title: string;
  summary: string;
  source_excerpt: string;
  extraction_method: string;
  confidence: number;
  status: string;
  created_at: string;
  updated_at: string;
}

export interface DomainProfileSummary {
  domain: string;
  display_name?: string;
  parent_domain?: string | null;
  child_domains?: string[];
  description?: string;
  related_subjects?: string[];
  confidence?: number;
  validation_status?: string;
  is_dynamic?: boolean;
  first_observed_at?: string | null;
  last_observed_at?: string | null;
  last_reviewed_at?: string | null;
  supporting_evidence_count?: number;
  contradictory_evidence_count?: number;
  interests?: PersonalKnowledgeItem[];
  learning_topics?: PersonalKnowledgeItem[];
  theoretical_knowledge?: PersonalKnowledgeItem[];
  skills?: PersonalKnowledgeItem[];
  practical_experience?: PersonalKnowledgeItem[];
  professional_experience?: PersonalKnowledgeItem[];
  experience: PersonalKnowledgeItem[];
  expertise: PersonalKnowledgeItem[];
  preferences: PersonalKnowledgeItem[];
  knowledge: PersonalKnowledgeItem[];
  projects?: ConversationInsightItem[];
  goals?: ConversationInsightItem[];
  decisions?: ConversationInsightItem[];
  behavioral_patterns: ProfileObservation[];
  reasoning_patterns: ProfileObservation[];
  potential_biases: ProfileObservation[];
}

export interface DomainConsolidationReport {
  domains_processed: number;
  dynamic_domains_created: number;
  knowledge_items_consolidated: number;
  insights_linked: number;
  duplicates_skipped: number;
  conflicts_flagged: number;
  expertise_promotions: number;
  profile_version: number | null;
}

export interface UserProfile {
  version: number;
  initial_seeded: boolean;
  summary: string;
  preferred_depth: PreferredDepth;
  technical_level: string;
  challenge_openness: ChallengeOpenness;
  communication_style: Record<string, string>;
  observation_counts_by_status: Record<string, number>;
  observation_counts_by_category: Record<string, number>;
  personal_knowledge: PersonalKnowledgeItem[];
  created_at: string;
  updated_at: string;
}

export interface ProfileVersion {
  id: string;
  version_number: number;
  change_summary: string;
  changed_by: string;
  snapshot: Record<string, unknown>;
  created_at: string;
}

export interface ObservationPatchPayload {
  action: "confirm" | "reject" | "correct";
  label?: string;
  description?: string;
  category?: ObservationCategory;
  domains?: string[];
  comment?: string;
}

export interface ProfileFeedbackPayload {
  feedback_type: FeedbackType;
  conversation_id?: string;
  message_id?: string;
  observation_id?: string;
  preferred_depth?: PreferredDepth;
  challenge_openness?: ChallengeOpenness;
  technical_level?: string;
  comment?: string;
}

export interface LearningMetrics {
  messages_processed: number;
  candidates_extracted: number;
  candidates_rejected: number;
  duplicate_candidates: number;
  valid_observations: number;
  provisional_observations: number;
  contradictions_detected: number;
  job_failures: number;
  retry_count: number;
  pcm_updates: number;
  noop_consolidations: number;
  total_duration_ms: number;
  last_run_at: string | null;
}

export interface LearningJob {
  id: string;
  conversation_id: string;
  user_message_id: string | null;
  assistant_message_id: string;
  domain: string;
  priority?: number;
  job_type?: string;
  status: string;
  attempts: number;
  max_attempts: number;
  last_error: string | null;
  result_summary?: Record<string, unknown>;
  created_at: string;
  updated_at: string;
  completed_at: string | null;
}

export interface LearningStatus {
  pending_count: number;
  processing_count: number;
  completed_count: number;
  failed_count: number;
  worker_running: boolean;
  learning_paused?: boolean;
  ollama_available: boolean | null;
  latest_pcm_version?: number;
  last_consolidation_at?: string | null;
  needs_review_count?: number;
  metrics?: LearningMetrics;
  recent_jobs: LearningJob[];
}

export interface HistoricalIngestionStatus {
  run_id: string | null;
  status: string;
  total_conversations: number;
  processed_conversations: number;
  total_messages: number;
  processed_messages: number;
  insights_extracted: number;
  facts_extracted: number;
  observations_updated: number;
  error_count: number;
  last_error: string | null;
  started_at: string | null;
  completed_at: string | null;
  pending_conversations: number;
  completed_conversations: number;
  failed_conversations: number;
  total_stored_insights: number;
}

export interface RestoreRecordResponse {
  restored: boolean;
  record_type: "observation" | "personal_knowledge";
  record_id: string;
  previous_status: string | null;
  restored_status: string;
  profile_version: number;
}

export type DiscoverySessionStatus = "active" | "paused" | "completed" | "cancelled";
export type DiscoveryValidationAction =
  | "confirm"
  | "reject"
  | "correct"
  | "leave_unconfirmed"
  | "mark_domain_specific"
  | "investigate_more";

export interface DiscoveryTurn {
  id: string;
  session_id: string;
  turn_number: number;
  question_type: string;
  target_hypothesis_slug: string;
  question_text: string;
  question_message_id: string | null;
  user_answer_text: string | null;
  answer_message_id: string | null;
  reasoning_analysis: Record<string, unknown>;
  created_at: string;
  answered_at: string | null;
}

export interface DiscoveryHypothesisState {
  slug: string;
  category: string;
  label: string;
  domain: string;
  supporting_turns: number;
  contradicting_turns: number;
  counterprobe_asked: boolean;
  alternative_interpretations: string[];
  observation_id: string | null;
  status: string;
}

export interface DiscoverySummary {
  headline: string;
  candidate_observations: ProfileObservation[];
  supporting_examples: string[];
  contradictory_examples: string[];
  domain_scope: string;
  confidence_notes: string;
  alternative_interpretations: string[];
  unknowns: string[];
}

export interface DiscoverySession {
  id: string;
  conversation_id: string | null;
  domain: string;
  focus_area: string;
  status: DiscoverySessionStatus;
  target_questions: number;
  asked_questions: number;
  started_by: string;
  last_error: string | null;
  hypotheses: DiscoveryHypothesisState[];
  turns: DiscoveryTurn[];
  summary: DiscoverySummary;
  current_question: string | null;
  created_at: string;
  updated_at: string;
  completed_at: string | null;
}

export interface PCMFindingItem {
  id: string;
  slug: string;
  category: string;
  label: string;
  description: string;
  domain: string;
  domains: string[];
  validation_status: string;
  user_confirmed: boolean;
  confidence: number;
  supporting_count: number;
  contradicting_count: number;
  independent_situations: number;
  supporting_evidence_ids: string[];
  contradicting_evidence_ids: string[];
  supporting_excerpts: string[];
  contradicting_excerpts: string[];
  alternative_interpretations: string[];
  user_feedback_notes: string[];
  last_reviewed_at: string | null;
}

export interface PCMDimensionSection {
  dimension: "reasoning" | "decision_making" | "problem_solving" | "learning" | "behavioral" | "cognitive_bias";
  title: string;
  summary: string;
  confirmed_items: PCMFindingItem[];
  validated_items: PCMFindingItem[];
  provisional_hypotheses: PCMFindingItem[];
  contradictions: string[];
  uncertainties: string[];
  insufficient_evidence: boolean;
}

export interface PCMGeneralProfile {
  summary: string;
  confirmed_identity: PersonalKnowledgeItem[];
  communication_preferences: Record<string, string>;
  reasoning: PCMDimensionSection;
  decision_making: PCMDimensionSection;
  problem_solving: PCMDimensionSection;
  learning: PCMDimensionSection;
  behavioral: PCMDimensionSection;
  cognitive_biases: PCMDimensionSection;
  overall_uncertainties: string[];
  known_insufficiencies: string[];
}

export interface PCMDomainCognitiveProfile {
  domain: string;
  display_name: string;
  parent_domain?: string | null;
  confidence: number;
  validation_status: string;
  reasoning_patterns: PCMFindingItem[];
  decision_patterns: PCMFindingItem[];
  problem_solving_patterns: PCMFindingItem[];
  learning_patterns: PCMFindingItem[];
  behavioral_patterns: PCMFindingItem[];
  potential_biases: PCMFindingItem[];
  provisional_hypotheses: PCMFindingItem[];
  knowledge_highlights: PersonalKnowledgeItem[];
  projects: ConversationInsightItem[];
  decisions: ConversationInsightItem[];
  uncertainties: string[];
  last_reviewed_at: string | null;
}

export interface PersonalCognitiveModel {
  version_id: string;
  version_number: number;
  previous_version_id: string | null;
  model_hash: string;
  consolidation_method: string;
  confidence_score: number;
  summary: string;
  general_profile: PCMGeneralProfile;
  domain_profiles: Record<string, PCMDomainCognitiveProfile>;
  evidence_refs: string[];
  validation_metadata: Record<string, number>;
  change_description: string;
  triggered_by: string;
  created_at: string;
}

export interface PCMVersionDiff {
  from_version: number;
  to_version: number;
  added_items: string[];
  removed_items: string[];
  promoted_items: string[];
  status_changes: string[];
  confidence_changes: string[];
  new_evidence_refs: string[];
  change_description: string;
}

export interface HistoricalSearchHit {
  kind: string;
  conversation_id: string | null;
  conversation_title: string | null;
  message_id: string | null;
  observation_id: string | null;
  insight_id: string | null;
  source_role: string | null;
  domain: string | null;
  title: string;
  snippet: string;
  timestamp: string | null;
  score: number;
}

export interface HistoricalSearchResponse {
  query: string;
  domain: string | null;
  total: number;
  hits: HistoricalSearchHit[];
}

export interface DecisionEpisode {
  id: string;
  conversation_id: string | null;
  domain: string;
  situation: string;
  user_objective: string;
  constraints: string[];
  available_alternatives: string[];
  decision: string;
  user_stated_reasons: string;
  risk_considered: string;
  expected_outcome: string;
  actual_outcome: string | null;
  subsequent_reflection: string | null;
  evidence_refs: string[];
  created_at: string;
  updated_at: string;
}

export interface DecisionPrediction {
  id: string;
  domain: string;
  scenario: string;
  predicted_approach: string;
  supporting_historical_examples: string[];
  alternative_possible_approaches: string[];
  uncertainties: string[];
  missing_information: string[];
  confidence: number;
  pcm_version: number;
  is_prediction_not_fact: boolean;
  actual_decision: string | null;
  actual_outcome: string | null;
  user_explanation: string | null;
  differences_summary: string | null;
  prediction_error: number | null;
  calibration_match: boolean | null;
  compared_at: string | null;
  created_at: string;
}

export interface TwinCalibration {
  total_predictions: number;
  compared_count: number;
  matched_count: number;
  accuracy_rate: number | null;
  mean_confidence: number | null;
  mean_error: number | null;
  calibration_gap: number | null;
  by_domain: Record<string, { total: number; compared: number; matched: number }>;
}

export interface SkillDescriptor {
  skill_id: string;
  name: string;
  description: string;
  category: string;
  risk_level: string;
  required_permissions: string[];
  requires_approval: boolean;
  timeout_seconds: number;
  retry_policy: string;
  available: boolean;
}

export interface CompanionStatus {
  enabled: boolean;
  connected: boolean;
  platform: string;
  host: string;
  port: number;
  auth_protected: boolean;
  active_window: string | null;
  allowlisted_apps: string[];
  screenshot_dir: string;
  emergency_stopped: boolean;
}

export interface SkillApprovalRequest {
  id: string;
  skill_id: string;
  risk_level: string;
  action_summary: string;
  arguments: Record<string, unknown>;
  plan_steps: string[];
  status: string;
  decision_note: string | null;
  decided_at: string | null;
  created_at: string;
}

export interface SkillAuditLog {
  id: string;
  skill_id: string;
  category: string;
  risk_level: string;
  approval_id: string | null;
  arguments_preview: Record<string, unknown>;
  status: string;
  error_message: string | null;
  files_modified: string[];
  result_preview: string | null;
  duration_ms: number | null;
  created_at: string;
}
