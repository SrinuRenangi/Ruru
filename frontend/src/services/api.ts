import type {
  ApiChatMessage,
  AppSettings,
  AppSettingsPatch,
  CompanionStatus,
  ConversationDetail,
  ConversationSummary,
  DecisionEpisode,
  DecisionPrediction,
  DiscoverySession,
  DiscoveryValidationAction,
  DomainConsolidationReport,
  DomainProfileSummary,
  HealthResponse,
  HistoricalIngestionStatus,
  HistoricalSearchResponse,
  LearningStatus,
  ManualKnowledgeCreatePayload,
  ManualKnowledgePatchPayload,
  ManualObservationCreatePayload,
  ObservationPatchPayload,
  OllamaModelsResponse,
  OllamaStatus,
  PersonalKnowledgeItem,
  PCMVersionDiff,
  PersonalCognitiveModel,
  ProfileFeedbackPayload,
  ProfileObservation,
  ProfileVersion,
  RestoreRecordResponse,
  SearchProviderStatus,
  SkillApprovalRequest,
  SkillAuditLog,
  SkillDescriptor,
  StreamEvent,
  TwinCalibration,
  UserProfile,
} from "../types/chat";

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000"
).replace(/\/+$/, "");

async function parseErrorDetail(response: Response): Promise<string> {
  try {
    const data = await response.json();
    if (typeof data?.detail === "string") {
      return data.detail;
    }
    if (Array.isArray(data?.detail) && data.detail.length > 0) {
      return data.detail
        .map((item: { msg?: string }) => item.msg || "")
        .filter(Boolean)
        .join("; ");
    }
    if (typeof data?.error === "string") {
      return data.error;
    }
  } catch {
    // Ignore non-JSON error body
  }
  return `Request failed with status ${response.status} ${response.statusText}`.trim();
}

async function readSseStream(
  response: Response,
  onEvent: (event: StreamEvent) => void
): Promise<void> {
  if (!response.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const emitFrame = (frame: string) => {
    const dataLines = frame
      .split(/\r?\n/)
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart());

    if (dataLines.length === 0) {
      return;
    }

    try {
      const parsed = JSON.parse(dataLines.join("\n")) as Partial<StreamEvent>;
      if (parsed && typeof parsed === "object" && typeof parsed.type === "string") {
        onEvent(parsed as StreamEvent);
      }
    } catch {
      // Ignore malformed partial SSE frame cleanly
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }

      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop() ?? "";

      for (const frame of frames) {
        emitFrame(frame);
      }
    }

    if (buffer.trim()) {
      emitFrame(buffer);
    }
  } finally {
    reader.releaseLock();
  }
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await fetch(`${API_BASE_URL}/api/health`, { signal });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function fetchOllamaStatus(signal?: AbortSignal): Promise<OllamaStatus> {
  const response = await fetch(`${API_BASE_URL}/api/ollama/status`, { signal });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function fetchOllamaModels(signal?: AbortSignal): Promise<OllamaModelsResponse> {
  const response = await fetch(`${API_BASE_URL}/api/ollama/models`, { signal });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function fetchSearchStatus(
  verify = false,
  signal?: AbortSignal
): Promise<SearchProviderStatus> {
  const query = verify ? "?verify=true" : "";
  const response = await fetch(`${API_BASE_URL}/api/search/status${query}`, { signal });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export interface StreamChatOptions {
  messages: ApiChatMessage[];
  model?: string;
  signal?: AbortSignal;
  onEvent: (event: StreamEvent) => void;
}

export async function streamChatCompletion({
  messages,
  model,
  signal,
  onEvent,
}: StreamChatOptions): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/api/chat`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      messages,
      model,
      stream: true,
    }),
    signal,
  });

  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }

  await readSseStream(response, onEvent);
}

export async function fetchConversations(
  signal?: AbortSignal
): Promise<ConversationSummary[]> {
  const response = await fetch(`${API_BASE_URL}/api/conversations`, { signal });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function createConversation(
  id?: string,
  title?: string
): Promise<ConversationSummary> {
  const response = await fetch(`${API_BASE_URL}/api/conversations`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id, title }),
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function fetchConversationDetail(
  conversationId: string,
  signal?: AbortSignal
): Promise<ConversationDetail> {
  const response = await fetch(`${API_BASE_URL}/api/conversations/${conversationId}`, {
    signal,
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function deleteConversation(conversationId: string): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/api/conversations/${conversationId}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
}

export async function fetchAppSettings(signal?: AbortSignal): Promise<AppSettings> {
  const response = await fetch(`${API_BASE_URL}/api/settings`, { signal });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function updateAppSettings(patch: AppSettingsPatch): Promise<AppSettings> {
  const response = await fetch(`${API_BASE_URL}/api/settings`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function resetAppSettings(): Promise<AppSettings> {
  const response = await fetch(`${API_BASE_URL}/api/settings/reset`, {
    method: "POST",
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export interface StreamAgentChatOptions {
  conversationId: string;
  message: string;
  requestId?: string;
  messages?: ApiChatMessage[];
  model?: string;
  signal?: AbortSignal;
  onEvent: (event: StreamEvent) => void;
}

export async function streamAgentChat({
  conversationId,
  message,
  requestId,
  messages = [],
  model,
  signal,
  onEvent,
}: StreamAgentChatOptions): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/api/agent/chat`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      conversation_id: conversationId,
      session_id: conversationId,
      message,
      request_id: requestId,
      messages,
      model,
    }),
    signal,
  });

  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }

  await readSseStream(response, onEvent);
}

export async function fetchCognitiveProfile(): Promise<UserProfile> {
  const response = await fetch(`${API_BASE_URL}/api/profile`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function fetchProfileObservations(params?: {
  category?: string;
  status?: string;
  domain?: string;
  include_rejected?: boolean;
  include_archived?: boolean;
}): Promise<ProfileObservation[]> {
  const query = new URLSearchParams();
  if (params?.category) query.set("category", params.category);
  if (params?.status) query.set("status", params.status);
  if (params?.domain) query.set("domain", params.domain);
  if (params?.include_rejected !== undefined) {
    query.set("include_rejected", String(params.include_rejected));
  }
  if (params?.include_archived !== undefined) {
    query.set("include_archived", String(params.include_archived));
  }
  const qs = query.toString();
  const response = await fetch(`${API_BASE_URL}/api/profile/observations${qs ? `?${qs}` : ""}`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function fetchProfileHistory(limit = 30): Promise<ProfileVersion[]> {
  const response = await fetch(`${API_BASE_URL}/api/profile/history?limit=${limit}`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function patchProfileObservation(
  observationId: string,
  payload: ObservationPatchPayload
): Promise<ProfileObservation> {
  const response = await fetch(
    `${API_BASE_URL}/api/profile/observations/${encodeURIComponent(observationId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function submitProfileFeedback(
  payload: ProfileFeedbackPayload
): Promise<{ status: string; feedback_id: string; profile_version: number }> {
  const response = await fetch(`${API_BASE_URL}/api/profile/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function fetchLearningStatus(): Promise<LearningStatus> {
  const response = await fetch(`${API_BASE_URL}/api/profile/learning/status`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function triggerLearningCycle(): Promise<{
  processed: number;
  completed: number;
  deferred: number;
  failed: number;
}> {
  const response = await fetch(`${API_BASE_URL}/api/profile/learning/process`, {
    method: "POST",
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function pauseAutomaticLearning(): Promise<{ learning_paused: boolean }> {
  const response = await fetch(`${API_BASE_URL}/api/profile/learning/pause`, {
    method: "POST",
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function resumeAutomaticLearning(): Promise<{ learning_paused: boolean }> {
  const response = await fetch(`${API_BASE_URL}/api/profile/learning/resume`, {
    method: "POST",
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function retryFailedLearningJobs(): Promise<{ retried: number }> {
  const response = await fetch(`${API_BASE_URL}/api/profile/learning/retry-failed`, {
    method: "POST",
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function fetchDomainProfiles(): Promise<DomainProfileSummary[]> {
  const response = await fetch(`${API_BASE_URL}/api/profile/domains`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function consolidateDomainProfiles(): Promise<DomainConsolidationReport> {
  const response = await fetch(`${API_BASE_URL}/api/profile/domains/consolidate`, {
    method: "POST",
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function createManualKnowledge(
  payload: ManualKnowledgeCreatePayload
): Promise<PersonalKnowledgeItem> {
  const response = await fetch(`${API_BASE_URL}/api/profile/knowledge`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function updateManualKnowledge(
  knowledgeId: string,
  payload: ManualKnowledgePatchPayload
): Promise<PersonalKnowledgeItem> {
  const response = await fetch(
    `${API_BASE_URL}/api/profile/knowledge/${encodeURIComponent(knowledgeId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function deletePersonalKnowledge(knowledgeId: string): Promise<void> {
  const response = await fetch(
    `${API_BASE_URL}/api/profile/knowledge/${encodeURIComponent(knowledgeId)}`,
    { method: "DELETE" }
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
}

export async function createManualObservation(
  payload: ManualObservationCreatePayload
): Promise<ProfileObservation> {
  const response = await fetch(`${API_BASE_URL}/api/profile/observations`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function deleteProfileObservation(observationId: string): Promise<void> {
  const response = await fetch(
    `${API_BASE_URL}/api/profile/observations/${encodeURIComponent(observationId)}`,
    { method: "DELETE" }
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
}

export async function fetchHistoricalIngestionStatus(): Promise<HistoricalIngestionStatus> {
  const response = await fetch(`${API_BASE_URL}/api/profile/ingestion/status`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function runHistoricalIngestion(params?: {
  batch_size?: number;
  use_llm?: boolean;
  force_reanalyze?: boolean;
}): Promise<HistoricalIngestionStatus> {
  const query = new URLSearchParams();
  if (params?.batch_size) query.set("batch_size", String(params.batch_size));
  if (params?.use_llm !== undefined) query.set("use_llm", String(params.use_llm));
  if (params?.force_reanalyze !== undefined) {
    query.set("force_reanalyze", String(params.force_reanalyze));
  }
  const qs = query.toString();
  const response = await fetch(
    `${API_BASE_URL}/api/profile/ingestion/run${qs ? `?${qs}` : ""}`,
    { method: "POST" }
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function restoreProfileRecord(
  recordType: "observation" | "personal_knowledge",
  recordId: string
): Promise<RestoreRecordResponse> {
  const response = await fetch(
    `${API_BASE_URL}/api/profile/records/${recordType}/${encodeURIComponent(recordId)}/restore`,
    { method: "POST" }
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function fetchDiscoverySessions(params?: {
  conversation_id?: string;
  status?: string;
}): Promise<DiscoverySession[]> {
  const query = new URLSearchParams();
  if (params?.conversation_id) query.set("conversation_id", params.conversation_id);
  if (params?.status) query.set("status", params.status);
  const qs = query.toString();
  const response = await fetch(
    `${API_BASE_URL}/api/profile/discovery/sessions${qs ? `?${qs}` : ""}`
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function startDiscoverySession(payload: {
  domain: string;
  focus_area?: string;
  conversation_id?: string;
  target_questions?: number;
}): Promise<DiscoverySession> {
  const response = await fetch(`${API_BASE_URL}/api/profile/discovery/sessions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function submitDiscoveryAnswer(
  sessionId: string,
  answer: string
): Promise<DiscoverySession> {
  const response = await fetch(
    `${API_BASE_URL}/api/profile/discovery/sessions/${encodeURIComponent(sessionId)}/answer`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ answer }),
    }
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function controlDiscoverySession(
  sessionId: string,
  action: "pause" | "resume" | "complete" | "cancel"
): Promise<DiscoverySession> {
  const response = await fetch(
    `${API_BASE_URL}/api/profile/discovery/sessions/${encodeURIComponent(sessionId)}/control`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action }),
    }
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function validateDiscoveryObservation(
  sessionId: string,
  payload: {
    observation_id: string;
    action: DiscoveryValidationAction;
    domain?: string;
    label?: string;
    description?: string;
    context_note?: string;
  }
): Promise<ProfileObservation> {
  const response = await fetch(
    `${API_BASE_URL}/api/profile/discovery/sessions/${encodeURIComponent(sessionId)}/validate`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function fetchPersonalCognitiveModel(): Promise<PersonalCognitiveModel> {
  const response = await fetch(`${API_BASE_URL}/api/profile/pcm`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function consolidatePersonalCognitiveModel(
  force = false
): Promise<PersonalCognitiveModel> {
  const response = await fetch(
    `${API_BASE_URL}/api/profile/pcm/consolidate?force=${String(force)}`,
    { method: "POST" }
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function comparePersonalCognitiveModelVersions(
  fromVersion?: number,
  toVersion?: number
): Promise<PCMVersionDiff> {
  const query = new URLSearchParams();
  if (fromVersion !== undefined) query.set("from_version", String(fromVersion));
  if (toVersion !== undefined) query.set("to_version", String(toVersion));
  const qs = query.toString();
  const response = await fetch(
    `${API_BASE_URL}/api/profile/pcm/versions/compare${qs ? `?${qs}` : ""}`
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function fetchPersonalKnowledge(params?: {
  domain?: string;
  category?: string;
  include_archived?: boolean;
}): Promise<PersonalKnowledgeItem[]> {
  const query = new URLSearchParams();
  if (params?.domain) query.set("domain", params.domain);
  if (params?.category) query.set("category", params.category);
  if (params?.include_archived) query.set("include_archived", "true");
  const qs = query.toString();
  const response = await fetch(
    `${API_BASE_URL}/api/profile/knowledge${qs ? `?${qs}` : ""}`
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function searchHistoricalMemories(
  q: string,
  domain?: string,
  limit = 15
): Promise<HistoricalSearchResponse> {
  const query = new URLSearchParams({ q, limit: String(limit) });
  if (domain) query.set("domain", domain);
  const response = await fetch(
    `${API_BASE_URL}/api/profile/history/search?${query.toString()}`
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function fetchTwinEpisodes(domain?: string): Promise<DecisionEpisode[]> {
  const qs = domain ? `?domain=${encodeURIComponent(domain)}` : "";
  const response = await fetch(`${API_BASE_URL}/api/profile/twin/episodes${qs}`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function createTwinEpisode(payload: {
  domain: string;
  situation: string;
  decision: string;
  user_objective?: string;
  user_stated_reasons?: string;
  risk_considered?: string;
  expected_outcome?: string;
  actual_outcome?: string;
}): Promise<DecisionEpisode> {
  const response = await fetch(`${API_BASE_URL}/api/profile/twin/episodes`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function fetchTwinPredictions(): Promise<DecisionPrediction[]> {
  const response = await fetch(`${API_BASE_URL}/api/profile/twin/predictions`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function simulateTwinDecision(payload: {
  scenario: string;
  domain?: string;
}): Promise<DecisionPrediction> {
  const response = await fetch(`${API_BASE_URL}/api/profile/twin/simulate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function compareTwinPrediction(
  predictionId: string,
  payload: {
    actual_decision: string;
    actual_outcome?: string;
    user_explanation?: string;
  }
): Promise<DecisionPrediction> {
  const response = await fetch(
    `${API_BASE_URL}/api/profile/twin/predictions/${encodeURIComponent(predictionId)}/compare`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function fetchTwinCalibration(): Promise<TwinCalibration> {
  const response = await fetch(`${API_BASE_URL}/api/profile/twin/calibration`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function fetchSkillsCatalog(): Promise<SkillDescriptor[]> {
  const response = await fetch(`${API_BASE_URL}/api/skills`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function fetchCompanionStatus(): Promise<CompanionStatus> {
  const response = await fetch(`${API_BASE_URL}/api/skills/companion/status`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function fetchSkillApprovals(): Promise<SkillApprovalRequest[]> {
  const response = await fetch(`${API_BASE_URL}/api/skills/approvals`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function decideSkillApproval(
  approvalId: string,
  decision: "approved" | "denied",
  note?: string
): Promise<SkillApprovalRequest> {
  const response = await fetch(
    `${API_BASE_URL}/api/skills/approvals/${encodeURIComponent(approvalId)}/decision`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decision, note }),
    }
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function fetchSkillAuditLogs(): Promise<SkillAuditLog[]> {
  const response = await fetch(`${API_BASE_URL}/api/skills/audit?limit=30`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function triggerSkillsEmergencyStop(): Promise<{ emergency_stopped: boolean }> {
  const response = await fetch(`${API_BASE_URL}/api/skills/emergency-stop`, {
    method: "POST",
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function resetSkillsEmergencyStop(): Promise<{ emergency_stopped: boolean }> {
  const response = await fetch(`${API_BASE_URL}/api/skills/emergency-reset`, {
    method: "POST",
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}
