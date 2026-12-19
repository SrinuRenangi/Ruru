import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BrainCircuit,
  Check,
  ChevronDown,
  ChevronRight,
  Compass,
  Edit3,
  History,
  Layers,
  Loader2,
  Plus,
  RefreshCw,
  Search,
  ShieldCheck,
  Sparkles,
  Terminal,
  Trash2,
  GitBranch,
  X,
  XCircle,
} from "lucide-react";
import {
  comparePersonalCognitiveModelVersions,
  compareTwinPrediction,
  consolidateDomainProfiles,
  consolidatePersonalCognitiveModel,
  controlDiscoverySession,
  createManualKnowledge,
  createManualObservation,
  createTwinEpisode,
  decideSkillApproval,
  deletePersonalKnowledge,
  deleteProfileObservation,
  fetchCognitiveProfile,
  fetchCompanionStatus,
  fetchDiscoverySessions,
  fetchDomainProfiles,
  fetchHistoricalIngestionStatus,
  fetchLearningStatus,
  fetchPersonalCognitiveModel,
  fetchPersonalKnowledge,
  fetchProfileHistory,
  fetchProfileObservations,
  fetchSkillApprovals,
  fetchSkillAuditLogs,
  fetchSkillsCatalog,
  fetchTwinCalibration,
  fetchTwinEpisodes,
  fetchTwinPredictions,
  patchProfileObservation,
  pauseAutomaticLearning,
  resetSkillsEmergencyStop,
  restoreProfileRecord,
  resumeAutomaticLearning,
  retryFailedLearningJobs,
  runHistoricalIngestion,
  searchHistoricalMemories,
  simulateTwinDecision,
  startDiscoverySession,
  submitDiscoveryAnswer,
  submitProfileFeedback,
  triggerLearningCycle,
  triggerSkillsEmergencyStop,
  updateManualKnowledge,
  validateDiscoveryObservation,
} from "../services/api";
import type {
  ChallengeOpenness,
  CompanionStatus,
  DecisionEpisode,
  DecisionPrediction,
  DiscoverySession,
  DiscoveryValidationAction,
  DomainProfileSummary,
  HistoricalIngestionStatus,
  HistoricalSearchHit,
  KnowledgeCategory,
  LearningStatus,
  ObservationCategory,
  ObservationStatus,
  PCMVersionDiff,
  PersonalCognitiveModel,
  PersonalKnowledgeItem,
  PreferredDepth,
  ProfileObservation,
  ProfileVersion,
  SkillApprovalRequest,
  SkillAuditLog,
  SkillDescriptor,
  TwinCalibration,
  UserProfile,
} from "../types/chat";

interface CognitiveProfileModalProps {
  isOpen: boolean;
  onClose: () => void;
}

type ModalTab =
  | "overview"
  | "pcm"
  | "domains"
  | "memory"
  | "twin"
  | "discovery"
  | "observations"
  | "skills"
  | "learning"
  | "history";

const STATUS_LABELS: Record<ObservationStatus, string> = {
  seeded_hypothesis: "Seeded Hypothesis",
  tentative: "Tentative",
  repeated: "Repeated Pattern",
  user_confirmed: "User Confirmed",
  rejected: "Rejected",
  needs_review: "Needs Review",
  archived: "Archived",
};

const CATEGORY_LABELS: Record<string, string> = {
  identity: "Identity",
  domain_interest: "Interest / Curiosity",
  domain_learning: "Actively Learning",
  domain_knowledge: "Theoretical Knowledge",
  domain_experience: "Domain Experience",
  domain_expertise: "Skill / Expertise",
  domain_preference: "Domain Preference",
  domain_project: "Domain Project",
  personal_value: "Personal Value",
  behavioral_pattern: "Behavioral Pattern",
  behavioural_pattern: "Behavioral Pattern",
  reasoning_pattern: "Reasoning Pattern",
  cognitive_bias: "Potential Cognitive Bias",
  decision_bias: "Potential Decision Bias",
  communication_preference: "Communication Preference",
  learning_preference: "Learning Preference",
  risk_tendency: "Risk Tendency",
  domain_tendency: "Domain Tendency",
};

const DOMAIN_OPTIONS: { value: string; label: string }[] = [
  { value: "general", label: "Global / General" },
  { value: "ai_ml", label: "AI & Machine Learning" },
  { value: "agentic_ai", label: "Agentic AI (child of AI & ML)" },
  { value: "llms", label: "Large Language Models (child of AI & ML)" },
  { value: "software_engineering", label: "Software Engineering" },
  { value: "technology", label: "Technology & Automation" },
  { value: "finance", label: "Finance & Macroeconomics" },
  { value: "trading", label: "Trading & Markets (child of Finance)" },
  { value: "stock_market", label: "Stock Market (child of Finance)" },
  { value: "trading_strategies", label: "Trading Strategies (child of Trading)" },
  { value: "business", label: "Business & Strategy" },
  { value: "entrepreneurship", label: "Entrepreneurship" },
  { value: "digital_marketing", label: "Digital Marketing" },
  { value: "creative_design", label: "Creative Work & Design" },
  { value: "education", label: "Education" },
  { value: "learning", label: "Learning & Skill Acquisition" },
  { value: "communication", label: "Communication & Writing" },
  { value: "personal_decision_making", label: "Personal Decision-Making" },
];

export const CognitiveProfileModal: React.FC<CognitiveProfileModalProps> = ({
  isOpen,
  onClose,
}) => {
  const [activeTab, setActiveTab] = useState<ModalTab>("overview");
  const [profile, setProfile] = useState<UserProfile | null>(null);
  const [domainProfiles, setDomainProfiles] = useState<DomainProfileSummary[]>([]);
  const [observations, setObservations] = useState<ProfileObservation[]>([]);
  const [history, setHistory] = useState<ProfileVersion[]>([]);
  const [learningStatus, setLearningStatus] = useState<LearningStatus | null>(null);
  const [ingestionStatus, setIngestionStatus] = useState<HistoricalIngestionStatus | null>(null);
  const [pcmModel, setPcmModel] = useState<PersonalCognitiveModel | null>(null);
  const [pcmDiff, setPcmDiff] = useState<PCMVersionDiff | null>(null);
  const [isConsolidatingPcm, setIsConsolidatingPcm] = useState(false);
  const [discoverySessions, setDiscoverySessions] = useState<DiscoverySession[]>([]);
  const [activeDiscovery, setActiveDiscovery] = useState<DiscoverySession | null>(null);
  const [discDomain, setDiscDomain] = useState<string>("trading");
  const [discFocus, setDiscFocus] = useState<string>("");
  const [discAnswer, setDiscAnswer] = useState<string>("");
  const [isDiscoveryBusy, setIsDiscoveryBusy] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [isRunningCycle, setIsRunningCycle] = useState(false);
  const [isRunningIngestion, setIsRunningIngestion] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [statusFilter, setStatusFilter] = useState<string>("active");
  const [expandedEvidenceId, setExpandedEvidenceId] = useState<string | null>(null);
  const [editingObsId, setEditingObsId] = useState<string | null>(null);
  const [editLabel, setEditLabel] = useState("");
  const [editDescription, setEditDescription] = useState("");
  const [busyObsId, setBusyObsId] = useState<string | null>(null);

  // Manual knowledge add/edit state
  const [newKnowCategory, setNewKnowCategory] = useState<KnowledgeCategory>("identity");
  const [newKnowDomain, setNewKnowDomain] = useState<string>("general");
  const [newKnowTitle, setNewKnowTitle] = useState("");
  const [newKnowValue, setNewKnowValue] = useState("");
  const [editingKnowId, setEditingKnowId] = useState<string | null>(null);
  const [editKnowTitle, setEditKnowTitle] = useState("");
  const [editKnowValue, setEditKnowValue] = useState("");

  // Manual observation (pattern / self-reported bias) state
  const [newObsCategory, setNewObsCategory] = useState<ObservationCategory>("behavioral_pattern");
  const [newObsDomain, setNewObsDomain] = useState<string>("trading");
  const [newObsLabel, setNewObsLabel] = useState("");
  const [newObsDesc, setNewObsDesc] = useState("");

  // Part 11 Dashboard state: Memory Explorer, Cognitive Twin, Skills & Companion
  const [allKnowledge, setAllKnowledge] = useState<PersonalKnowledgeItem[]>([]);
  const [memoryQuery, setMemoryQuery] = useState("");
  const [memoryDomainFilter, setMemoryDomainFilter] = useState("all");
  const [memoryHits, setMemoryHits] = useState<HistoricalSearchHit[]>([]);
  const [isSearchingMemory, setIsSearchingMemory] = useState(false);

  const [twinEpisodes, setTwinEpisodes] = useState<DecisionEpisode[]>([]);
  const [twinPredictions, setTwinPredictions] = useState<DecisionPrediction[]>([]);
  const [twinCalibration, setTwinCalibration] = useState<TwinCalibration | null>(null);
  const [simScenario, setSimScenario] = useState("");
  const [simDomain, setSimDomain] = useState("trading");
  const [isSimulatingTwin, setIsSimulatingTwin] = useState(false);
  const [epDomain, setEpDomain] = useState("trading");
  const [epSituation, setEpSituation] = useState("");
  const [epDecision, setEpDecision] = useState("");
  const [epReasons, setEpReasons] = useState("");
  const [comparePredId, setComparePredId] = useState<string | null>(null);
  const [compareActualDecision, setCompareActualDecision] = useState("");
  const [compareActualOutcome, setCompareActualOutcome] = useState("");

  const [skillsCatalog, setSkillsCatalog] = useState<SkillDescriptor[]>([]);
  const [companionStatus, setCompanionStatus] = useState<CompanionStatus | null>(null);
  const [skillApprovals, setSkillApprovals] = useState<SkillApprovalRequest[]>([]);
  const [skillAuditLogs, setSkillAuditLogs] = useState<SkillAuditLog[]>([]);

  const loadAll = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      const [prof, domList, obsList, histList, learnStat, ingStat, discList, pcm] =
        await Promise.all([
          fetchCognitiveProfile(),
          fetchDomainProfiles(),
          fetchProfileObservations({ include_rejected: true, include_archived: true }),
          fetchProfileHistory(30),
          fetchLearningStatus(),
          fetchHistoricalIngestionStatus(),
          fetchDiscoverySessions(),
          fetchPersonalCognitiveModel(),
        ]);
      const [
        knowAll,
        episodes,
        predictions,
        calibration,
        skills,
        companion,
        approvals,
        audits,
      ] = await Promise.all([
        fetchPersonalKnowledge({ include_archived: true }).catch(() => [] as PersonalKnowledgeItem[]),
        fetchTwinEpisodes().catch(() => [] as DecisionEpisode[]),
        fetchTwinPredictions().catch(() => [] as DecisionPrediction[]),
        fetchTwinCalibration().catch(() => null),
        fetchSkillsCatalog().catch(() => [] as SkillDescriptor[]),
        fetchCompanionStatus().catch(() => null),
        fetchSkillApprovals().catch(() => [] as SkillApprovalRequest[]),
        fetchSkillAuditLogs().catch(() => [] as SkillAuditLog[]),
      ]);
      setProfile(prof);
      setDomainProfiles(domList);
      setObservations(obsList);
      setHistory(histList);
      setLearningStatus(learnStat);
      setIngestionStatus(ingStat);
      setDiscoverySessions(discList);
      setPcmModel(pcm);
      setAllKnowledge(knowAll);
      setTwinEpisodes(episodes);
      setTwinPredictions(predictions);
      setTwinCalibration(calibration);
      setSkillsCatalog(skills);
      setCompanionStatus(companion);
      setSkillApprovals(approvals);
      setSkillAuditLogs(audits);
      setActiveDiscovery((prev) => {
        if (prev) {
          const refreshed = discList.find((d) => d.id === prev.id);
          if (refreshed) return refreshed;
        }
        return discList.find((d) => d.status === "active" || d.status === "paused") || discList[0] || null;
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load cognitive profile.");
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    if (isOpen) {
      setNotice(null);
      void loadAll();
    }
  }, [isOpen, loadAll]);

  if (!isOpen) return null;

  const handlePreferenceUpdate = async (patch: {
    preferred_depth?: PreferredDepth;
    challenge_openness?: ChallengeOpenness;
    technical_level?: string;
  }) => {
    setError(null);
    setNotice(null);
    try {
      await submitProfileFeedback({
        feedback_type: "preference_edit",
        ...patch,
      });
      setNotice("Cognitive profile preferences updated.");
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save preference.");
    }
  };

  const handleCreateKnowledge = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newKnowTitle.trim() || !newKnowValue.trim()) return;
    setError(null);
    setNotice(null);
    try {
      const derivedKey =
        newKnowCategory === "identity" && newKnowTitle.trim().toLowerCase() === "name"
          ? "user.name"
          : newKnowCategory === "identity" && newKnowTitle.trim().toLowerCase() === "location"
            ? "user.location"
            : undefined;
      await createManualKnowledge({
        key: derivedKey,
        category: newKnowCategory,
        domain: newKnowCategory === "identity" ? "general" : newKnowDomain,
        title: newKnowTitle.trim(),
        value: newKnowValue.trim(),
      });
      setNewKnowTitle("");
      setNewKnowValue("");
      setNotice("Saved user-reported fact to persistent profile.");
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to add personal fact.");
    }
  };

  const startEditKnowledge = (item: PersonalKnowledgeItem) => {
    setEditingKnowId(item.id);
    setEditKnowTitle(item.title);
    setEditKnowValue(item.value || item.content);
  };

  const handleSaveKnowledge = async (id: string) => {
    setError(null);
    setNotice(null);
    try {
      await updateManualKnowledge(id, {
        title: editKnowTitle.trim(),
        value: editKnowValue.trim(),
      });
      setEditingKnowId(null);
      setNotice("Personal knowledge entry updated.");
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update entry.");
    }
  };

  const handleDeleteKnowledge = async (id: string) => {
    setError(null);
    setNotice(null);
    try {
      await deletePersonalKnowledge(id);
      setNotice("Personal knowledge entry deleted.");
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete entry.");
    }
  };

  const handleCreateObservation = async (e: React.FormEvent) => {
    e.preventDefault();
    if (newObsLabel.trim().length < 3 || newObsDesc.trim().length < 5) return;
    setError(null);
    setNotice(null);
    try {
      await createManualObservation({
        category: newObsCategory,
        label: newObsLabel.trim(),
        description: newObsDesc.trim(),
        domains: [newObsDomain],
        confirmed: true,
      });
      setNewObsLabel("");
      setNewObsDesc("");
      setNotice("Added self-reported pattern to cognitive profile.");
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to add observation.");
    }
  };

  const handleObsAction = async (observationId: string, action: "confirm" | "reject") => {
    setBusyObsId(observationId);
    setError(null);
    setNotice(null);
    try {
      await patchProfileObservation(observationId, { action });
      setNotice(
        action === "confirm"
          ? "Observation confirmed and locked against downgrade."
          : "Observation rejected and excluded from personalization."
      );
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update observation.");
    } finally {
      setBusyObsId(null);
    }
  };

  const handleDeleteObs = async (observationId: string) => {
    setBusyObsId(observationId);
    setError(null);
    try {
      await deleteProfileObservation(observationId);
      setNotice("Observation removed.");
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete observation.");
    } finally {
      setBusyObsId(null);
    }
  };

  const startEditing = (obs: ProfileObservation) => {
    setEditingObsId(obs.id);
    setEditLabel(obs.label);
    setEditDescription(obs.description);
  };

  const saveCorrection = async (observationId: string) => {
    setBusyObsId(observationId);
    setError(null);
    try {
      await patchProfileObservation(observationId, {
        action: "correct",
        label: editLabel.trim(),
        description: editDescription.trim(),
      });
      setEditingObsId(null);
      setNotice("Observation correction saved.");
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save correction.");
    } finally {
      setBusyObsId(null);
    }
  };

  const handleRunLearningNow = async () => {
    setIsRunningCycle(true);
    setError(null);
    setNotice(null);
    try {
      const res = await triggerLearningCycle();
      setNotice(
        `Processed ${res.processed} turn(s): ${res.completed} completed, ${res.deferred} deferred.`
      );
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to process learning queue.");
    } finally {
      setIsRunningCycle(false);
    }
  };

  const handleToggleLearningPause = async () => {
    if (!learningStatus) return;
    setError(null);
    setNotice(null);
    try {
      const res = learningStatus.learning_paused
        ? await resumeAutomaticLearning()
        : await pauseAutomaticLearning();
      setNotice(
        res.learning_paused
          ? "Automatic continuous learning paused. Normal chat continues unaffected."
          : "Automatic continuous learning resumed."
      );
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update learning state.");
    }
  };

  const handleRetryFailedJobs = async () => {
    setError(null);
    setNotice(null);
    try {
      const res = await retryFailedLearningJobs();
      setNotice(`Queued ${res.retried} failed job(s) for retry.`);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to retry failed learning jobs.");
    }
  };

  const handleRunIngestionNow = async () => {
    setIsRunningIngestion(true);
    setError(null);
    setNotice(null);
    try {
      const res = await runHistoricalIngestion({ batch_size: 8, use_llm: false });
      setIngestionStatus(res);
      setNotice(
        `Historical analysis ${res.status}: ${res.completed_conversations}/${res.total_conversations} chats analyzed (${res.total_stored_insights} stored insights).`
      );
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run historical analysis.");
    } finally {
      setIsRunningIngestion(false);
    }
  };

  const handleRestoreObs = async (observationId: string) => {
    setBusyObsId(observationId);
    setError(null);
    try {
      const res = await restoreProfileRecord("observation", observationId);
      setNotice(`Observation restored to ${res.restored_status}.`);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to restore observation.");
    } finally {
      setBusyObsId(null);
    }
  };

  const handleRestoreKnow = async (knowledgeId: string) => {
    setError(null);
    try {
      const res = await restoreProfileRecord("personal_knowledge", knowledgeId);
      setNotice(`Memory record restored to ${res.restored_status}.`);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to restore memory record.");
    }
  };

  const handleSearchMemory = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!memoryQuery.trim()) return;
    setIsSearchingMemory(true);
    setError(null);
    try {
      const res = await searchHistoricalMemories(
        memoryQuery.trim(),
        memoryDomainFilter === "all" ? undefined : memoryDomainFilter
      );
      setMemoryHits(res.hits);
      setNotice(`Found ${res.total} historical memory match(es).`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Memory search failed.");
    } finally {
      setIsSearchingMemory(false);
    }
  };

  const handleSimulateTwin = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!simScenario.trim()) return;
    setIsSimulatingTwin(true);
    setError(null);
    setNotice(null);
    try {
      const pred = await simulateTwinDecision({
        scenario: simScenario.trim(),
        domain: simDomain,
      });
      setTwinPredictions((prev) => [pred, ...prev]);
      setSimScenario("");
      setNotice("Decision prediction generated (clearly flagged as non-factual simulation).");
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Decision simulation failed.");
    } finally {
      setIsSimulatingTwin(false);
    }
  };

  const handleAddEpisode = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!epSituation.trim() || !epDecision.trim()) return;
    setError(null);
    try {
      await createTwinEpisode({
        domain: epDomain,
        situation: epSituation.trim(),
        decision: epDecision.trim(),
        user_stated_reasons: epReasons.trim() || undefined,
      });
      setEpSituation("");
      setEpDecision("");
      setEpReasons("");
      setNotice("Decision episode logged.");
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save decision episode.");
    }
  };

  const handleComparePred = async (predictionId: string) => {
    if (!compareActualDecision.trim()) return;
    setError(null);
    try {
      await compareTwinPrediction(predictionId, {
        actual_decision: compareActualDecision.trim(),
        actual_outcome: compareActualOutcome.trim() || undefined,
      });
      setComparePredId(null);
      setCompareActualDecision("");
      setCompareActualOutcome("");
      setNotice("Actual decision compared and twin calibration updated.");
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to compare prediction.");
    }
  };

  const handleSkillApprovalDecision = async (approvalId: string, decision: "approved" | "denied") => {
    setError(null);
    try {
      await decideSkillApproval(approvalId, decision);
      setNotice(`Skill approval request ${decision}.`);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update approval.");
    }
  };

  const handleEmergencyStopToggle = async (stop: boolean) => {
    setError(null);
    try {
      if (stop) {
        await triggerSkillsEmergencyStop();
        setNotice("Emergency stop activated — risky skills and companion OS calls halted.");
      } else {
        await resetSkillsEmergencyStop();
        setNotice("Emergency stop reset.");
      }
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to toggle emergency stop.");
    }
  };

  const filteredObservations = observations.filter((obs) => {
    if (statusFilter === "active") {
      return obs.status !== "rejected" && obs.status !== "archived" && obs.status !== "needs_review";
    }
    if (statusFilter === "biases") {
      return (
        obs.is_bias_category &&
        obs.status !== "rejected" &&
        obs.status !== "archived" &&
        obs.status !== "needs_review"
      );
    }
    if (statusFilter === "needs_review") return obs.status === "needs_review";
    if (statusFilter === "archived") return obs.status === "archived";
    if (statusFilter === "rejected") return obs.status === "rejected";
    return true;
  });

  const renderKnowledgeCards = (items: PersonalKnowledgeItem[]) => (
    <div className="pci-knowledge-list">
      {items.map((k) => {
        const isEditing = editingKnowId === k.id;
        return (
          <div key={k.id} className="pci-knowledge-card">
            <div className="pci-knowledge-head">
              <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                <strong>{k.title}</strong>
                <span className="pci-cat-badge">{CATEGORY_LABELS[k.category] || k.category}</span>
                <span className="pci-domain-tag">{k.domain}</span>
                <span className={`pci-status-badge ${k.status === "user_confirmed" ? "user_confirmed" : ""}`}>
                  {k.source_type === "explicit_user_statement" || k.source_type === "user_reported"
                    ? "User-reported"
                    : "Inferred"}
                </span>
              </div>
              <div style={{ display: "flex", gap: 6 }}>
                <button
                  type="button"
                  className="pci-action-btn"
                  onClick={() => (isEditing ? setEditingKnowId(null) : startEditKnowledge(k))}
                  title="Edit"
                >
                  <Edit3 size={12} />
                </button>
                <button
                  type="button"
                  className="pci-action-btn reject"
                  onClick={() => void handleDeleteKnowledge(k.id)}
                  title="Delete"
                >
                  <Trash2 size={12} />
                </button>
              </div>
            </div>
            {isEditing ? (
              <div className="pci-edit-box">
                <input
                  type="text"
                  className="field-input"
                  value={editKnowTitle}
                  onChange={(e) => setEditKnowTitle(e.target.value)}
                  placeholder="Title"
                />
                <input
                  type="text"
                  className="field-input"
                  value={editKnowValue}
                  onChange={(e) => setEditKnowValue(e.target.value)}
                  placeholder="Value"
                />
                <button
                  type="button"
                  className="btn-primary"
                  onClick={() => void handleSaveKnowledge(k.id)}
                >
                  Save
                </button>
              </div>
            ) : (
              <p>{k.content}</p>
            )}
          </div>
        );
      })}
    </div>
  );

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Personal Cognitive Intelligence">
      <div className="settings-modal pci-modal">
        <div className="modal-header">
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <BrainCircuit size={20} style={{ color: "var(--accent)" }} />
            <div>
              <h3 className="modal-title">Personal Cognitive Intelligence</h3>
              <p className="modal-subtitle">
                Global identity, domain profiles, preferences, reasoning patterns, and bias safeguards
                {profile ? ` • Profile v${profile.version}` : ""}
              </p>
            </div>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <button
              type="button"
              className="icon-btn"
              onClick={() => void loadAll()}
              disabled={isLoading}
              title="Refresh profile"
              aria-label="Refresh profile"
            >
              <RefreshCw size={16} className={isLoading ? "spin" : ""} />
            </button>
            <button type="button" className="icon-btn" onClick={onClose} aria-label="Close modal">
              <X size={18} />
            </button>
          </div>
        </div>

        <div className="pci-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "overview"}
            className={`pci-tab ${activeTab === "overview" ? "active" : ""}`}
            onClick={() => setActiveTab("overview")}
          >
            <Sparkles size={14} />
            <span>Identity & Facts</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "pcm"}
            className={`pci-tab ${activeTab === "pcm" ? "active" : ""}`}
            onClick={() => setActiveTab("pcm")}
          >
            <BrainCircuit size={14} />
            <span>Cognitive Model {pcmModel ? `(v${pcmModel.version_number})` : ""}</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "domains"}
            className={`pci-tab ${activeTab === "domains" ? "active" : ""}`}
            onClick={() => setActiveTab("domains")}
          >
            <Layers size={14} />
            <span>Domains ({domainProfiles.length})</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "memory"}
            className={`pci-tab ${activeTab === "memory" ? "active" : ""}`}
            onClick={() => setActiveTab("memory")}
          >
            <Search size={14} />
            <span>Memory Explorer ({allKnowledge.length})</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "twin"}
            className={`pci-tab ${activeTab === "twin" ? "active" : ""}`}
            onClick={() => setActiveTab("twin")}
          >
            <GitBranch size={14} />
            <span>Cognitive Twin ({twinPredictions.length})</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "discovery"}
            className={`pci-tab ${activeTab === "discovery" ? "active" : ""}`}
            onClick={() => setActiveTab("discovery")}
          >
            <Compass size={14} />
            <span>
              Discovery
              {discoverySessions.some((s) => s.status === "active") ? " (Active)" : ""}
            </span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "observations"}
            className={`pci-tab ${activeTab === "observations" ? "active" : ""}`}
            onClick={() => setActiveTab("observations")}
          >
            <ShieldCheck size={14} />
            <span>Patterns & Biases ({observations.filter((o) => o.status !== "rejected").length})</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "skills"}
            className={`pci-tab ${activeTab === "skills" ? "active" : ""}`}
            onClick={() => setActiveTab("skills")}
          >
            <Terminal size={14} />
            <span>
              Skills & OS
              {skillApprovals.some((a) => a.status === "pending")
                ? ` (${skillApprovals.filter((a) => a.status === "pending").length} Pending)`
                : ""}
            </span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "learning"}
            className={`pci-tab ${activeTab === "learning" ? "active" : ""}`}
            onClick={() => setActiveTab("learning")}
          >
            <Activity size={14} />
            <span>
              Learning Queue
              {learningStatus && learningStatus.pending_count > 0
                ? ` (${learningStatus.pending_count})`
                : ""}
            </span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "history"}
            className={`pci-tab ${activeTab === "history" ? "active" : ""}`}
            onClick={() => setActiveTab("history")}
          >
            <History size={14} />
            <span>History ({history.length})</span>
          </button>
        </div>

        <div className="modal-body pci-modal-body">
          {error && <div className="settings-alert err">{error}</div>}
          {notice && <div className="settings-alert ok">{notice}</div>}

          {isLoading && !profile ? (
            <div className="pci-loading-box">
              <Loader2 size={20} className="spin" />
              <span>Loading cognitive profile...</span>
            </div>
          ) : (
            <>
              {activeTab === "overview" && profile && (
                <div className="pci-section-stack">
                  <div className="pci-summary-card">
                    <div className="pci-summary-label">Current Cognitive Synthesis</div>
                    <p className="pci-summary-text">{profile.summary}</p>
                  </div>

                  <div className="settings-grid-3">
                    <div className="field-group">
                      <label>Preferred Explanation Depth</label>
                      <select
                        className="field-input"
                        value={profile.preferred_depth}
                        onChange={(e) =>
                          void handlePreferenceUpdate({
                            preferred_depth: e.target.value as PreferredDepth,
                          })
                        }
                      >
                        <option value="concise">Concise (direct & dense)</option>
                        <option value="balanced">Balanced (why + structure)</option>
                        <option value="detailed">Detailed (deep walkthrough)</option>
                      </select>
                    </div>

                    <div className="field-group">
                      <label>Challenge Openness</label>
                      <select
                        className="field-input"
                        value={profile.challenge_openness}
                        onChange={(e) =>
                          void handlePreferenceUpdate({
                            challenge_openness: e.target.value as ChallengeOpenness,
                          })
                        }
                      >
                        <option value="high">High (challenge weak assumptions)</option>
                        <option value="medium">Medium (flag clear flaws)</option>
                        <option value="low">Low (gentle alternatives only)</option>
                      </select>
                    </div>

                    <div className="field-group">
                      <label>Technical Level</label>
                      <select
                        className="field-input"
                        value={profile.technical_level}
                        onChange={(e) =>
                          void handlePreferenceUpdate({ technical_level: e.target.value })
                        }
                      >
                        <option value="advanced">Advanced</option>
                        <option value="intermediate">Intermediate</option>
                        <option value="foundational">Foundational</option>
                      </select>
                    </div>
                  </div>

                  <form className="pci-add-form" onSubmit={(e) => void handleCreateKnowledge(e)}>
                    <div className="pci-summary-label">Add Personal Fact, Experience, or Preference</div>
                    <div className="settings-grid-2">
                      <div className="field-group">
                        <label>Category</label>
                        <select
                          className="field-input"
                          value={newKnowCategory}
                          onChange={(e) => setNewKnowCategory(e.target.value as KnowledgeCategory)}
                        >
                          <option value="identity">Identity (Name, Location, Role)</option>
                          <option value="domain_interest">Interest / Curiosity</option>
                          <option value="domain_learning">Actively Learning</option>
                          <option value="domain_knowledge">Theoretical Knowledge</option>
                          <option value="domain_experience">Practical / Professional Experience</option>
                          <option value="domain_expertise">Domain Skill / Expertise</option>
                          <option value="domain_preference">Domain Preference</option>
                          <option value="communication_preference">Communication Preference</option>
                          <option value="learning_preference">Learning Preference</option>
                        </select>
                      </div>
                      <div className="field-group">
                        <label>Domain</label>
                        <select
                          className="field-input"
                          value={newKnowCategory === "identity" ? "general" : newKnowDomain}
                          disabled={newKnowCategory === "identity"}
                          onChange={(e) => setNewKnowDomain(e.target.value)}
                        >
                          {DOMAIN_OPTIONS.map((d) => (
                            <option key={d.value} value={d.value}>
                              {d.label}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>
                    <div className="settings-grid-2">
                      <input
                        type="text"
                        className="field-input"
                        placeholder="Label (e.g. Name, Trading Experience, Swing Style)"
                        value={newKnowTitle}
                        onChange={(e) => setNewKnowTitle(e.target.value)}
                        required
                      />
                      <input
                        type="text"
                        className="field-input"
                        placeholder="Value (e.g. ABC, 3 years of trading, Python)"
                        value={newKnowValue}
                        onChange={(e) => setNewKnowValue(e.target.value)}
                        required
                      />
                    </div>
                    <div style={{ display: "flex", justifyContent: "flex-end" }}>
                      <button type="submit" className="btn-primary">
                        <Plus size={14} style={{ marginRight: 5 }} />
                        Add User-Reported Entry
                      </button>
                    </div>
                  </form>

                  <div className="field-group">
                    <label>Stored Personal Identity & Domain Knowledge ({profile.personal_knowledge.length})</label>
                    {profile.personal_knowledge.length === 0 ? (
                      <p className="pci-muted-note">
                        No personal facts or domain experience recorded yet. Facts like "My name is..."
                        or "I have 3 years of trading experience" appear here across all chats.
                      </p>
                    ) : (
                      renderKnowledgeCards(profile.personal_knowledge)
                    )}
                  </div>
                </div>
              )}

              {activeTab === "pcm" && pcmModel && (
                <div className="pci-section-stack">
                  <div className="pci-learning-toolbar">
                    <div>
                      <div className="pci-summary-label">
                        Personal Cognitive Model v{pcmModel.version_number} •{" "}
                        {Math.round(pcmModel.confidence_score * 100)}% Avg Confidence
                      </div>
                      <p className="pci-muted-note">{pcmModel.summary}</p>
                    </div>
                    <div className="pci-obs-actions">
                      <button
                        type="button"
                        className="btn-secondary"
                        disabled={isConsolidatingPcm}
                        onClick={() => {
                          setIsConsolidatingPcm(true);
                          void consolidatePersonalCognitiveModel(false)
                            .then((updated) => {
                              setPcmModel(updated);
                              setNotice(`PCM consolidated (v${updated.version_number}).`);
                              return loadAll();
                            })
                            .finally(() => setIsConsolidatingPcm(false));
                        }}
                      >
                        {isConsolidatingPcm ? "Consolidating..." : "Consolidate PCM"}
                      </button>
                      {pcmModel.version_number > 1 && (
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={() => {
                            void comparePersonalCognitiveModelVersions(
                              pcmModel.version_number - 1,
                              pcmModel.version_number
                            ).then((d) => setPcmDiff(d));
                          }}
                        >
                          Compare v{pcmModel.version_number - 1} → v{pcmModel.version_number}
                        </button>
                      )}
                    </div>
                  </div>

                  {pcmDiff && (
                    <div className="pci-obs-card">
                      <div className="pci-summary-label">
                        Version Diff (v{pcmDiff.from_version} → v{pcmDiff.to_version})
                      </div>
                      <p className="pci-muted-note">{pcmDiff.change_description}</p>
                      {pcmDiff.added_items.length > 0 && (
                        <div className="pci-mini-item">Added: {pcmDiff.added_items.join(", ")}</div>
                      )}
                      {pcmDiff.promoted_items.length > 0 && (
                        <div className="pci-mini-item">Promoted: {pcmDiff.promoted_items.join(", ")}</div>
                      )}
                      {pcmDiff.status_changes.length > 0 && (
                        <div className="pci-mini-item">Status changes: {pcmDiff.status_changes.join(" • ")}</div>
                      )}
                      {pcmDiff.removed_items.length > 0 && (
                        <div className="pci-mini-item">Removed/Excluded: {pcmDiff.removed_items.join(", ")}</div>
                      )}
                    </div>
                  )}

                  <div className="pci-summary-label">Level 1 — General Cognitive Dimensions</div>
                  <div className="pci-domain-grid">
                    {(
                      [
                        pcmModel.general_profile.reasoning,
                        pcmModel.general_profile.decision_making,
                        pcmModel.general_profile.problem_solving,
                        pcmModel.general_profile.learning,
                        pcmModel.general_profile.behavioral,
                        pcmModel.general_profile.cognitive_biases,
                      ] as const
                    ).map((sec) => {
                      const established = [...sec.confirmed_items, ...sec.validated_items];
                      return (
                        <div key={sec.dimension} className="pci-obs-card">
                          <div className="pci-obs-header" style={{ marginBottom: 6 }}>
                            <strong>{sec.title}</strong>
                            <span className="pci-cat-badge">{sec.summary}</span>
                          </div>
                          {sec.insufficient_evidence && (
                            <p className="pci-muted-note">
                              Insufficient multi-situation evidence to conclude yet.
                            </p>
                          )}
                          {established.map((item) => (
                            <div key={item.id} className="pci-mini-item" style={{ marginTop: 4 }}>
                              <div>
                                <strong>{item.label}</strong> ({item.validation_status},{" "}
                                {Math.round(item.confidence * 100)}%)
                              </div>
                              <div className="pci-muted-note">{item.description}</div>
                              <div className="pci-obs-actions" style={{ marginTop: 4 }}>
                                {!item.user_confirmed && (
                                  <button
                                    type="button"
                                    className="pci-action-btn confirm"
                                    onClick={() => void handleObsAction(item.id, "confirm")}
                                  >
                                    Confirm
                                  </button>
                                )}
                                <button
                                  type="button"
                                  className="pci-action-btn reject"
                                  onClick={() => void handleObsAction(item.id, "reject")}
                                >
                                  Reject
                                </button>
                              </div>
                            </div>
                          ))}
                          {sec.provisional_hypotheses.length > 0 && (
                            <div style={{ marginTop: 6 }}>
                              <div className="pci-domain-subhead">
                                Provisional Hypotheses ({sec.provisional_hypotheses.length})
                              </div>
                              {sec.provisional_hypotheses.map((p) => (
                                <div key={p.id} className="pci-mini-item">
                                  [Tentative] {p.label} — {p.description}
                                </div>
                              ))}
                            </div>
                          )}
                          {sec.contradictions.length > 0 && (
                            <p className="pci-muted-note" style={{ marginTop: 4 }}>
                              Contradictions: {sec.contradictions.join(" • ")}
                            </p>
                          )}
                        </div>
                      );
                    })}
                  </div>

                  {Object.keys(pcmModel.domain_profiles).length > 0 && (
                    <div>
                      <div className="pci-summary-label" style={{ marginBottom: 6 }}>
                        Level 2 — Domain-Specific Cognitive Profiles
                      </div>
                      <div className="pci-obs-list">
                        {Object.values(pcmModel.domain_profiles).map((dp) => (
                          <div key={dp.domain} className="pci-obs-card">
                            <div className="pci-obs-header">
                              <strong>{dp.display_name}</strong>
                              <span className="pci-conf-badge">
                                {Math.round(dp.confidence * 100)}% • {dp.validation_status}
                              </span>
                            </div>
                            <p className="pci-muted-note">
                              Reasoning: {dp.reasoning_patterns.length} • Decisions: {dp.decision_patterns.length} •
                              Problem-solving: {dp.problem_solving_patterns.length} • Biases: {dp.potential_biases.length} •
                              Provisional: {dp.provisional_hypotheses.length}
                            </p>
                            {dp.uncertainties.length > 0 && (
                              <p className="pci-muted-note" style={{ marginTop: 4 }}>
                                Uncertainties: {dp.uncertainties.join(" • ")}
                              </p>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {pcmModel.general_profile.overall_uncertainties.length > 0 && (
                    <div className="pci-obs-card">
                      <div className="pci-summary-label">Model Uncertainties & Flagged Conflicts</div>
                      {pcmModel.general_profile.overall_uncertainties.map((u, idx) => (
                        <div key={idx} className="pci-muted-note">• {u}</div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {activeTab === "domains" && (
                <div className="pci-section-stack">
                  <div className="pci-learning-toolbar">
                    <span className="pci-muted-note">
                      Each domain separates interests, active learning, practical/professional experience,
                      verified skills, projects, and biases without cross-domain extrapolation.
                    </span>
                    <button
                      type="button"
                      className="btn-secondary"
                      disabled={isLoading}
                      onClick={() => {
                        void consolidateDomainProfiles().then((res) => {
                          setNotice(
                            `Consolidated ${res.domains_processed} domain(s): ${res.expertise_promotions} expertise promotion(s), ${res.dynamic_domains_created} dynamic domain(s).`
                          );
                          return loadAll();
                        });
                      }}
                    >
                      Consolidate Domains
                    </button>
                  </div>
                  {domainProfiles.length === 0 ? (
                    <p className="pci-muted-note">
                      No domain-specific entries yet. Mention interests, learning topics, experience, or
                      projects in chat, or add one in Identity & Facts.
                    </p>
                  ) : (
                    domainProfiles.map((dp) => {
                      const learnAndInterest = [
                        ...(dp.learning_topics || []),
                        ...(dp.interests || []),
                      ];
                      const knowAreas = [
                        ...(dp.theoretical_knowledge || []),
                        ...dp.knowledge.filter(
                          (k) =>
                            !learnAndInterest.some((li) => li.id === k.id) &&
                            !(dp.theoretical_knowledge || []).some((tk) => tk.id === k.id)
                        ),
                      ];
                      const expItems = [
                        ...(dp.professional_experience || []),
                        ...(dp.practical_experience || []),
                        ...dp.experience.filter(
                          (ex) =>
                            !(dp.professional_experience || []).some((p) => p.id === ex.id) &&
                            !(dp.practical_experience || []).some((pr) => pr.id === ex.id)
                        ),
                      ];
                      const projectItems = dp.projects || [];
                      return (
                      <div key={dp.domain} className="pci-obs-card">
                        <div className="pci-obs-header" style={{ marginBottom: 8 }}>
                          <div>
                            <div className="pci-obs-badges" style={{ marginBottom: 4 }}>
                              {dp.parent_domain && (
                                <span className="pci-domain-tag">
                                  Parent: {dp.parent_domain.replace(/_/g, " ")}
                                </span>
                              )}
                              {dp.validation_status && (
                                <span className="pci-cat-badge">
                                  {dp.validation_status.replace(/_/g, " ")}
                                </span>
                              )}
                              {dp.confidence !== undefined && dp.confidence > 0 && (
                                <span className="pci-conf-badge">
                                  {Math.round(dp.confidence * 100)}% confidence
                                </span>
                              )}
                            </div>
                            <h4 className="pci-obs-title" style={{ textTransform: "uppercase", letterSpacing: "0.04em" }}>
                              {dp.display_name || `${dp.domain.replace(/_/g, " ")} PROFILE`}
                            </h4>
                            {dp.description && (
                              <p className="pci-muted-note" style={{ marginTop: 3 }}>
                                {dp.description}
                              </p>
                            )}
                          </div>
                          <span className="pci-muted-note" style={{ fontSize: "0.75rem" }}>
                            {dp.last_observed_at
                              ? `Updated ${new Date(dp.last_observed_at).toLocaleDateString()}`
                              : "Isolated Domain"}
                          </span>
                        </div>
                        <div className="pci-domain-grid">
                          <div>
                            <div className="pci-domain-subhead">Learning & Interests ({learnAndInterest.length})</div>
                            {learnAndInterest.length === 0 ? (
                              <div className="pci-muted-note">None recorded</div>
                            ) : (
                              learnAndInterest.map((e) => (
                                <div key={e.id} className="pci-mini-item">
                                  [{e.proficiency_tier || "learning"}] {e.content}
                                </div>
                              ))
                            )}
                          </div>
                          <div>
                            <div className="pci-domain-subhead">Knowledge Areas ({knowAreas.length})</div>
                            {knowAreas.length === 0 ? (
                              <div className="pci-muted-note">None recorded</div>
                            ) : (
                              knowAreas.map((e) => <div key={e.id} className="pci-mini-item">{e.content}</div>)
                            )}
                          </div>
                          <div>
                            <div className="pci-domain-subhead">Practical & Pro Experience ({expItems.length})</div>
                            {expItems.length === 0 ? (
                              <div className="pci-muted-note">None stated yet</div>
                            ) : (
                              expItems.map((e) => (
                                <div key={e.id} className="pci-mini-item">
                                  [{e.proficiency_tier?.replace(/_/g, " ") || "experience"}] {e.content}
                                </div>
                              ))
                            )}
                          </div>
                          <div>
                            <div className="pci-domain-subhead">Skills & Expertise ({dp.expertise.length})</div>
                            {dp.expertise.length === 0 ? (
                              <div className="pci-muted-note">None evidenced yet</div>
                            ) : (
                              dp.expertise.map((e) => (
                                <div key={e.id} className="pci-mini-item">
                                  [{e.proficiency_tier?.replace(/_/g, " ") || "skill"}] {e.content}
                                </div>
                              ))
                            )}
                          </div>
                          <div>
                            <div className="pci-domain-subhead">Projects ({projectItems.length})</div>
                            {projectItems.length === 0 ? (
                              <div className="pci-muted-note">No projects linked yet</div>
                            ) : (
                              projectItems.map((p) => (
                                <div key={p.id} className="pci-mini-item">
                                  {p.title}: {p.summary}
                                </div>
                              ))
                            )}
                          </div>
                          <div>
                            <div className="pci-domain-subhead">Preferences ({dp.preferences.length})</div>
                            {dp.preferences.length === 0 ? (
                              <div className="pci-muted-note">None recorded</div>
                            ) : (
                              dp.preferences.map((e) => <div key={e.id} className="pci-mini-item">{e.content}</div>)
                            )}
                          </div>
                          <div>
                            <div className="pci-domain-subhead">Behavioral Patterns ({dp.behavioral_patterns.length})</div>
                            {dp.behavioral_patterns.length === 0 ? (
                              <div className="pci-muted-note">None observed</div>
                            ) : (
                              dp.behavioral_patterns.map((o) => <div key={o.id} className="pci-mini-item">{o.label}</div>)
                            )}
                          </div>
                          <div>
                            <div className="pci-domain-subhead">Reasoning Patterns ({dp.reasoning_patterns.length})</div>
                            {dp.reasoning_patterns.length === 0 ? (
                              <div className="pci-muted-note">None observed</div>
                            ) : (
                              dp.reasoning_patterns.map((o) => <div key={o.id} className="pci-mini-item">{o.label}</div>)
                            )}
                          </div>
                          <div>
                            <div className="pci-domain-subhead">Potential Biases ({dp.potential_biases.length})</div>
                            {dp.potential_biases.length === 0 ? (
                              <div className="pci-muted-note">None evidenced</div>
                            ) : (
                              dp.potential_biases.map((o) => (
                                <div key={o.id} className="pci-mini-item">
                                  {o.label} ({STATUS_LABELS[o.status]})
                                </div>
                              ))
                            )}
                          </div>
                        </div>
                      </div>
                      );
                    })
                  )}
                </div>
              )}

              {activeTab === "discovery" && (
                <div className="pci-section-stack">
                  <div className="pci-add-form">
                    <div className="pci-summary-label">Start Guided Cognitive Discovery</div>
                    <p className="pci-muted-note" style={{ marginBottom: 8 }}>
                      Explore reasoning, decision-making, risk assessment, and counterevidence through
                      realistic domain scenarios (or ask naturally in chat).
                    </p>
                    <div className="settings-grid-2">
                      <div className="field-group">
                        <label>Domain</label>
                        <select
                          className="field-input"
                          value={discDomain}
                          onChange={(e) => setDiscDomain(e.target.value)}
                        >
                          {DOMAIN_OPTIONS.map((d) => (
                            <option key={d.value} value={d.value}>
                              {d.label}
                            </option>
                          ))}
                        </select>
                      </div>
                      <div className="field-group">
                        <label>Focus Area (optional)</label>
                        <input
                          type="text"
                          className="field-input"
                          placeholder="e.g. Risk management under drawdowns"
                          value={discFocus}
                          onChange={(e) => setDiscFocus(e.target.value)}
                        />
                      </div>
                    </div>
                    <div style={{ display: "flex", justifyContent: "flex-end", marginTop: 8 }}>
                      <button
                        type="button"
                        className="btn-primary"
                        disabled={isDiscoveryBusy}
                        onClick={() => {
                          setIsDiscoveryBusy(true);
                          setError(null);
                          void startDiscoverySession({
                            domain: discDomain,
                            focus_area: discFocus.trim() || undefined,
                            target_questions: 4,
                          })
                            .then((sess) => {
                              setActiveDiscovery(sess);
                              setDiscFocus("");
                              setNotice(`Started discovery session in '${sess.domain}'.`);
                              return loadAll();
                            })
                            .catch((err) =>
                              setError(err instanceof Error ? err.message : "Failed to start discovery.")
                            )
                            .finally(() => setIsDiscoveryBusy(false));
                        }}
                      >
                        <Compass size={14} style={{ marginRight: 5 }} />
                        {isDiscoveryBusy ? "Starting..." : "Start Discovery Session"}
                      </button>
                    </div>
                  </div>

                  {activeDiscovery && (
                    <div className="pci-obs-card">
                      <div className="pci-obs-header">
                        <div>
                          <div className="pci-obs-badges">
                            <span className={`pci-status-badge ${activeDiscovery.status}`}>
                              {activeDiscovery.status.toUpperCase()}
                            </span>
                            <span className="pci-domain-tag">{activeDiscovery.domain}</span>
                            <span className="pci-conf-badge">
                              Question {activeDiscovery.asked_questions}/{activeDiscovery.target_questions}
                            </span>
                          </div>
                          <h4 className="pci-obs-title">{activeDiscovery.focus_area}</h4>
                        </div>
                        <div className="pci-obs-actions">
                          {activeDiscovery.status === "active" && (
                            <>
                              <button
                                type="button"
                                className="pci-action-btn"
                                disabled={isDiscoveryBusy}
                                onClick={() => {
                                  setIsDiscoveryBusy(true);
                                  void controlDiscoverySession(activeDiscovery.id, "pause")
                                    .then((s) => {
                                      setActiveDiscovery(s);
                                      return loadAll();
                                    })
                                    .finally(() => setIsDiscoveryBusy(false));
                                }}
                              >
                                Pause
                              </button>
                              <button
                                type="button"
                                className="pci-action-btn confirm"
                                disabled={isDiscoveryBusy}
                                onClick={() => {
                                  setIsDiscoveryBusy(true);
                                  void controlDiscoverySession(activeDiscovery.id, "complete")
                                    .then((s) => {
                                      setActiveDiscovery(s);
                                      return loadAll();
                                    })
                                    .finally(() => setIsDiscoveryBusy(false));
                                }}
                              >
                                Finish Summary
                              </button>
                              <button
                                type="button"
                                className="pci-action-btn reject"
                                disabled={isDiscoveryBusy}
                                onClick={() => {
                                  setIsDiscoveryBusy(true);
                                  void controlDiscoverySession(activeDiscovery.id, "cancel")
                                    .then((s) => {
                                      setActiveDiscovery(s);
                                      return loadAll();
                                    })
                                    .finally(() => setIsDiscoveryBusy(false));
                                }}
                              >
                                Cancel
                              </button>
                            </>
                          )}
                          {activeDiscovery.status === "paused" && (
                            <button
                              type="button"
                              className="pci-action-btn confirm"
                              disabled={isDiscoveryBusy}
                              onClick={() => {
                                setIsDiscoveryBusy(true);
                                void controlDiscoverySession(activeDiscovery.id, "resume")
                                  .then((s) => {
                                    setActiveDiscovery(s);
                                    return loadAll();
                                  })
                                  .finally(() => setIsDiscoveryBusy(false));
                              }}
                            >
                              Resume
                            </button>
                          )}
                        </div>
                      </div>

                      {activeDiscovery.turns.length > 0 && (
                        <div className="pci-evidence-list" style={{ marginTop: 10 }}>
                          {activeDiscovery.turns.map((turn) => (
                            <div key={turn.id} className="pci-evidence-item">
                              <div className="pci-evidence-head">
                                <span>Turn {turn.turn_number} ({turn.question_type})</span>
                                <span>{turn.answered_at ? "Answered" : "Awaiting Answer"}</span>
                              </div>
                              <div style={{ marginTop: 4 }}>{turn.question_text}</div>
                              {turn.user_answer_text && (
                                <div className="pci-evidence-excerpt" style={{ marginTop: 6 }}>
                                  Your reasoning: "{turn.user_answer_text}"
                                </div>
                              )}
                            </div>
                          ))}
                        </div>
                      )}

                      {activeDiscovery.status === "active" && activeDiscovery.current_question && (
                        <div className="pci-edit-box" style={{ marginTop: 10 }}>
                          <textarea
                            className="field-input"
                            rows={3}
                            placeholder="Explain your reasoning, alternatives considered, and what evidence would change your mind..."
                            value={discAnswer}
                            onChange={(e) => setDiscAnswer(e.target.value)}
                          />
                          <div style={{ display: "flex", justifyContent: "flex-end" }}>
                            <button
                              type="button"
                              className="btn-primary"
                              disabled={isDiscoveryBusy || discAnswer.trim().length < 2}
                              onClick={() => {
                                setIsDiscoveryBusy(true);
                                setError(null);
                                void submitDiscoveryAnswer(activeDiscovery.id, discAnswer.trim())
                                  .then((updated) => {
                                    setActiveDiscovery(updated);
                                    setDiscAnswer("");
                                    return loadAll();
                                  })
                                  .catch((err) =>
                                    setError(err instanceof Error ? err.message : "Failed to submit answer.")
                                  )
                                  .finally(() => setIsDiscoveryBusy(false));
                              }}
                            >
                              {isDiscoveryBusy ? "Analyzing Reasoning..." : "Submit Natural-Language Answer"}
                            </button>
                          </div>
                        </div>
                      )}

                      {activeDiscovery.status === "completed" && (
                        <div style={{ marginTop: 12 }}>
                          <div className="pci-summary-label">Session Summary</div>
                          <p className="pci-muted-note">{activeDiscovery.summary.headline}</p>
                          {activeDiscovery.summary.alternative_interpretations.length > 0 && (
                            <p className="pci-muted-note" style={{ marginTop: 4 }}>
                              Alternative interpretations:{" "}
                              {activeDiscovery.summary.alternative_interpretations.join(" • ")}
                            </p>
                          )}
                          {activeDiscovery.summary.unknowns.length > 0 && (
                            <p className="pci-muted-note" style={{ marginTop: 4 }}>
                              Still unknown: {activeDiscovery.summary.unknowns.join(" • ")}
                            </p>
                          )}

                          {activeDiscovery.summary.candidate_observations.length > 0 && (
                            <div className="pci-obs-list" style={{ marginTop: 10 }}>
                              {activeDiscovery.summary.candidate_observations.map((cand) => (
                                <div key={cand.id} className="pci-job-row" style={{ flexDirection: "column", alignItems: "stretch", gap: 6 }}>
                                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 6 }}>
                                    <div>
                                      <strong>{cand.label}</strong>{" "}
                                      <span className={`pci-status-badge ${cand.status}`}>
                                        {STATUS_LABELS[cand.status] || cand.status}
                                      </span>{" "}
                                      <span className="pci-cat-badge">
                                        {CATEGORY_LABELS[cand.category] || cand.category}
                                      </span>
                                    </div>
                                    <div className="pci-obs-actions">
                                      {(
                                        [
                                          ["confirm", "Confirm"],
                                          ["mark_domain_specific", "Domain-Only"],
                                          ["investigate_more", "Investigate More"],
                                          ["reject", "Reject"],
                                        ] as [DiscoveryValidationAction, string][]
                                      ).map(([act, lbl]) => (
                                        <button
                                          key={act}
                                          type="button"
                                          className={`pci-action-btn ${act === "confirm" ? "confirm" : act === "reject" ? "reject" : ""}`}
                                          disabled={isDiscoveryBusy}
                                          onClick={() => {
                                            setIsDiscoveryBusy(true);
                                            void validateDiscoveryObservation(activeDiscovery.id, {
                                              observation_id: cand.id,
                                              action: act,
                                              domain: activeDiscovery.domain,
                                            })
                                              .then(() => {
                                                setNotice(`Updated '${cand.label}' (${act}).`);
                                                return loadAll();
                                              })
                                              .finally(() => setIsDiscoveryBusy(false));
                                          }}
                                        >
                                          {lbl}
                                        </button>
                                      ))}
                                    </div>
                                  </div>
                                  <span className="pci-muted-note">{cand.description}</span>
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  )}

                  {discoverySessions.length > 1 && (
                    <div className="pci-jobs-list">
                      <div className="pci-summary-label">Recent Discovery Sessions</div>
                      {discoverySessions.map((ds) => (
                        <button
                          key={ds.id}
                          type="button"
                          className="pci-job-row"
                          style={{ width: "100%", textAlign: "left", cursor: "pointer" }}
                          onClick={() => setActiveDiscovery(ds)}
                        >
                          <div>
                            <span className={`pci-status-badge ${ds.status}`}>{ds.status}</span>
                            <span className="pci-domain-tag" style={{ marginLeft: 8 }}>{ds.domain}</span>
                            <span style={{ marginLeft: 8 }}>{ds.focus_area}</span>
                          </div>
                          <span className="pci-muted-note">
                            {ds.asked_questions}/{ds.target_questions} Q
                          </span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {activeTab === "observations" && (
                <div className="pci-section-stack">
                  <form className="pci-add-form" onSubmit={(e) => void handleCreateObservation(e)}>
                    <div className="pci-summary-label">Report Behavioral Pattern or Possible Bias</div>
                    <div className="settings-grid-2">
                      <select
                        className="field-input"
                        value={newObsCategory}
                        onChange={(e) => setNewObsCategory(e.target.value as ObservationCategory)}
                      >
                        <option value="behavioral_pattern">Behavioral Pattern</option>
                        <option value="reasoning_pattern">Reasoning Pattern</option>
                        <option value="cognitive_bias">Self-Reported Cognitive Bias</option>
                        <option value="decision_bias">Self-Reported Decision Bias</option>
                        <option value="communication_preference">Communication Preference</option>
                        <option value="learning_preference">Learning Preference</option>
                      </select>
                      <select
                        className="field-input"
                        value={newObsDomain}
                        onChange={(e) => setNewObsDomain(e.target.value)}
                      >
                        {DOMAIN_OPTIONS.map((d) => (
                          <option key={d.value} value={d.value}>
                            {d.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <input
                      type="text"
                      className="field-input"
                      placeholder="Short title (e.g. Hesitates to close losing trades)"
                      value={newObsLabel}
                      onChange={(e) => setNewObsLabel(e.target.value)}
                      required
                    />
                    <input
                      type="text"
                      className="field-input"
                      placeholder="Description / context"
                      value={newObsDesc}
                      onChange={(e) => setNewObsDesc(e.target.value)}
                      required
                    />
                    <div style={{ display: "flex", justifyContent: "flex-end" }}>
                      <button type="submit" className="btn-secondary">
                        <Plus size={14} style={{ marginRight: 5 }} />
                        Add Pattern / Bias
                      </button>
                    </div>
                  </form>

                  <div className="pci-filter-bar">
                    <div className="pci-filter-pills">
                      {[
                        { id: "active", label: "Active" },
                        { id: "biases", label: "Potential Biases" },
                        { id: "needs_review", label: "Needs Review" },
                        { id: "archived", label: "Archived" },
                        { id: "all", label: "All" },
                        { id: "rejected", label: "Rejected" },
                      ].map((f) => (
                        <button
                          key={f.id}
                          type="button"
                          className={`pci-filter-btn ${statusFilter === f.id ? "active" : ""}`}
                          onClick={() => setStatusFilter(f.id)}
                        >
                          {f.label}
                        </button>
                      ))}
                    </div>
                    <span className="pci-muted-note">
                      Single-turn signals stay Tentative until corroborated across conversations.
                    </span>
                  </div>

                  {filteredObservations.length === 0 ? (
                    <p className="pci-muted-note">No observations match this filter.</p>
                  ) : (
                    <div className="pci-obs-list">
                      {filteredObservations.map((obs) => {
                        const isExpanded = expandedEvidenceId === obs.id;
                        const isEditing = editingObsId === obs.id;
                        const isBusy = busyObsId === obs.id;

                        return (
                          <div
                            key={obs.id}
                            className={`pci-obs-card status-${obs.status} ${obs.is_bias_category ? "is-bias" : ""}`}
                          >
                            <div className="pci-obs-header">
                              <div>
                                <div className="pci-obs-badges">
                                  <span className={`pci-status-badge ${obs.status}`}>
                                    {STATUS_LABELS[obs.status] || obs.status}
                                  </span>
                                  <span className="pci-cat-badge">
                                    {CATEGORY_LABELS[obs.category] || obs.category}
                                  </span>
                                  <span className="pci-conf-badge">
                                    {Math.round(obs.confidence * 100)}% confidence
                                  </span>
                                </div>
                                {isEditing ? (
                                  <input
                                    type="text"
                                    className="field-input pci-edit-input"
                                    value={editLabel}
                                    onChange={(e) => setEditLabel(e.target.value)}
                                  />
                                ) : (
                                  <h4 className="pci-obs-title">{obs.label}</h4>
                                )}
                              </div>

                              <div className="pci-obs-actions">
                                {(obs.status === "archived" || obs.status === "needs_review") && (
                                  <button
                                    type="button"
                                    className="pci-action-btn confirm"
                                    disabled={isBusy}
                                    onClick={() => void handleRestoreObs(obs.id)}
                                    title="Restore observation"
                                  >
                                    <RefreshCw size={13} />
                                    <span>Restore</span>
                                  </button>
                                )}
                                {obs.status !== "user_confirmed" && obs.status !== "rejected" && obs.status !== "archived" && (
                                  <button
                                    type="button"
                                    className="pci-action-btn confirm"
                                    disabled={isBusy}
                                    onClick={() => void handleObsAction(obs.id, "confirm")}
                                    title="Confirm observation"
                                  >
                                    <Check size={13} />
                                    <span>Confirm</span>
                                  </button>
                                )}
                                <button
                                  type="button"
                                  className="pci-action-btn"
                                  disabled={isBusy}
                                  onClick={() =>
                                    isEditing ? setEditingObsId(null) : startEditing(obs)
                                  }
                                  title="Correct observation"
                                >
                                  <Edit3 size={13} />
                                  <span>{isEditing ? "Cancel" : "Edit"}</span>
                                </button>
                                {obs.status !== "rejected" && (
                                  <button
                                    type="button"
                                    className="pci-action-btn reject"
                                    disabled={isBusy}
                                    onClick={() => void handleObsAction(obs.id, "reject")}
                                    title="Reject observation"
                                  >
                                    <XCircle size={13} />
                                    <span>Reject</span>
                                  </button>
                                )}
                                <button
                                  type="button"
                                  className="pci-action-btn reject"
                                  disabled={isBusy}
                                  onClick={() => void handleDeleteObs(obs.id)}
                                  title="Delete observation"
                                >
                                  <Trash2 size={13} />
                                </button>
                              </div>
                            </div>

                            {isEditing ? (
                              <div className="pci-edit-box">
                                <textarea
                                  className="field-input"
                                  rows={2}
                                  value={editDescription}
                                  onChange={(e) => setEditDescription(e.target.value)}
                                />
                                <button
                                  type="button"
                                  className="btn-primary"
                                  disabled={isBusy || editLabel.trim().length < 3}
                                  onClick={() => void saveCorrection(obs.id)}
                                >
                                  Save Correction
                                </button>
                              </div>
                            ) : (
                              <>
                                <p className="pci-obs-desc">{obs.description}</p>
                                {obs.review_reason && (
                                  <p className="pci-muted-note" style={{ marginTop: 4 }}>
                                    Review note: {obs.review_reason}
                                  </p>
                                )}
                              </>
                            )}

                            <div className="pci-obs-meta">
                              <div className="pci-domain-list">
                                {obs.domains.map((d) => (
                                  <span key={d} className="pci-domain-tag">
                                    {d}
                                  </span>
                                ))}
                              </div>
                              <button
                                type="button"
                                className="pci-evidence-toggle"
                                onClick={() =>
                                  setExpandedEvidenceId(isExpanded ? null : obs.id)
                                }
                              >
                                {isExpanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                                <span>
                                  {obs.evidence_count} supporting
                                  {obs.contradiction_count > 0
                                    ? ` • ${obs.contradiction_count} contradicting`
                                    : ""}
                                </span>
                              </button>
                            </div>

                            {isExpanded && obs.evidence.length > 0 && (
                              <div className="pci-evidence-list">
                                {obs.evidence.map((ev) => (
                                  <div
                                    key={ev.id}
                                    className={`pci-evidence-item type-${ev.evidence_type}`}
                                  >
                                    <div className="pci-evidence-head">
                                      <span>{ev.evidence_type.replace("_", " ")}</span>
                                      <span>{ev.domain}</span>
                                    </div>
                                    {ev.excerpt && (
                                      <div className="pci-evidence-excerpt">"{ev.excerpt}"</div>
                                    )}
                                    <div className="pci-evidence-rationale">{ev.rationale}</div>
                                  </div>
                                ))}
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}

              {activeTab === "learning" && learningStatus && (
                <div className="pci-section-stack">
                  <div className="pci-stat-strip">
                    <div className="pci-stat-chip">
                      <span className="pci-stat-val">{learningStatus.pending_count}</span>
                      <span className="pci-stat-key">Pending</span>
                    </div>
                    <div className="pci-stat-chip">
                      <span className="pci-stat-val">{learningStatus.completed_count}</span>
                      <span className="pci-stat-key">Analyzed</span>
                    </div>
                    <div className="pci-stat-chip">
                      <span className="pci-stat-val">{learningStatus.failed_count}</span>
                      <span className="pci-stat-key">Failed</span>
                    </div>
                    <div className="pci-stat-chip">
                      <span className="pci-stat-val">
                        {learningStatus.ollama_available ? "Online" : "Offline"}
                      </span>
                      <span className="pci-stat-key">Local Qwen</span>
                    </div>
                    <div className="pci-stat-chip">
                      <span className="pci-stat-val">
                        v{learningStatus.latest_pcm_version ?? 0}
                      </span>
                      <span className="pci-stat-key">PCM Snapshot</span>
                    </div>
                    <div className="pci-stat-chip">
                      <span className="pci-stat-val">
                        {learningStatus.needs_review_count ?? 0}
                      </span>
                      <span className="pci-stat-key">Needs Review</span>
                    </div>
                  </div>

                  {learningStatus.metrics && (
                    <div className="pci-summary-card">
                      <div className="pci-summary-label">Continuous Learning Telemetry</div>
                      <p className="pci-muted-note" style={{ marginTop: 4 }}>
                        Processed: {learningStatus.metrics.messages_processed} turns • Candidates:{" "}
                        {learningStatus.metrics.candidates_extracted} extracted /{" "}
                        {learningStatus.metrics.candidates_rejected} rejected /{" "}
                        {learningStatus.metrics.duplicate_candidates} duplicates • Valid:{" "}
                        {learningStatus.metrics.valid_observations} • Provisional:{" "}
                        {learningStatus.metrics.provisional_observations} • Contradictions:{" "}
                        {learningStatus.metrics.contradictions_detected} • PCM updates:{" "}
                        {learningStatus.metrics.pcm_updates} (no-op:{" "}
                        {learningStatus.metrics.noop_consolidations})
                      </p>
                    </div>
                  )}

                  <div className="pci-learning-toolbar">
                    <span className="pci-muted-note">
                      {learningStatus.learning_paused
                        ? "Automatic learning is PAUSED. Chat & existing memories remain active."
                        : "Completed turns queue automatically by priority and survive restarts."}
                    </span>
                    <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                      <button
                        type="button"
                        className="btn-secondary"
                        onClick={() => void handleToggleLearningPause()}
                      >
                        {learningStatus.learning_paused ? "Resume Learning" : "Pause Learning"}
                      </button>
                      {learningStatus.failed_count > 0 && (
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={() => void handleRetryFailedJobs()}
                        >
                          Retry Failed ({learningStatus.failed_count})
                        </button>
                      )}
                      <button
                        type="button"
                        className="btn-secondary"
                        disabled={isRunningCycle || learningStatus.pending_count === 0}
                        onClick={() => void handleRunLearningNow()}
                      >
                        {isRunningCycle ? "Analyzing..." : "Process Queue Now"}
                      </button>
                    </div>
                  </div>

                  {ingestionStatus && (
                    <div className="pci-learning-toolbar" style={{ marginTop: 10 }}>
                      <span className="pci-muted-note">
                        Historical Intelligence: {ingestionStatus.completed_conversations}/
                        {ingestionStatus.total_conversations} chats checkpointed •{" "}
                        {ingestionStatus.total_stored_insights} extracted insights
                      </span>
                      <button
                        type="button"
                        className="btn-secondary"
                        disabled={isRunningIngestion}
                        onClick={() => void handleRunIngestionNow()}
                      >
                        {isRunningIngestion ? "Analyzing History..." : "Analyze Past Chats"}
                      </button>
                    </div>
                  )}

                  <div className="pci-jobs-list">
                    {learningStatus.recent_jobs.length === 0 ? (
                      <p className="pci-muted-note">No learning jobs queued yet.</p>
                    ) : (
                      learningStatus.recent_jobs.map((job) => (
                        <div key={job.id} className="pci-job-row">
                          <div>
                            <span className={`pci-status-badge ${job.status}`}>{job.status}</span>
                            <span className="pci-domain-tag" style={{ marginLeft: 8 }}>
                              P{job.priority ?? 2} • {job.domain}
                            </span>
                            {job.last_error && (
                              <span className="pci-job-err"> • {job.last_error}</span>
                            )}
                            {!job.last_error &&
                              job.result_summary &&
                              typeof job.result_summary.skip_reason === "string" && (
                                <span className="pci-muted-note" style={{ marginLeft: 8 }}>
                                  ({job.result_summary.skip_reason})
                                </span>
                              )}
                          </div>
                          <span className="pci-muted-note">
                            Attempts: {job.attempts}/{job.max_attempts}
                          </span>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              )}

              {activeTab === "memory" && (
                <div className="pci-section-stack">
                  <div className="pci-summary-card">
                    <div className="pci-summary-label">Historical Conversation & Memory Search</div>
                    <form onSubmit={(e) => void handleSearchMemory(e)} className="pci-inline-form">
                      <select
                        className="field-select"
                        value={memoryDomainFilter}
                        onChange={(e) => setMemoryDomainFilter(e.target.value)}
                      >
                        <option value="all">All Domains</option>
                        {DOMAIN_OPTIONS.map((d) => (
                          <option key={d.value} value={d.value}>
                            {d.label}
                          </option>
                        ))}
                      </select>
                      <input
                        type="text"
                        className="field-input"
                        value={memoryQuery}
                        onChange={(e) => setMemoryQuery(e.target.value)}
                        placeholder="Search past chats, extracted insights, facts..."
                      />
                      <button type="submit" className="btn-primary" disabled={isSearchingMemory}>
                        {isSearchingMemory ? "Searching..." : "Search"}
                      </button>
                    </form>
                    {memoryHits.length > 0 && (
                      <div className="pci-jobs-list" style={{ marginTop: 10 }}>
                        {memoryHits.map((hit, idx) => (
                          <div key={`${hit.kind}-${idx}`} className="pci-knowledge-card">
                            <div className="pci-knowledge-head">
                              <div>
                                <strong>{hit.title}</strong>
                                <span className="pci-cat-badge" style={{ marginLeft: 8 }}>{hit.kind}</span>
                                {hit.domain && (
                                  <span className="pci-domain-tag" style={{ marginLeft: 6 }}>{hit.domain}</span>
                                )}
                              </div>
                              <span className="pci-muted-note">
                                {hit.conversation_title || "Memory"} • score {hit.score.toFixed(2)}
                              </span>
                            </div>
                            <p>{hit.snippet}</p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="pci-section-block">
                    <h4>All Stored Personal Memories ({allKnowledge.length})</h4>
                    {allKnowledge.length === 0 ? (
                      <p className="pci-muted-note">No memory records stored yet.</p>
                    ) : (
                      <div className="pci-knowledge-list">
                        {allKnowledge
                          .filter((k) => memoryDomainFilter === "all" || k.domain === memoryDomainFilter)
                          .map((k) => (
                            <div key={k.id} className="pci-knowledge-card">
                              <div className="pci-knowledge-head">
                                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                                  <strong>{k.title}</strong>
                                  <span className="pci-cat-badge">{CATEGORY_LABELS[k.category] || k.category}</span>
                                  <span className="pci-domain-tag">{k.domain}</span>
                                  <span className={`pci-status-badge ${k.status}`}>{k.status}</span>
                                  <span className="pci-muted-note">{k.source_type}</span>
                                </div>
                                <div style={{ display: "flex", gap: 6 }}>
                                  {(k.status === "archived" || k.status === "needs_review") && (
                                    <button
                                      type="button"
                                      className="pci-action-btn confirm"
                                      onClick={() => void handleRestoreKnow(k.id)}
                                    >
                                      Restore
                                    </button>
                                  )}
                                  <button
                                    type="button"
                                    className="pci-action-btn reject"
                                    onClick={() => void handleDeleteKnowledge(k.id)}
                                  >
                                    <Trash2 size={12} />
                                  </button>
                                </div>
                              </div>
                              <p>{k.content}</p>
                            </div>
                          ))}
                      </div>
                    )}
                  </div>
                </div>
              )}

              {activeTab === "twin" && (
                <div className="pci-section-stack">
                  <div className="pci-summary-card">
                    <div className="pci-summary-label">Cognitive Twin Calibration Metrics</div>
                    {twinCalibration ? (
                      <div className="pci-learning-grid" style={{ marginTop: 8 }}>
                        <div className="pci-metric-card">
                          <span>Predictions</span>
                          <strong>{twinCalibration.total_predictions}</strong>
                        </div>
                        <div className="pci-metric-card">
                          <span>Compared</span>
                          <strong>{twinCalibration.compared_count}</strong>
                        </div>
                        <div className="pci-metric-card">
                          <span>Match Rate</span>
                          <strong>
                            {twinCalibration.accuracy_rate !== null
                              ? `${Math.round(twinCalibration.accuracy_rate * 100)}%`
                              : "N/A"}
                          </strong>
                        </div>
                        <div className="pci-metric-card">
                          <span>Mean Confidence</span>
                          <strong>
                            {twinCalibration.mean_confidence !== null
                              ? `${Math.round(twinCalibration.mean_confidence * 100)}%`
                              : "N/A"}
                          </strong>
                        </div>
                      </div>
                    ) : (
                      <p className="pci-muted-note">No twin calibration metrics yet.</p>
                    )}
                  </div>

                  <form onSubmit={(e) => void handleSimulateTwin(e)} className="pci-form-card">
                    <h4>Simulate Decision (&ldquo;How would I handle...?&rdquo;)</h4>
                    <div className="pci-inline-form">
                      <select
                        className="field-select"
                        value={simDomain}
                        onChange={(e) => setSimDomain(e.target.value)}
                      >
                        {DOMAIN_OPTIONS.map((d) => (
                          <option key={d.value} value={d.value}>
                            {d.label}
                          </option>
                        ))}
                      </select>
                      <input
                        type="text"
                        className="field-input"
                        value={simScenario}
                        onChange={(e) => setSimScenario(e.target.value)}
                        placeholder="Describe an unfamiliar scenario or choice..."
                      />
                      <button type="submit" className="btn-primary" disabled={isSimulatingTwin}>
                        {isSimulatingTwin ? "Simulating..." : "Simulate Twin"}
                      </button>
                    </div>
                  </form>

                  <div className="pci-section-block">
                    <h4>Predictions & Reality Comparison ({twinPredictions.length})</h4>
                    {twinPredictions.length === 0 ? (
                      <p className="pci-muted-note">Run a decision simulation above to record a prediction.</p>
                    ) : (
                      <div className="pci-knowledge-list">
                        {twinPredictions.map((pred) => (
                          <div key={pred.id} className="pci-knowledge-card">
                            <div className="pci-knowledge-head">
                              <div>
                                <strong>{pred.scenario}</strong>
                                <span className="pci-domain-tag" style={{ marginLeft: 8 }}>{pred.domain}</span>
                                <span className="pci-cat-badge" style={{ marginLeft: 6 }}>
                                  Sim ({Math.round(pred.confidence * 100)}% conf • PCM v{pred.pcm_version})
                                </span>
                                {pred.calibration_match !== null && (
                                  <span
                                    className={`pci-status-badge ${pred.calibration_match ? "confirmed" : "rejected"}`}
                                    style={{ marginLeft: 6 }}
                                  >
                                    {pred.calibration_match ? "Matched" : "Diverged"}
                                  </span>
                                )}
                              </div>
                              {!pred.actual_decision && (
                                <button
                                  type="button"
                                  className="pci-action-btn"
                                  onClick={() =>
                                    setComparePredId(comparePredId === pred.id ? null : pred.id)
                                  }
                                >
                                  Compare Actual
                                </button>
                              )}
                            </div>
                            <p><strong>Predicted Approach:</strong> {pred.predicted_approach}</p>
                            {pred.uncertainties.length > 0 && (
                              <p className="pci-muted-note">
                                Uncertainties: {pred.uncertainties.join(" • ")}
                              </p>
                            )}
                            {pred.actual_decision && (
                              <p className="pci-muted-note" style={{ marginTop: 6 }}>
                                <strong>Actual Decision:</strong> {pred.actual_decision}
                                {pred.differences_summary ? ` — ${pred.differences_summary}` : ""}
                              </p>
                            )}
                            {comparePredId === pred.id && (
                              <div className="pci-edit-box" style={{ marginTop: 8 }}>
                                <input
                                  type="text"
                                  className="field-input"
                                  value={compareActualDecision}
                                  onChange={(e) => setCompareActualDecision(e.target.value)}
                                  placeholder="What did you actually decide?"
                                />
                                <input
                                  type="text"
                                  className="field-input"
                                  value={compareActualOutcome}
                                  onChange={(e) => setCompareActualOutcome(e.target.value)}
                                  placeholder="Outcome (optional)"
                                />
                                <button
                                  type="button"
                                  className="btn-primary"
                                  onClick={() => void handleComparePred(pred.id)}
                                >
                                  Save Comparison
                                </button>
                              </div>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  <form onSubmit={(e) => void handleAddEpisode(e)} className="pci-form-card">
                    <h4>Log Real Decision Episode ({twinEpisodes.length})</h4>
                    <div className="pci-form-grid">
                      <select
                        className="field-select"
                        value={epDomain}
                        onChange={(e) => setEpDomain(e.target.value)}
                      >
                        {DOMAIN_OPTIONS.map((d) => (
                          <option key={d.value} value={d.value}>
                            {d.label}
                          </option>
                        ))}
                      </select>
                      <input
                        type="text"
                        className="field-input"
                        value={epSituation}
                        onChange={(e) => setEpSituation(e.target.value)}
                        placeholder="Situation (e.g., NIFTY broke support)"
                      />
                      <input
                        type="text"
                        className="field-input"
                        value={epDecision}
                        onChange={(e) => setEpDecision(e.target.value)}
                        placeholder="Decision taken"
                      />
                      <input
                        type="text"
                        className="field-input"
                        value={epReasons}
                        onChange={(e) => setEpReasons(e.target.value)}
                        placeholder="Stated reasons (optional)"
                      />
                      <button type="submit" className="btn-primary">
                        <Plus size={14} /> Log Episode
                      </button>
                    </div>
                  </form>
                </div>
              )}

              {activeTab === "skills" && (
                <div className="pci-section-stack">
                  <div className="pci-summary-card">
                    <div className="pci-learning-toolbar">
                      <div>
                        <div className="pci-summary-label">Windows Local Companion & Governance</div>
                        {companionStatus ? (
                          <span className="pci-muted-note">
                            {companionStatus.enabled ? "Enabled" : "Disabled"} •{" "}
                            {companionStatus.host}:{companionStatus.port} • Auth{" "}
                            {companionStatus.auth_protected ? "Token-protected" : "No Token"} •{" "}
                            Status:{" "}
                            <strong>
                              {companionStatus.emergency_stopped ? "EMERGENCY STOPPED" : "Armed"}
                            </strong>
                            {companionStatus.active_window
                              ? ` • Active Window: ${companionStatus.active_window}`
                              : ""}
                          </span>
                        ) : (
                          <span className="pci-muted-note">Companion status unavailable.</span>
                        )}
                      </div>
                      <div style={{ display: "flex", gap: 8 }}>
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={() => void handleEmergencyStopToggle(true)}
                        >
                          Emergency Stop
                        </button>
                        {companionStatus?.emergency_stopped && (
                          <button
                            type="button"
                            className="btn-primary"
                            onClick={() => void handleEmergencyStopToggle(false)}
                          >
                            Reset Stop
                          </button>
                        )}
                      </div>
                    </div>
                  </div>

                  <div className="pci-section-block">
                    <h4>Pending & Recent Skill Approvals ({skillApprovals.length})</h4>
                    {skillApprovals.length === 0 ? (
                      <p className="pci-muted-note">No risky skill approval requests recorded yet.</p>
                    ) : (
                      <div className="pci-knowledge-list">
                        {skillApprovals.map((req) => (
                          <div key={req.id} className="pci-knowledge-card">
                            <div className="pci-knowledge-head">
                              <div>
                                <strong>{req.skill_id}</strong>
                                <span className={`pci-status-badge ${req.status}`} style={{ marginLeft: 8 }}>
                                  {req.status}
                                </span>
                                <span className="pci-cat-badge" style={{ marginLeft: 6 }}>
                                  Risk: {req.risk_level}
                                </span>
                              </div>
                              {req.status === "pending" && (
                                <div style={{ display: "flex", gap: 6 }}>
                                  <button
                                    type="button"
                                    className="pci-action-btn confirm"
                                    onClick={() => void handleSkillApprovalDecision(req.id, "approved")}
                                  >
                                    Approve
                                  </button>
                                  <button
                                    type="button"
                                    className="pci-action-btn reject"
                                    onClick={() => void handleSkillApprovalDecision(req.id, "denied")}
                                  >
                                    Deny
                                  </button>
                                </div>
                              )}
                            </div>
                            <p>{req.action_summary}</p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="pci-section-block">
                    <h4>Registered Skills ({skillsCatalog.length})</h4>
                    <div className="pci-knowledge-list">
                      {skillsCatalog.map((sk) => (
                        <div key={sk.skill_id} className="pci-knowledge-card">
                          <div className="pci-knowledge-head">
                            <div>
                              <strong>{sk.name}</strong>
                              <span className="pci-cat-badge" style={{ marginLeft: 8 }}>{sk.category}</span>
                              <span className="pci-domain-tag" style={{ marginLeft: 6 }}>
                                {sk.risk_level}
                                {sk.requires_approval ? " • Approval Required" : ""}
                              </span>
                            </div>
                            <span className="pci-muted-note">{sk.timeout_seconds}s timeout</span>
                          </div>
                          <p>{sk.description}</p>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="pci-section-block">
                    <h4>Skill Execution Audit Log ({skillAuditLogs.length})</h4>
                    {skillAuditLogs.length === 0 ? (
                      <p className="pci-muted-note">No governed skill executions logged yet.</p>
                    ) : (
                      <div className="pci-jobs-list">
                        {skillAuditLogs.map((log) => (
                          <div key={log.id} className="pci-job-row">
                            <div>
                              <span className={`pci-status-badge ${log.status}`}>{log.status}</span>
                              <strong style={{ marginLeft: 8 }}>{log.skill_id}</strong>
                              <span className="pci-muted-note" style={{ marginLeft: 8 }}>
                                {log.error_message || log.result_preview || ""}
                              </span>
                            </div>
                            <span className="pci-muted-note">
                              {log.duration_ms !== null ? `${Math.round(log.duration_ms)}ms` : ""}
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              )}

              {activeTab === "history" && (
                <div className="pci-section-stack">
                  {history.length === 0 ? (
                    <p className="pci-muted-note">No profile history recorded yet.</p>
                  ) : (
                    <div className="pci-history-list">
                      {history.map((item) => (
                        <div key={item.id} className="pci-history-row">
                          <div className="pci-history-ver">v{item.version_number}</div>
                          <div className="pci-history-body">
                            <div className="pci-history-summary">{item.change_summary}</div>
                            <div className="pci-muted-note">
                              Updated by {item.changed_by} •{" "}
                              {new Date(item.created_at).toLocaleString()}
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
