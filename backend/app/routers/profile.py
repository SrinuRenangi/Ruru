"""REST endpoints for inspecting, curating, and providing feedback on Personal Cognitive Intelligence."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from app.dependencies import (
    get_cleanup_service,
    get_cognitive_twin_engine,
    get_discovery_engine,
    get_domain_consolidator,
    get_historical_ingestion_service,
    get_learning_manager,
    get_memory_manager,
    get_ollama_service,
    get_pcm_engine,
    get_profile_manager,
    get_response_personalizer,
)
from app.personalization.cleanup import NonDestructiveCleanupService
from app.personalization.cognitive_twin import CognitiveTwinEngine
from app.personalization.discovery_engine import GuidedDiscoveryEngine
from app.personalization.domain_consolidator import DomainConsolidationEngine
from app.personalization.historical_ingestion import HistoricalIngestionService
from app.personalization.learning_manager import LearningManager
from app.personalization.memory_manager import MemoryManager
from app.personalization.pcm_consolidator import PersonalCognitiveModelEngine
from app.personalization.personalizer import ResponsePersonalizer
from app.personalization.profile_manager import ProfileManager
from app.personalization.schemas import (
    CleanupReportResponse,
    DecisionEpisodeCreateRequest,
    DecisionEpisodeResponse,
    DecisionPredictionResponse,
    DiscoveryAnswerRequest,
    DiscoveryControlRequest,
    DiscoverySessionResponse,
    DiscoveryStartRequest,
    DiscoveryValidateRequest,
    DomainConsolidationReportResponse,
    DomainProfileSummaryResponse,
    HistoricalIngestionStatusResponse,
    HistoricalSearchResponse,
    LearningStatusResponse,
    ManualKnowledgeCreateRequest,
    ManualKnowledgePatchRequest,
    ManualObservationCreateRequest,
    ObservationPatchRequest,
    ObservationResponse,
    PCMConsolidationStatusResponse,
    PCMDomainCognitiveProfile,
    PCMGeneralProfile,
    PCMVersionDiffResponse,
    PCMVersionSummary,
    PersonalCognitiveModelResponse,
    PersonalKnowledgeResponse,
    ProfileFeedbackRequest,
    ProfileVersionResponse,
    ReasoningPreviewResponse,
    RestoreRecordResponse,
    TwinCalibrationResponse,
    TwinCompareActualRequest,
    TwinSimulateRequest,
    UserProfileResponse,
)
from app.services.ollama_service import OllamaService

router = APIRouter(prefix="/api/profile", tags=["profile"])


@router.get("", response_model=UserProfileResponse)
async def get_cognitive_profile(
    profile_manager: ProfileManager = Depends(get_profile_manager),
) -> UserProfileResponse:
    """Return the user's current cognitive profile summary, preferences, and observation counts."""
    return await profile_manager.get_profile()


@router.get("/domains", response_model=list[DomainProfileSummaryResponse])
async def list_domain_profiles(
    memory_manager: MemoryManager = Depends(get_memory_manager),
    profile_manager: ProfileManager = Depends(get_profile_manager),
) -> list[DomainProfileSummaryResponse]:
    """Return isolated domain profiles separating Experience, Expertise, Preferences, Patterns, and Biases."""
    await profile_manager.ensure_seeded()
    return await memory_manager.get_domain_profiles()


@router.get("/domains/{domain_id}", response_model=DomainProfileSummaryResponse)
async def get_single_domain_profile(
    domain_id: str,
    memory_manager: MemoryManager = Depends(get_memory_manager),
    profile_manager: ProfileManager = Depends(get_profile_manager),
) -> DomainProfileSummaryResponse:
    """Inspect a single consolidated domain profile including hierarchy, projects, and tiers."""
    await profile_manager.ensure_seeded()
    prof = await memory_manager.get_domain_profile(domain_id)
    if prof is None:
        raise HTTPException(status_code=404, detail=f"Domain profile '{domain_id}' not found or empty.")
    return prof


@router.post("/domains/consolidate", response_model=DomainConsolidationReportResponse)
async def run_domain_consolidation(
    consolidator: DomainConsolidationEngine = Depends(get_domain_consolidator),
    profile_manager: ProfileManager = Depends(get_profile_manager),
    pcm_engine: PersonalCognitiveModelEngine = Depends(get_pcm_engine),
) -> DomainConsolidationReportResponse:
    """Consolidate knowledge, insights, and observations into hierarchy-aware domain profiles."""
    await profile_manager.ensure_seeded()
    rep = await consolidator.consolidate_all(record_version=True)
    pcm_engine.mark_dirty()
    return rep


@router.get("/knowledge", response_model=list[PersonalKnowledgeResponse])
async def list_personal_knowledge(
    status: str | None = Query(default=None),
    include_archived: bool = Query(default=False),
    profile_manager: ProfileManager = Depends(get_profile_manager),
) -> list[PersonalKnowledgeResponse]:
    """List personal knowledge records, optionally including needs_review or archived entries."""
    return await profile_manager.list_personal_knowledge(
        status=status,
        include_archived=include_archived,
    )


@router.post("/knowledge", response_model=PersonalKnowledgeResponse, status_code=201)
async def create_manual_knowledge(
    payload: ManualKnowledgeCreateRequest,
    profile_manager: ProfileManager = Depends(get_profile_manager),
    pcm_engine: PersonalCognitiveModelEngine = Depends(get_pcm_engine),
) -> PersonalKnowledgeResponse:
    """Manually add a user-reported identity fact, domain experience, expertise, or preference."""
    created = await profile_manager.create_manual_knowledge(payload)
    pcm_engine.mark_dirty()
    return created


@router.patch("/knowledge/{knowledge_id}", response_model=PersonalKnowledgeResponse)
async def update_manual_knowledge(
    knowledge_id: str,
    payload: ManualKnowledgePatchRequest,
    profile_manager: ProfileManager = Depends(get_profile_manager),
    pcm_engine: PersonalCognitiveModelEngine = Depends(get_pcm_engine),
) -> PersonalKnowledgeResponse:
    """Edit an existing personal fact, experience, expertise, or preference entry."""
    updated = await profile_manager.update_manual_knowledge(knowledge_id, payload)
    if updated is None:
        raise HTTPException(status_code=404, detail="Personal knowledge item not found.")
    pcm_engine.mark_dirty()
    return updated


@router.delete("/knowledge/{knowledge_id}")
async def delete_personal_knowledge(
    knowledge_id: str,
    profile_manager: ProfileManager = Depends(get_profile_manager),
    pcm_engine: PersonalCognitiveModelEngine = Depends(get_pcm_engine),
) -> dict[str, object]:
    """Delete a personal knowledge record."""
    deleted = await profile_manager.delete_knowledge(knowledge_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Personal knowledge item not found.")
    pcm_engine.mark_dirty()
    return {"deleted": True, "id": knowledge_id}


@router.get("/observations", response_model=list[ObservationResponse])
async def list_cognitive_observations(
    category: str | None = Query(default=None),
    status: str | None = Query(default=None),
    domain: str | None = Query(default=None),
    include_rejected: bool = Query(default=True),
    include_archived: bool = Query(default=False),
    profile_manager: ProfileManager = Depends(get_profile_manager),
) -> list[ObservationResponse]:
    """List cognitive, learning, communication, and bias observations with supporting evidence."""
    return await profile_manager.list_observations(
        category=category,
        status=status,
        domain=domain,
        include_rejected=include_rejected,
        include_archived=include_archived,
    )


@router.post("/observations", response_model=ObservationResponse, status_code=201)
async def create_manual_observation(
    payload: ManualObservationCreateRequest,
    profile_manager: ProfileManager = Depends(get_profile_manager),
) -> ObservationResponse:
    """Manually add a self-reported behavioral pattern, reasoning pattern, or possible bias."""
    return await profile_manager.create_manual_observation(payload)


@router.delete("/observations/{observation_id}")
async def delete_cognitive_observation(
    observation_id: str,
    profile_manager: ProfileManager = Depends(get_profile_manager),
) -> dict[str, object]:
    """Delete an observation cleanly."""
    deleted = await profile_manager.delete_observation(observation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Observation not found.")
    return {"deleted": True, "id": observation_id}


@router.get("/history", response_model=list[ProfileVersionResponse])
async def get_profile_history(
    limit: int = Query(default=30, ge=1, le=100),
    profile_manager: ProfileManager = Depends(get_profile_manager),
) -> list[ProfileVersionResponse]:
    """Return versioned snapshots showing how the cognitive profile evolved over time."""
    return await profile_manager.get_history(limit=limit)


@router.patch("/observations/{observation_id}", response_model=ObservationResponse)
async def patch_cognitive_observation(
    observation_id: str,
    payload: ObservationPatchRequest,
    profile_manager: ProfileManager = Depends(get_profile_manager),
    pcm_engine: PersonalCognitiveModelEngine = Depends(get_pcm_engine),
) -> ObservationResponse:
    """Confirm, reject, or correct an observation in the cognitive profile."""
    updated = await profile_manager.patch_observation(observation_id, payload)
    if updated is None:
        raise HTTPException(status_code=404, detail="Observation not found.")
    pcm_engine.mark_dirty()
    return updated


@router.post("/feedback")
async def submit_profile_feedback(
    payload: ProfileFeedbackRequest,
    profile_manager: ProfileManager = Depends(get_profile_manager),
    pcm_engine: PersonalCognitiveModelEngine = Depends(get_pcm_engine),
) -> dict[str, object]:
    """Submit user answer rating, response-length feedback, or preference updates."""
    res = await profile_manager.record_feedback(payload)
    pcm_engine.mark_dirty()
    return res


@router.get("/learning/status", response_model=LearningStatusResponse)
async def get_learning_status(
    learning_manager: LearningManager = Depends(get_learning_manager),
    ollama_service: OllamaService = Depends(get_ollama_service),
) -> LearningStatusResponse:
    """Inspect persistent background cognitive learning queue and recent jobs."""
    ollama_ok: bool | None = None
    try:
        ollama_ok = await ollama_service.ping()
    except Exception:
        ollama_ok = False
    return await learning_manager.get_status(ollama_available=ollama_ok)


@router.post("/learning/process")
async def trigger_learning_cycle(
    limit: int = Query(default=5, ge=1, le=20),
    learning_manager: LearningManager = Depends(get_learning_manager),
    pcm_engine: PersonalCognitiveModelEngine = Depends(get_pcm_engine),
) -> dict[str, int]:
    """Manually process ready pending learning jobs immediately and update PCM if changed."""
    res = await learning_manager.process_pending_jobs(limit=limit)
    if pcm_engine.is_dirty:
        await pcm_engine.consolidate(
            force=False, use_llm_summary=False, triggered_by="manual_learning"
        )
    return res


@router.post("/learning/pause")
async def pause_automatic_learning(
    learning_manager: LearningManager = Depends(get_learning_manager),
) -> dict[str, bool]:
    """Pause automatic background learning without disrupting chat or existing memories."""
    paused = await learning_manager.pause_learning()
    return {"learning_paused": paused}


@router.post("/learning/resume")
async def resume_automatic_learning(
    learning_manager: LearningManager = Depends(get_learning_manager),
) -> dict[str, bool]:
    """Resume automatic background learning and wake the worker."""
    paused = await learning_manager.resume_learning()
    return {"learning_paused": paused}


@router.post("/learning/retry-failed")
async def retry_failed_learning_jobs(
    learning_manager: LearningManager = Depends(get_learning_manager),
) -> dict[str, int]:
    """Reset failed learning jobs to pending so they can retry cleanly."""
    retried = await learning_manager.retry_failed_jobs()
    return {"retried": retried}


@router.get("/history/search", response_model=HistoricalSearchResponse)
async def search_historical_memory(
    q: str = Query(..., min_length=1, max_length=300),
    domain: str | None = Query(default=None),
    limit: int = Query(default=8, ge=1, le=30),
    memory_manager: MemoryManager = Depends(get_memory_manager),
) -> HistoricalSearchResponse:
    """Search historical insights, FTS5 messages, and evidence preserving provenance."""
    return await memory_manager.search_historical_memories(
        q,
        domain=domain,
        limit=limit,
    )


@router.get("/ingestion/status", response_model=HistoricalIngestionStatusResponse)
async def get_historical_ingestion_status(
    ingestion_service: HistoricalIngestionService = Depends(
        get_historical_ingestion_service
    ),
) -> HistoricalIngestionStatusResponse:
    """Inspect historical conversation ingestion progress and checkpoint counts."""
    return await ingestion_service.get_status()


@router.post("/ingestion/run", response_model=HistoricalIngestionStatusResponse)
async def run_historical_ingestion(
    batch_size: int = Query(default=8, ge=1, le=50),
    use_llm: bool = Query(default=False),
    force_reanalyze: bool = Query(default=False),
    conversation_id: str | None = Query(default=None),
    ingestion_service: HistoricalIngestionService = Depends(
        get_historical_ingestion_service
    ),
) -> HistoricalIngestionStatusResponse:
    """Run resumable batch analysis over persisted conversations without modifying raw messages."""
    return await ingestion_service.run_ingestion(
        batch_size=batch_size,
        use_llm=use_llm,
        force_reanalyze=force_reanalyze,
        conversation_id=conversation_id,
    )


@router.post("/cleanup/run", response_model=CleanupReportResponse)
async def run_non_destructive_cleanup(
    create_backup: bool = Query(default=True),
    cleanup_service: NonDestructiveCleanupService = Depends(get_cleanup_service),
) -> CleanupReportResponse:
    """Archive contaminated memories and flag uncertain entries reversibly (zero deletions)."""
    return await cleanup_service.run_cleanup(create_backup=create_backup)


@router.post(
    "/records/{record_type}/{record_id}/restore",
    response_model=RestoreRecordResponse,
)
async def restore_archived_record(
    record_type: Literal["observation", "personal_knowledge"],
    record_id: str,
    profile_manager: ProfileManager = Depends(get_profile_manager),
) -> RestoreRecordResponse:
    """Reversibly restore an archived or needs_review observation or personal knowledge item."""
    restored = await profile_manager.restore_record(record_type, record_id)
    if restored is None:
        raise HTTPException(status_code=404, detail="Record not found.")
    return restored


@router.get("/discovery/sessions", response_model=list[DiscoverySessionResponse])
async def list_discovery_sessions(
    conversation_id: str | None = Query(default=None),
    status: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=50),
    engine: GuidedDiscoveryEngine = Depends(get_discovery_engine),
) -> list[DiscoverySessionResponse]:
    """List Guided Cognitive Discovery sessions and their states."""
    return await engine.list_sessions(
        conversation_id=conversation_id,
        status=status,
        limit=limit,
    )


@router.post("/discovery/sessions", response_model=DiscoverySessionResponse, status_code=201)
async def start_discovery_session(
    payload: DiscoveryStartRequest,
    engine: GuidedDiscoveryEngine = Depends(get_discovery_engine),
) -> DiscoverySessionResponse:
    """Start a persistent Guided Cognitive Discovery session and receive Scenario 1."""
    return await engine.start_session(payload, started_by="ui")


@router.get("/discovery/sessions/{session_id}", response_model=DiscoverySessionResponse)
async def get_discovery_session(
    session_id: str,
    engine: GuidedDiscoveryEngine = Depends(get_discovery_engine),
) -> DiscoverySessionResponse:
    """Retrieve a Guided Cognitive Discovery session with turns, counterexamples, and summary."""
    sess = await engine.get_session(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Discovery session not found.")
    return sess


@router.post("/discovery/sessions/{session_id}/answer", response_model=DiscoverySessionResponse)
async def submit_discovery_answer(
    session_id: str,
    payload: DiscoveryAnswerRequest,
    engine: GuidedDiscoveryEngine = Depends(get_discovery_engine),
) -> DiscoverySessionResponse:
    """Submit a natural-language reasoning response for the current discovery turn."""
    sess = await engine.submit_answer(session_id, payload)
    if sess is None:
        raise HTTPException(status_code=404, detail="Discovery session not found.")
    return sess


@router.post("/discovery/sessions/{session_id}/control", response_model=DiscoverySessionResponse)
async def control_discovery_session(
    session_id: str,
    payload: DiscoveryControlRequest,
    engine: GuidedDiscoveryEngine = Depends(get_discovery_engine),
) -> DiscoverySessionResponse:
    """Pause, resume, complete, or cancel a Guided Cognitive Discovery session."""
    sess = await engine.control_session(session_id, payload.action)
    if sess is None:
        raise HTTPException(status_code=404, detail="Discovery session not found.")
    return sess


@router.post("/discovery/sessions/{session_id}/validate", response_model=ObservationResponse)
async def validate_discovery_observation(
    session_id: str,
    payload: DiscoveryValidateRequest,
    engine: GuidedDiscoveryEngine = Depends(get_discovery_engine),
) -> ObservationResponse:
    """Confirm, reject, correct, scope, or request deeper investigation on a discovery candidate."""
    obs = await engine.validate_observation(session_id, payload)
    if obs is None:
        raise HTTPException(status_code=404, detail="Observation not found.")
    return obs


@router.get("/pcm", response_model=PersonalCognitiveModelResponse)
async def get_personal_cognitive_model(
    pcm_engine: PersonalCognitiveModelEngine = Depends(get_pcm_engine),
) -> PersonalCognitiveModelResponse:
    """Return the latest consolidated version of Ruru's Personal Cognitive Model (PCM)."""
    model = await pcm_engine.get_current_model(auto_initialize=True)
    assert model is not None
    return model


@router.get("/pcm/general", response_model=PCMGeneralProfile)
async def get_pcm_general_profile(
    pcm_engine: PersonalCognitiveModelEngine = Depends(get_pcm_engine),
) -> PCMGeneralProfile:
    """Return Level 1 general cognitive profile across the six dimensions."""
    model = await pcm_engine.get_current_model(auto_initialize=True)
    assert model is not None
    return model.general_profile


@router.get("/pcm/domains/{domain_id}", response_model=PCMDomainCognitiveProfile)
async def get_pcm_domain_profile(
    domain_id: str,
    pcm_engine: PersonalCognitiveModelEngine = Depends(get_pcm_engine),
) -> PCMDomainCognitiveProfile:
    """Return Level 2 strictly isolated domain cognitive profile from the current PCM."""
    model = await pcm_engine.get_current_model(auto_initialize=True)
    assert model is not None
    norm = pcm_engine._slugify(domain_id)
    prof = model.domain_profiles.get(norm)
    if prof is None:
        raise HTTPException(status_code=404, detail=f"No PCM profile recorded yet for '{domain_id}'.")
    return prof


@router.get("/pcm/versions", response_model=list[PCMVersionSummary])
async def list_pcm_versions(
    limit: int = Query(default=25, ge=1, le=100),
    pcm_engine: PersonalCognitiveModelEngine = Depends(get_pcm_engine),
) -> list[PCMVersionSummary]:
    """List versioned snapshots of the Personal Cognitive Model."""
    return await pcm_engine.list_versions(limit=limit)


@router.get("/pcm/versions/compare", response_model=PCMVersionDiffResponse)
async def compare_pcm_versions(
    from_version: int | None = Query(default=None, ge=1),
    to_version: int | None = Query(default=None, ge=1),
    pcm_engine: PersonalCognitiveModelEngine = Depends(get_pcm_engine),
) -> PCMVersionDiffResponse:
    """Compare two PCM versions and show added, removed, promoted, and status/confidence changes."""
    diff = await pcm_engine.compare_versions(from_version=from_version, to_version=to_version)
    if diff is None:
        raise HTTPException(status_code=404, detail="Requested PCM versions not found.")
    return diff


@router.post("/pcm/consolidate", response_model=PersonalCognitiveModelResponse)
async def trigger_pcm_consolidation(
    force: bool = Query(default=False),
    use_llm_summary: bool = Query(default=False),
    pcm_engine: PersonalCognitiveModelEngine = Depends(get_pcm_engine),
) -> PersonalCognitiveModelResponse:
    """Explicitly consolidate eligible evidence into a new PCM version if changes exist."""
    return await pcm_engine.consolidate(
        force=force,
        use_llm_summary=use_llm_summary,
        triggered_by="user_refresh",
    )


@router.get("/pcm/status", response_model=PCMConsolidationStatusResponse)
async def get_pcm_status(
    pcm_engine: PersonalCognitiveModelEngine = Depends(get_pcm_engine),
    learning_manager: LearningManager = Depends(get_learning_manager),
) -> PCMConsolidationStatusResponse:
    """Check PCM version count, last consolidation timestamp, and pending dirty state."""
    return await pcm_engine.get_status(worker_running=learning_manager.is_running)


@router.get("/reasoning/preview", response_model=ReasoningPreviewResponse)
async def preview_reasoning_context(
    q: str = Query(..., min_length=1, max_length=1000),
    conversation_id: str | None = Query(default=None),
    personalizer: ResponsePersonalizer = Depends(get_response_personalizer),
) -> ReasoningPreviewResponse:
    """Inspect focused, task-adaptive reasoning context and epistemic boundaries for a query."""
    g = await personalizer.build_guidance(q, conversation_id=conversation_id)
    return ReasoningPreviewResponse(
        query=q,
        domain=g.domain,
        task_intent=g.task_intent,
        pcm_version=g.pcm_version,
        preferred_depth=g.preferred_depth,
        challenge_openness=g.challenge_openness,
        constructive_challenge_active=g.constructive_challenge_active,
        suppressed_irrelevant_count=g.suppressed_irrelevant_count,
        applied_observation_slugs=g.applied_observation_slugs,
        used_knowledge_keys=g.used_knowledge_keys,
        global_identity_keys=g.global_identity_keys,
        epistemic_boundaries=g.epistemic_boundaries,
        prompt_addendum=g.prompt_addendum,
    )


@router.get("/twin/episodes", response_model=list[DecisionEpisodeResponse])
async def list_twin_episodes(
    domain: str | None = Query(default=None),
    limit: int = Query(default=30, ge=1, le=100),
    twin: CognitiveTwinEngine = Depends(get_cognitive_twin_engine),
) -> list[DecisionEpisodeResponse]:
    """List structured decision episodes stored for Cognitive Twin learning."""
    return await twin.list_episodes(domain=domain, limit=limit)


@router.post("/twin/episodes", response_model=DecisionEpisodeResponse, status_code=201)
async def create_twin_episode(
    payload: DecisionEpisodeCreateRequest,
    twin: CognitiveTwinEngine = Depends(get_cognitive_twin_engine),
) -> DecisionEpisodeResponse:
    """Record a structured real-world decision episode with reasons, risks, and outcomes."""
    return await twin.create_episode(payload)


@router.get("/twin/predictions", response_model=list[DecisionPredictionResponse])
async def list_twin_predictions(
    domain: str | None = Query(default=None),
    limit: int = Query(default=30, ge=1, le=100),
    twin: CognitiveTwinEngine = Depends(get_cognitive_twin_engine),
) -> list[DecisionPredictionResponse]:
    """List Cognitive Twin simulation predictions and comparison history."""
    return await twin.list_predictions(domain=domain, limit=limit)


@router.post("/twin/simulate", response_model=DecisionPredictionResponse, status_code=201)
async def simulate_twin_decision(
    payload: TwinSimulateRequest,
    twin: CognitiveTwinEngine = Depends(get_cognitive_twin_engine),
) -> DecisionPredictionResponse:
    """Simulate how Srivan might approach a decision using PCM + real decision history."""
    return await twin.simulate_decision(payload)


@router.post("/twin/predictions/{prediction_id}/compare", response_model=DecisionPredictionResponse)
async def compare_twin_prediction_actual(
    prediction_id: str,
    payload: TwinCompareActualRequest,
    twin: CognitiveTwinEngine = Depends(get_cognitive_twin_engine),
) -> DecisionPredictionResponse:
    """Compare a Cognitive Twin prediction against Srivan's actual decision for calibration."""
    updated = await twin.compare_prediction_to_actual(prediction_id, payload)
    if updated is None:
        raise HTTPException(status_code=404, detail="Decision prediction not found.")
    return updated


@router.get("/twin/calibration", response_model=TwinCalibrationResponse)
async def get_twin_calibration(
    twin: CognitiveTwinEngine = Depends(get_cognitive_twin_engine),
) -> TwinCalibrationResponse:
    """Return Cognitive Twin calibration metrics across domains."""
    return await twin.get_calibration_metrics()
