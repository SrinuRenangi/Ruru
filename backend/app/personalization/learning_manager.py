"""Persistent asynchronous Learning Manager processing post-turn cognitive extraction jobs."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import re
import time
import uuid
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy import func, or_, select

from app.db.database import DatabaseManager
from app.db.models import (
    ConversationInsightORM,
    LearningMetricsORM,
    MessageORM,
    PersonalCognitiveModelVersionORM,
    PersonalKnowledgeORM,
    ProfileObservationORM,
    ProfileUpdateJobORM,
    UserProfileORM,
    utc_now,
)
from app.personalization.domain_consolidator import DomainConsolidationEngine
from app.personalization.explicit_fact_extractor import extract_explicit_personal_facts
from app.personalization.historical_ingestion import extract_deterministic_user_insights
from app.personalization.pattern_extractor import (
    PatternExtractor,
    is_pure_question_without_self_disclosure,
)
from app.personalization.profile_manager import ProfileManager, _safe_json_loads
from app.personalization.schemas import (
    LearningJobResponse,
    LearningMetricsResponse,
    LearningStatusResponse,
)
from app.services.ollama_service import (
    OllamaConnectionError,
    OllamaGenerationError,
    OllamaModelNotFoundError,
)

if TYPE_CHECKING:
    from app.personalization.historical_ingestion import HistoricalIngestionService
    from app.personalization.pcm_consolidator import PersonalCognitiveModelEngine

logger = logging.getLogger(__name__)

_HIGH_PRIORITY_CUE_RE = re.compile(
    r"\b(my name is|call me|remember (?:my|that)|i prefer|i always|i have \d+|"
    r"correction|instead of|don't call me|stop calling|i switched to|i decided to|my goal is)\b",
    re.IGNORECASE,
)
_STYLE_OR_COGNITIVE_CUE_RE = re.compile(
    r"\b(walk me through|internals first|why first|step by step|in detail|keep it brief|"
    r"concisely|deep dive|show me how|teach me)\b",
    re.IGNORECASE,
)


def classify_learning_opportunity(
    user_text: str, *, domain: str = "general"
) -> tuple[int, str, bool]:
    """Return (priority: 1=high/2=normal/3=low, job_type, should_run_llm_extraction)."""
    cleaned = (user_text or "").strip()
    if len(cleaned) < 12:
        return 3, "low_signal", False

    explicit_facts = extract_explicit_personal_facts(cleaned)
    det_insights = extract_deterministic_user_insights(cleaned, domain_hint=domain)

    if explicit_facts or _HIGH_PRIORITY_CUE_RE.search(cleaned):
        job_type = "explicit_correction" if explicit_facts else "turn_learning"
        return 1, job_type, True

    if det_insights or _STYLE_OR_COGNITIVE_CUE_RE.search(cleaned):
        return 2 if not det_insights else 1, "turn_learning", True

    if is_pure_question_without_self_disclosure(cleaned):
        return 3, "low_signal", False

    return 2, "turn_learning", True


class LearningManager:
    """Queues conversation turns in SQLite and processes them asynchronously via Ollama."""

    def __init__(
        self,
        db: DatabaseManager,
        profile_manager: ProfileManager,
        pattern_extractor: PatternExtractor | None = None,
        *,
        historical_ingestion: HistoricalIngestionService | None = None,
        pcm_engine: PersonalCognitiveModelEngine | None = None,
        poll_interval_seconds: float = 5.0,
    ) -> None:
        self.db = db
        self.profile_manager = profile_manager
        self.pattern_extractor = pattern_extractor
        self.historical_ingestion = historical_ingestion
        self.pcm_engine = pcm_engine
        self.poll_interval_seconds = poll_interval_seconds
        self._worker_task: asyncio.Task[None] | None = None
        self._wake_event: asyncio.Event | None = None
        self._worker_loop_ref: asyncio.AbstractEventLoop | None = None
        self._stop_requested = False
        self._process_lock = asyncio.Lock()

    @property
    def is_running(self) -> bool:
        return self._worker_task is not None and not self._worker_task.done()

    async def start(self) -> None:
        """Recover interrupted jobs and launch background worker loop."""
        await self.profile_manager.ensure_seeded()
        await self._recover_interrupted_jobs()
        if self.historical_ingestion is not None:
            await self.historical_ingestion.recover_interrupted_runs()
        if self.is_running:
            return
        self._stop_requested = False
        self._wake_event = asyncio.Event()
        self._worker_loop_ref = asyncio.get_running_loop()
        self._worker_task = asyncio.create_task(self._worker_loop(), name="pci-learning-worker")
        logger.info("PCI LearningManager background worker started.")

    async def stop(self) -> None:
        """Gracefully stop background worker loop without losing pending jobs."""
        self._stop_requested = True
        self._signal_wake()
        if self._worker_task is not None:
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
            self._worker_task = None
        self._wake_event = None
        self._worker_loop_ref = None
        logger.info("PCI LearningManager background worker stopped.")

    def _signal_wake(self) -> None:
        if self._wake_event is None or self._worker_loop_ref is None:
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is self._worker_loop_ref:
            self._wake_event.set()
        elif not self._worker_loop_ref.is_closed():
            self._worker_loop_ref.call_soon_threadsafe(self._wake_event.set)

    async def _recover_interrupted_jobs(self) -> int:
        """Reset any jobs stuck in 'processing' after an unexpected crash back to 'pending'."""
        async with self.db.session() as session:
            stuck = (
                await session.execute(
                    select(ProfileUpdateJobORM).where(ProfileUpdateJobORM.status == "processing")
                )
            ).scalars().all()
            for job in stuck:
                job.status = "pending"
                job.updated_at = utc_now()
            return len(stuck)

    async def is_paused(self) -> bool:
        """Return whether automatic background learning is currently paused."""
        await self.profile_manager.ensure_seeded()
        async with self.db.session() as session:
            prof = await session.get(UserProfileORM, 1)
            return bool(getattr(prof, "learning_paused", False)) if prof is not None else False

    async def pause_learning(self) -> bool:
        """Pause automatic background learning without affecting chat or stored memory."""
        return await self.profile_manager.set_learning_paused(True)

    async def resume_learning(self) -> bool:
        """Resume automatic background learning and wake the worker."""
        paused = await self.profile_manager.set_learning_paused(False)
        self._signal_wake()
        return paused

    async def retry_failed_jobs(self) -> int:
        """Reset failed learning jobs back to pending cleanly and wake worker."""
        async with self.db.session() as session:
            failed_rows = (
                await session.execute(
                    select(ProfileUpdateJobORM).where(ProfileUpdateJobORM.status == "failed")
                )
            ).scalars().all()
            now = utc_now()
            for job in failed_rows:
                job.status = "pending"
                job.attempts = 0
                job.last_error = None
                job.next_retry_at = None
                job.updated_at = now
            count = len(failed_rows)
        if count > 0:
            self._signal_wake()
        return count

    async def enqueue_turn(
        self,
        *,
        conversation_id: str,
        user_message_id: str | None,
        assistant_message_id: str,
        domain: str = "general",
        job_type: str | None = None,
        priority: int | None = None,
    ) -> str | None:
        """Persist a prioritised post-turn learning job if not already queued/completed for this turn."""
        if not conversation_id or not assistant_message_id:
            return None

        async with self.db.session() as session:
            existing = (
                await session.execute(
                    select(ProfileUpdateJobORM).where(
                        ProfileUpdateJobORM.assistant_message_id == assistant_message_id
                    )
                )
            ).scalar_one_or_none()
            if existing is not None:
                return None

            calc_priority = priority
            calc_type = job_type
            if calc_priority is None or calc_type is None:
                user_text = ""
                if user_message_id:
                    umsg = await session.get(MessageORM, user_message_id)
                    if umsg is not None and (umsg.role or "") == "user":
                        user_text = umsg.content or ""
                p_val, j_type, _ = classify_learning_opportunity(user_text, domain=domain)
                if calc_priority is None:
                    calc_priority = p_val
                if calc_type is None:
                    calc_type = j_type

            job_id = str(uuid.uuid4())
            now = utc_now()
            session.add(
                ProfileUpdateJobORM(
                    id=job_id,
                    conversation_id=conversation_id,
                    user_message_id=user_message_id,
                    assistant_message_id=assistant_message_id,
                    domain=(domain or "general")[:48],
                    priority=int(calc_priority),
                    job_type=str(calc_type)[:32],
                    status="pending",
                    attempts=0,
                    max_attempts=5,
                    result_summary_json="{}",
                    created_at=now,
                    updated_at=now,
                )
            )
            return job_id

    async def enqueue_and_trigger(
        self,
        *,
        conversation_id: str,
        user_message_id: str | None,
        assistant_message_id: str,
        domain: str = "general",
    ) -> str | None:
        """Enqueue a turn and signal the background worker immediately unless paused."""
        job_id = await self.enqueue_turn(
            conversation_id=conversation_id,
            user_message_id=user_message_id,
            assistant_message_id=assistant_message_id,
            domain=domain,
        )
        if job_id and not await self.is_paused():
            self._signal_wake()
        return job_id

    async def process_pending_jobs(self, *, limit: int = 5) -> dict[str, int]:
        """Process ready pending jobs safely by priority under concurrency lock."""
        if self.pattern_extractor is None:
            return {"processed": 0, "completed": 0, "deferred": 0, "failed": 0}

        async with self._process_lock:
            now = utc_now()
            async with self.db.session() as session:
                ready_jobs = (
                    await session.execute(
                        select(ProfileUpdateJobORM)
                        .where(ProfileUpdateJobORM.status == "pending")
                        .where(
                            or_(
                                ProfileUpdateJobORM.next_retry_at.is_(None),
                                ProfileUpdateJobORM.next_retry_at <= now,
                            )
                        )
                        .order_by(
                            ProfileUpdateJobORM.priority.asc(),
                            ProfileUpdateJobORM.created_at.asc(),
                        )
                        .limit(max(1, limit))
                    )
                ).scalars().all()
                job_ids = [job.id for job in ready_jobs]

            stats = {"processed": 0, "completed": 0, "deferred": 0, "failed": 0}
            meaningful_any = False
            for job_id in job_ids:
                outcome, meaningful = await self._process_single_job(job_id)
                stats["processed"] += 1
                if outcome in stats:
                    stats[outcome] += 1
                if meaningful:
                    meaningful_any = True
                if outcome == "deferred":
                    # Ollama appears offline/unavailable; pause draining to preserve attempts.
                    break
            if meaningful_any and self.pcm_engine is not None:
                self.pcm_engine.mark_dirty()
            return stats

    async def _record_telemetry(
        self,
        *,
        messages_processed: int = 0,
        candidates_extracted: int = 0,
        candidates_rejected: int = 0,
        duplicate_candidates: int = 0,
        valid_observations: int = 0,
        provisional_observations: int = 0,
        contradictions_detected: int = 0,
        job_failures: int = 0,
        retry_count: int = 0,
        duration_ms: int = 0,
    ) -> None:
        async with self.db.session() as session:
            now = utc_now()
            m_row = await session.get(LearningMetricsORM, 1)
            if m_row is None:
                m_row = LearningMetricsORM(id=1, updated_at=now)
                session.add(m_row)
            m_row.messages_processed = int(m_row.messages_processed or 0) + messages_processed
            m_row.candidates_extracted = int(m_row.candidates_extracted or 0) + candidates_extracted
            m_row.candidates_rejected = int(m_row.candidates_rejected or 0) + candidates_rejected
            m_row.duplicate_candidates = int(m_row.duplicate_candidates or 0) + duplicate_candidates
            m_row.valid_observations = int(m_row.valid_observations or 0) + valid_observations
            m_row.provisional_observations = (
                int(m_row.provisional_observations or 0) + provisional_observations
            )
            m_row.contradictions_detected = (
                int(m_row.contradictions_detected or 0) + contradictions_detected
            )
            m_row.job_failures = int(m_row.job_failures or 0) + job_failures
            m_row.retry_count = int(m_row.retry_count or 0) + retry_count
            m_row.total_duration_ms = int(m_row.total_duration_ms or 0) + max(0, duration_ms)
            m_row.last_run_at = now
            m_row.updated_at = now

    async def _process_single_job(self, job_id: str) -> tuple[str, bool]:
        started = time.perf_counter()
        user_text = ""
        assistant_text = ""
        domain = "general"
        conversation_id = ""
        user_msg_id: str | None = None
        assistant_msg_id = ""
        existing_slugs: list[str] = []

        async with self.db.session() as session:
            job = await session.get(ProfileUpdateJobORM, job_id)
            if job is None or job.status != "pending":
                return "failed", False

            job.status = "processing"
            job.attempts += 1
            job.updated_at = utc_now()
            conversation_id = job.conversation_id
            user_msg_id = job.user_message_id
            assistant_msg_id = job.assistant_message_id
            domain = job.domain

            assistant_msg = await session.get(MessageORM, assistant_msg_id)
            if assistant_msg is None:
                job.status = "failed"
                job.last_error = "Target assistant message no longer exists."
                job.updated_at = utc_now()
                return "failed", False
            assistant_text = assistant_msg.content or ""

            if user_msg_id:
                user_msg = await session.get(MessageORM, user_msg_id)
                if user_msg is not None and (user_msg.role or "user") == "user":
                    user_text = user_msg.content or ""
            if not user_text:
                # Fallback: locate immediately preceding user message in the conversation
                prev_user = (
                    await session.execute(
                        select(MessageORM)
                        .where(MessageORM.conversation_id == conversation_id)
                        .where(MessageORM.role == "user")
                        .where(MessageORM.sequence_number < assistant_msg.sequence_number)
                        .order_by(MessageORM.sequence_number.desc())
                        .limit(1)
                    )
                ).scalar_one_or_none()
                if prev_user is not None:
                    user_text = prev_user.content or ""
                    user_msg_id = prev_user.id

            existing_slugs = list(
                (
                    await session.execute(
                        select(ProfileObservationORM.slug).where(
                            ProfileObservationORM.status.notin_(("rejected", "archived"))
                        )
                    )
                )
                .scalars()
                .all()
            )

        summary_stats: dict[str, Any] = {
            "explicit_facts": 0,
            "candidates_extracted": 0,
            "candidates_rejected": 0,
            "duplicates_skipped": 0,
            "valid_observations": 0,
            "provisional_observations": 0,
            "contradictions_detected": 0,
            "insights_added": 0,
            "skip_reason": None,
        }
        meaningful_change = False

        # Step 1: Deterministic explicit-fact extraction runs regardless of LLM availability
        try:
            for explicit_fact in extract_explicit_personal_facts(user_text):
                fk_res = await self.profile_manager.upsert_personal_knowledge(
                    explicit_fact,
                    conversation_id=conversation_id,
                    message_id=user_msg_id or assistant_msg_id,
                    source_type="explicit_user_statement",
                    source_role="user",
                    confidence=1.0,
                    status="user_confirmed",
                )
                if fk_res.get("action") == "duplicate_skipped":
                    summary_stats["duplicates_skipped"] += 1
                elif fk_res.get("updated"):
                    summary_stats["explicit_facts"] += 1
                    meaningful_change = True
        except Exception as exc:
            logger.warning("Explicit fact step failed for job %s: %s", job_id[:8], type(exc).__name__)
            await self._defer_or_fail_job(job_id, error_text=f"ExplicitError: {type(exc).__name__}")
            return "failed", meaningful_change

        # Step 2: Pre-extraction triage skips casual chatter & pure informational questions cleanly
        _, _, should_run_llm = classify_learning_opportunity(user_text, domain=domain)
        extraction_obs: list[Any] = []
        extraction_know: list[Any] = []
        extraction_insights: list[Any] = extract_deterministic_user_insights(
            user_text, domain_hint=domain
        )

        if should_run_llm:
            assert self.pattern_extractor is not None
            try:
                extraction = await self.pattern_extractor.extract(
                    user_message=user_text,
                    assistant_message=assistant_text,
                    domain=domain,
                    existing_slugs=existing_slugs,
                    source_role="user",
                )
                extraction_obs = list(extraction.observations)
                extraction_know = list(extraction.personal_knowledge)
                extraction_insights.extend(extraction.insights)
                if not extraction.raw_valid:
                    summary_stats["candidates_rejected"] += 1
            except (OllamaConnectionError, OllamaModelNotFoundError, OllamaGenerationError) as exc:
                await self._defer_or_fail_job(job_id, error_text=type(exc).__name__)
                return "deferred", meaningful_change
            except Exception as exc:
                logger.warning("PCI job %s failed unexpectedly: %s", job_id[:8], type(exc).__name__)
                await self._defer_or_fail_job(job_id, error_text=type(exc).__name__)
                return "failed", meaningful_change
        else:
            summary_stats["skip_reason"] = "low_signal_or_informational_question"

        summary_stats["candidates_extracted"] = (
            len(extraction_obs) + len(extraction_know) + len(extraction_insights)
        )

        try:
            for cand_obs in extraction_obs:
                obs_res = await self.profile_manager.apply_validated_observation(
                    cand_obs,
                    conversation_id=conversation_id,
                    message_id=user_msg_id or assistant_msg_id,
                    domain=domain,
                    source_role="user",
                    extraction_method="pci_v1",
                )
                act = obs_res.get("action")
                if act == "duplicate_skipped":
                    summary_stats["duplicates_skipped"] += 1
                elif not obs_res.get("applied"):
                    summary_stats["candidates_rejected"] += 1
                else:
                    meaningful_change = True
                    if act == "contradicted":
                        summary_stats["contradictions_detected"] += 1
                    if obs_res.get("status") in ("repeated", "user_confirmed"):
                        summary_stats["valid_observations"] += 1
                    else:
                        summary_stats["provisional_observations"] += 1

            for cand_know in extraction_know:
                kn_res = await self.profile_manager.upsert_personal_knowledge(
                    cand_know,
                    conversation_id=conversation_id,
                    message_id=user_msg_id or assistant_msg_id,
                    source_type="inferred",
                    source_role="user",
                    confidence=0.6,
                )
                if kn_res.get("action") == "duplicate_skipped":
                    summary_stats["duplicates_skipped"] += 1
                elif kn_res.get("conflict"):
                    summary_stats["contradictions_detected"] += 1
                    meaningful_change = True
                elif kn_res.get("updated"):
                    meaningful_change = True

            if extraction_insights and user_msg_id:
                async with self.db.session() as session:
                    now_ins = utc_now()
                    for ins in extraction_insights:
                        h = hashlib.sha256(
                            f"{conversation_id}|{ins.insight_type}|{' '.join(ins.summary.lower().split())}".encode(
                                "utf-8"
                            )
                        ).hexdigest()[:40]
                        dup = (
                            await session.execute(
                                select(ConversationInsightORM.id)
                                .where(ConversationInsightORM.conversation_id == conversation_id)
                                .where(ConversationInsightORM.source_hash == h)
                                .limit(1)
                            )
                        ).scalar_one_or_none()
                        if dup is not None:
                            summary_stats["duplicates_skipped"] += 1
                            continue
                        session.add(
                            ConversationInsightORM(
                                id=str(uuid.uuid4()),
                                conversation_id=conversation_id,
                                message_id=user_msg_id,
                                source_role="user",
                                insight_type=ins.insight_type,
                                domain=ins.domain,
                                title=ins.title[:200],
                                summary=ins.summary[:1000],
                                keywords_json=json.dumps([]),
                                source_hash=h,
                                confidence=round(float(ins.confidence), 3),
                                extraction_method="pci_v1",
                                message_timestamp=now_ins,
                                created_at=now_ins,
                            )
                        )
                        summary_stats["insights_added"] += 1
                        meaningful_change = True

            if meaningful_change:
                await DomainConsolidationEngine(self.db).consolidate_all(record_version=False)
        except Exception as exc:
            logger.warning("PCI persistence failed for job %s: %s", job_id[:8], type(exc).__name__)
            await self._defer_or_fail_job(job_id, error_text=f"PersistenceError: {type(exc).__name__}")
            return "failed", meaningful_change

        duration_ms = int((time.perf_counter() - started) * 1000)
        summary_stats["duration_ms"] = duration_ms
        summary_stats["meaningful_change"] = meaningful_change

        async with self.db.session() as session:
            job = await session.get(ProfileUpdateJobORM, job_id)
            if job is not None:
                now = utc_now()
                job.status = "completed"
                job.last_error = None
                job.next_retry_at = None
                job.result_summary_json = json.dumps(summary_stats)
                job.completed_at = now
                job.updated_at = now

        await self._record_telemetry(
            messages_processed=1,
            candidates_extracted=summary_stats["candidates_extracted"],
            candidates_rejected=summary_stats["candidates_rejected"],
            duplicate_candidates=summary_stats["duplicates_skipped"],
            valid_observations=summary_stats["valid_observations"],
            provisional_observations=summary_stats["provisional_observations"],
            contradictions_detected=summary_stats["contradictions_detected"],
            duration_ms=duration_ms,
        )
        return "completed", meaningful_change

    async def _defer_or_fail_job(self, job_id: str, *, error_text: str) -> None:
        is_failed = False
        async with self.db.session() as session:
            job = await session.get(ProfileUpdateJobORM, job_id)
            if job is None:
                return
            now = utc_now()
            job.last_error = error_text[:250]
            job.updated_at = now
            if job.attempts >= job.max_attempts:
                job.status = "failed"
                is_failed = True
            else:
                backoff_secs = min(300, 10 * (2 ** max(0, job.attempts - 1)))
                job.status = "pending"
                job.next_retry_at = now + timedelta(seconds=backoff_secs)
        await self._record_telemetry(
            job_failures=1 if is_failed else 0,
            retry_count=0 if is_failed else 1,
        )

    async def get_status(self, *, ollama_available: bool | None = None) -> LearningStatusResponse:
        """Return queue counts, recent job statuses, pause state, PCM state, and cumulative telemetry."""
        async with self.db.session() as session:
            rows = (
                await session.execute(
                    select(ProfileUpdateJobORM.status, func.count(ProfileUpdateJobORM.id)).group_by(
                        ProfileUpdateJobORM.status
                    )
                )
            ).all()
            counts = {status: int(cnt) for status, cnt in rows}

            recent_rows = (
                await session.execute(
                    select(ProfileUpdateJobORM)
                    .order_by(ProfileUpdateJobORM.created_at.desc())
                    .limit(15)
                )
            ).scalars().all()

            prof = await session.get(UserProfileORM, 1)
            learning_paused = bool(getattr(prof, "learning_paused", False)) if prof else False

            latest_pcm = (
                await session.execute(
                    select(PersonalCognitiveModelVersionORM)
                    .order_by(PersonalCognitiveModelVersionORM.version_number.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()

            nr_obs = (
                await session.execute(
                    select(func.count(ProfileObservationORM.id)).where(
                        ProfileObservationORM.status == "needs_review"
                    )
                )
            ).scalar_one()
            nr_know = (
                await session.execute(
                    select(func.count(PersonalKnowledgeORM.id)).where(
                        PersonalKnowledgeORM.status == "needs_review"
                    )
                )
            ).scalar_one()

            m_row = await session.get(LearningMetricsORM, 1)

        metrics = LearningMetricsResponse(
            messages_processed=int(m_row.messages_processed) if m_row else 0,
            candidates_extracted=int(m_row.candidates_extracted) if m_row else 0,
            candidates_rejected=int(m_row.candidates_rejected) if m_row else 0,
            duplicate_candidates=int(m_row.duplicate_candidates) if m_row else 0,
            valid_observations=int(m_row.valid_observations) if m_row else 0,
            provisional_observations=int(m_row.provisional_observations) if m_row else 0,
            contradictions_detected=int(m_row.contradictions_detected) if m_row else 0,
            job_failures=int(m_row.job_failures) if m_row else 0,
            retry_count=int(m_row.retry_count) if m_row else 0,
            pcm_updates=int(m_row.pcm_updates) if m_row else 0,
            noop_consolidations=int(m_row.noop_consolidations) if m_row else 0,
            total_duration_ms=int(m_row.total_duration_ms) if m_row else 0,
            last_run_at=m_row.last_run_at.isoformat() if (m_row and m_row.last_run_at) else None,
        )

        return LearningStatusResponse(
            pending_count=counts.get("pending", 0),
            processing_count=counts.get("processing", 0),
            completed_count=counts.get("completed", 0),
            failed_count=counts.get("failed", 0),
            worker_running=self.is_running,
            learning_paused=learning_paused,
            ollama_available=ollama_available,
            latest_pcm_version=latest_pcm.version_number if latest_pcm else 0,
            last_consolidation_at=latest_pcm.created_at.isoformat() if latest_pcm else None,
            needs_review_count=int(nr_obs or 0) + int(nr_know or 0),
            metrics=metrics,
            recent_jobs=[
                LearningJobResponse(
                    id=j.id,
                    conversation_id=j.conversation_id,
                    user_message_id=j.user_message_id,
                    assistant_message_id=j.assistant_message_id,
                    domain=j.domain,
                    priority=int(getattr(j, "priority", 2) or 2),
                    job_type=getattr(j, "job_type", "turn_learning") or "turn_learning",
                    status=j.status,
                    attempts=j.attempts,
                    max_attempts=j.max_attempts,
                    last_error=j.last_error,
                    result_summary=_safe_json_loads(getattr(j, "result_summary_json", "{}"), {}),
                    created_at=j.created_at.isoformat(),
                    updated_at=j.updated_at.isoformat(),
                    completed_at=j.completed_at.isoformat() if j.completed_at else None,
                )
                for j in recent_rows
            ],
        )

    async def _worker_loop(self) -> None:
        while not self._stop_requested:
            try:
                if not await self.is_paused():
                    await self.process_pending_jobs(limit=3)
                    if self.pcm_engine is not None and self.pcm_engine.is_dirty:
                        await self.pcm_engine.consolidate(
                            force=False,
                            use_llm_summary=False,
                            triggered_by="learning_worker",
                        )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("PCI worker loop iteration error: %s", type(exc).__name__)

            try:
                if self._wake_event is None:
                    await asyncio.sleep(self.poll_interval_seconds)
                else:
                    await asyncio.wait_for(self._wake_event.wait(), timeout=self.poll_interval_seconds)
                    self._wake_event.clear()
            except asyncio.TimeoutError:
                pass
            except asyncio.CancelledError:
                raise
