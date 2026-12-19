"""Resumable, idempotent batch ingestion engine for historical conversation intelligence."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from typing import Any

from sqlalchemy import func, select

from app.db.database import DatabaseManager
from app.db.models import (
    ConversationIngestionCheckpointORM,
    ConversationInsightORM,
    ConversationORM,
    HistoricalIngestionRunORM,
    MessageORM,
    ProfileObservationORM,
    utc_now,
)
from app.personalization.domain_consolidator import DomainConsolidationEngine
from app.personalization.explicit_fact_extractor import (
    extract_explicit_personal_facts,
    infer_fact_domain,
)
from app.personalization.pattern_extractor import (
    PatternExtractor,
    is_pure_question_without_self_disclosure,
)
from app.personalization.profile_manager import ProfileManager
from app.personalization.schemas import (
    CandidateInsight,
    HistoricalIngestionStatusResponse,
    InsightType,
)

logger = logging.getLogger(__name__)

_INSIGHT_PATTERNS: list[tuple[InsightType, re.Pattern[str], str]] = [
    (
        "project",
        re.compile(
            r"\b(?:i am |i'm |we are |we're )?(?:building|developing|working on|creating|evolving)\s+"
            r"([^.!?\n]{4,140})",
            re.IGNORECASE,
        ),
        "Project",
    ),
    (
        "decision",
        re.compile(
            r"\b(?:i |we )?(?:decided to|chose to|opted for|going with|prefer to use)\s+"
            r"([^.!?\n]{4,140})",
            re.IGNORECASE,
        ),
        "Decision",
    ),
    (
        "problem",
        re.compile(
            r"\b(?:issue|problem|bug|error|failing|not working|too slow|broken)\b[^.!?\n]{0,140}",
            re.IGNORECASE,
        ),
        "Problem",
    ),
    (
        "solution",
        re.compile(
            r"\b(?:fixed|resolved|solved|workaround|switched to|migrated to)\s+([^.!?\n]{4,140})",
            re.IGNORECASE,
        ),
        "Solution",
    ),
    (
        "goal",
        re.compile(
            r"\b(?:my goal is|i want to|i need to|planning to|aiming to|objective is)\s+"
            r"([^.!?\n]{4,140})",
            re.IGNORECASE,
        ),
        "Goal",
    ),
]

_KEYWORD_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "after",
        "also",
        "because",
        "could",
        "every",
        "from",
        "have",
        "into",
        "just",
        "like",
        "more",
        "need",
        "should",
        "some",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "using",
        "very",
        "want",
        "what",
        "when",
        "where",
        "which",
        "while",
        "with",
        "would",
        "your",
    }
)


def _extract_keywords(text: str, *, limit: int = 8) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9_.-]{4,}", text.lower())
    out: list[str] = []
    for w in words:
        clean = w.strip(".,_-")
        if len(clean) < 4 or clean in _KEYWORD_STOPWORDS:
            continue
        if clean not in out:
            out.append(clean)
        if len(out) >= limit:
            break
    return out


def extract_deterministic_user_insights(
    user_text: str, *, domain_hint: str | None = None
) -> list[CandidateInsight]:
    """Deterministically extract user-origin project/decision/problem/solution/goal insights."""
    cleaned = (user_text or "").strip()
    if len(cleaned) < 12:
        return []
    pure_question = is_pure_question_without_self_disclosure(cleaned)
    dom = domain_hint or infer_fact_domain(cleaned)
    insights: list[CandidateInsight] = []
    seen_hashes: set[str] = set()

    for sentence in re.split(r"(?<=[.!?\n])\s+|\n+", cleaned):
        s = sentence.strip()
        if len(s) < 12:
            continue
        # Ignore isolated questions unless they contain explicit first-person context
        if s.endswith("?") and pure_question:
            continue
        for insight_type, pat, label_prefix in _INSIGHT_PATTERNS:
            m = pat.search(s)
            if not m:
                continue
            phrase = (m.group(1) if m.lastindex else m.group(0)).strip(" .,:;-")
            if len(phrase) < 4:
                continue
            norm_key = f"{insight_type}|{' '.join(phrase.lower().split())}"
            if norm_key in seen_hashes:
                continue
            seen_hashes.add(norm_key)
            phrase_dom = infer_fact_domain(s)
            final_dom = phrase_dom if phrase_dom != "general" else dom
            insights.append(
                CandidateInsight(
                    insight_type=insight_type,
                    domain=final_dom,
                    title=f"{label_prefix}: {phrase[:120]}",
                    summary=s[:500],
                    source_excerpt=s[:300],
                    source_role="user",
                    confidence=0.76,
                )
            )
            if len(insights) >= 3:
                return insights
    return insights


def _compute_insight_hash(
    conversation_id: str, insight_type: str, summary: str
) -> str:
    norm = f"{conversation_id}|{insight_type}|{' '.join(summary.lower().split())}"
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:40]


class HistoricalIngestionService:
    """Safely processes historical persisted conversations in resumable, idempotent batches."""

    def __init__(
        self,
        db: DatabaseManager,
        profile_manager: ProfileManager,
        pattern_extractor: PatternExtractor | None = None,
    ) -> None:
        self.db = db
        self.profile_manager = profile_manager
        self.pattern_extractor = pattern_extractor

    async def recover_interrupted_runs(self) -> int:
        """Reset interrupted 'running'/'processing' checkpoints cleanly so startup resumes safely."""
        async with self.db.session() as session:
            now = utc_now()
            recovered = 0
            runs = (
                await session.execute(
                    select(HistoricalIngestionRunORM).where(
                        HistoricalIngestionRunORM.status == "running"
                    )
                )
            ).scalars().all()
            for r in runs:
                r.status = "interrupted"
                r.last_error = "Previous ingestion run was interrupted; ready to resume from checkpoint."
                r.updated_at = now
                recovered += 1

            stuck_cps = (
                await session.execute(
                    select(ConversationIngestionCheckpointORM).where(
                        ConversationIngestionCheckpointORM.status == "processing"
                    )
                )
            ).scalars().all()
            for cp in stuck_cps:
                cp.status = "pending"
                cp.updated_at = now
                recovered += 1
            return recovered

    async def get_status(self) -> HistoricalIngestionStatusResponse:
        """Return latest historical ingestion run metrics and per-conversation checkpoint summary."""
        async with self.db.session() as session:
            latest_run = (
                await session.execute(
                    select(HistoricalIngestionRunORM)
                    .order_by(HistoricalIngestionRunORM.created_at.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()

            cp_rows = (
                await session.execute(select(ConversationIngestionCheckpointORM))
            ).scalars().all()
            pending_c = sum(1 for c in cp_rows if c.status in ("pending", "processing"))
            completed_c = sum(1 for c in cp_rows if c.status == "completed")
            failed_c = sum(1 for c in cp_rows if c.status == "failed")

            total_convs = (
                await session.execute(
                    select(func.count(ConversationORM.id)).where(
                        ConversationORM.is_archived.is_(False)
                    )
                )
            ).scalar_one()
            total_msgs = (
                await session.execute(select(func.count(MessageORM.id)))
            ).scalar_one()
            total_insights = (
                await session.execute(select(func.count(ConversationInsightORM.id)))
            ).scalar_one()

            if latest_run is None:
                return HistoricalIngestionStatusResponse(
                    run_id=None,
                    status="idle",
                    total_conversations=int(total_convs or 0),
                    processed_conversations=completed_c,
                    total_messages=int(total_msgs or 0),
                    processed_messages=0,
                    insights_extracted=0,
                    facts_extracted=0,
                    observations_updated=0,
                    error_count=failed_c,
                    last_error=None,
                    started_at=None,
                    completed_at=None,
                    pending_conversations=max(0, int(total_convs or 0) - completed_c),
                    completed_conversations=completed_c,
                    failed_conversations=failed_c,
                    total_stored_insights=int(total_insights or 0),
                )

            return HistoricalIngestionStatusResponse(
                run_id=latest_run.id,
                status=latest_run.status,
                total_conversations=latest_run.total_conversations or int(total_convs or 0),
                processed_conversations=latest_run.processed_conversations,
                total_messages=int(total_msgs or 0),
                processed_messages=latest_run.last_message_seq,
                insights_extracted=latest_run.extracted_insights_count,
                facts_extracted=0,
                observations_updated=0,
                error_count=failed_c,
                last_error=latest_run.last_error,
                started_at=latest_run.created_at.isoformat(),
                completed_at=latest_run.completed_at.isoformat() if latest_run.completed_at else None,
                pending_conversations=max(pending_c, max(0, int(total_convs or 0) - completed_c)),
                completed_conversations=completed_c,
                failed_conversations=failed_c,
                total_stored_insights=int(total_insights or 0),
            )

    async def run_ingestion(
        self,
        *,
        batch_size: int = 8,
        use_llm: bool = False,
        force_reanalyze: bool = False,
        conversation_id: str | None = None,
        max_batches: int | None = None,
    ) -> HistoricalIngestionStatusResponse:
        """Analyze persisted conversations from durable checkpoints in resumable batches."""
        await self.profile_manager.ensure_seeded()
        safe_batch = max(1, min(batch_size, 50))
        run_id = str(uuid.uuid4())
        facts_extracted = 0
        observations_updated = 0

        async with self.db.session() as session:
            conv_stmt = (
                select(ConversationORM)
                .where(ConversationORM.is_archived.is_(False))
                .order_by(ConversationORM.created_at.asc())
            )
            if conversation_id:
                conv_stmt = conv_stmt.where(ConversationORM.id == conversation_id)
            conversations = (await session.execute(conv_stmt)).scalars().all()

            now = utc_now()
            run = HistoricalIngestionRunORM(
                id=run_id,
                status="running",
                total_conversations=len(conversations),
                processed_conversations=0,
                total_batches=0,
                completed_batches=0,
                extracted_insights_count=0,
                skipped_duplicates_count=0,
                created_at=now,
                updated_at=now,
            )
            session.add(run)

        batches_executed = 0
        stopped_early = False

        for conv in conversations:
            if max_batches is not None and batches_executed >= max_batches:
                stopped_early = True
                break

            try:
                async with self.db.session() as session:
                    cp = await session.get(ConversationIngestionCheckpointORM, conv.id)
                    if cp is None:
                        cp = ConversationIngestionCheckpointORM(
                            conversation_id=conv.id,
                            last_analyzed_sequence=0,
                            status="pending",
                            attempts=0,
                            updated_at=utc_now(),
                        )
                        session.add(cp)
                        await session.flush()
                    elif force_reanalyze:
                        cp.last_analyzed_sequence = 0
                        cp.last_analyzed_message_id = None
                        cp.status = "pending"
                        cp.last_error = None
                        cp.updated_at = utc_now()

                    start_seq = cp.last_analyzed_sequence
                    unprocessed_msgs = (
                        await session.execute(
                            select(MessageORM)
                            .where(MessageORM.conversation_id == conv.id)
                            .where(MessageORM.sequence_number > start_seq)
                            .order_by(MessageORM.sequence_number.asc())
                        )
                    ).scalars().all()
                    if not unprocessed_msgs:
                        cp.status = "completed"
                        cp.updated_at = utc_now()
                        run_row = await session.get(HistoricalIngestionRunORM, run_id)
                        if run_row is not None:
                            run_row.processed_conversations += 1
                            run_row.updated_at = utc_now()
                        continue

                    cp.status = "processing"
                    cp.attempts += 1
                    cp.updated_at = utc_now()

                    # Fetch read-only assistant message map only to give LLM turn context when enabled
                    all_msgs = (
                        await session.execute(
                            select(MessageORM)
                            .where(MessageORM.conversation_id == conv.id)
                            .order_by(MessageORM.sequence_number.asc())
                        )
                    ).scalars().all()

                # Build read-only next-assistant lookup for optional Qwen extraction
                next_assistant_by_seq: dict[int, str] = {}
                for idx, m in enumerate(all_msgs):
                    if m.role == "user" and idx + 1 < len(all_msgs) and all_msgs[idx + 1].role == "assistant":
                        next_assistant_by_seq[m.sequence_number] = all_msgs[idx + 1].content

                existing_slugs: list[str] = []
                if use_llm and self.pattern_extractor is not None:
                    async with self.db.session() as session:
                        existing_slugs = list(
                            (await session.execute(select(ProfileObservationORM.slug))).scalars().all()
                        )

                # Process unread messages in safe batches with checkpoint commits per batch
                for batch_start in range(0, len(unprocessed_msgs), safe_batch):
                    if max_batches is not None and batches_executed >= max_batches:
                        stopped_early = True
                        break

                    batch = unprocessed_msgs[batch_start : batch_start + safe_batch]
                    batch_insights_added = 0
                    batch_dups_skipped = 0

                    for msg in batch:
                        # CRITICAL PROVENANCE RULE: Only process user-origin messages for facts/insights/observations
                        if msg.role == "user":
                            domain_hint = infer_fact_domain(msg.content)

                            # A. Explicit personal facts
                            for fact in extract_explicit_personal_facts(msg.content):
                                res = await self.profile_manager.upsert_personal_knowledge(
                                    fact,
                                    conversation_id=conv.id,
                                    message_id=msg.id,
                                    source_type="explicit_user_statement",
                                    source_role="user",
                                    confidence=1.0,
                                    status="user_confirmed",
                                )
                                if res.get("updated"):
                                    facts_extracted += 1

                            # B. Deterministic structured historical insights
                            candidate_insights = extract_deterministic_user_insights(
                                msg.content, domain_hint=domain_hint
                            )

                            # C. Optional Qwen enrichment (strictly user-provenance checked)
                            if use_llm and self.pattern_extractor is not None:
                                try:
                                    llm_res = await self.pattern_extractor.extract(
                                        user_message=msg.content,
                                        assistant_message=next_assistant_by_seq.get(
                                            msg.sequence_number, ""
                                        ),
                                        domain=domain_hint,
                                        existing_slugs=existing_slugs,
                                        source_role="user",
                                    )
                                    for cand_obs in llm_res.observations:
                                        obs_res = await self.profile_manager.apply_validated_observation(
                                            cand_obs,
                                            conversation_id=conv.id,
                                            message_id=msg.id,
                                            domain=domain_hint,
                                            source_role="user",
                                            extraction_method="historical_qwen_v1",
                                        )
                                        if obs_res.get("applied"):
                                            observations_updated += 1
                                            if cand_obs.slug not in existing_slugs:
                                                existing_slugs.append(cand_obs.slug)
                                    for know in llm_res.personal_knowledge:
                                        k_res = await self.profile_manager.upsert_personal_knowledge(
                                            know,
                                            conversation_id=conv.id,
                                            message_id=msg.id,
                                            source_type="inferred",
                                            source_role="user",
                                            confidence=0.62,
                                        )
                                        if k_res.get("updated"):
                                            facts_extracted += 1
                                    for llm_ins in llm_res.insights:
                                        candidate_insights.append(llm_ins)
                                except Exception as exc:
                                    logger.warning(
                                        "Historical LLM enrichment skipped for msg=%s (%s); keeping deterministic insights.",
                                        msg.id,
                                        exc,
                                    )

                            # Persist deduplicated user insights cleanly
                            if candidate_insights:
                                async with self.db.session() as session:
                                    for ins in candidate_insights:
                                        h = _compute_insight_hash(
                                            conv.id, ins.insight_type, ins.summary
                                        )
                                        exists = (
                                            await session.execute(
                                                select(ConversationInsightORM.id)
                                                .where(ConversationInsightORM.conversation_id == conv.id)
                                                .where(ConversationInsightORM.source_hash == h)
                                                .limit(1)
                                            )
                                        ).scalar_one_or_none()
                                        if exists is not None:
                                            batch_dups_skipped += 1
                                            continue
                                        keywords = _extract_keywords(
                                            f"{ins.title} {ins.summary}"
                                        )
                                        session.add(
                                            ConversationInsightORM(
                                                id=str(uuid.uuid4()),
                                                conversation_id=conv.id,
                                                message_id=msg.id,
                                                source_role="user",
                                                insight_type=ins.insight_type,
                                                domain=ins.domain,
                                                title=ins.title[:200],
                                                summary=ins.summary[:1000],
                                                keywords_json=json.dumps(keywords),
                                                source_hash=h,
                                                confidence=round(float(ins.confidence), 3),
                                                extraction_method=(
                                                    "historical_hybrid_v1"
                                                    if use_llm
                                                    else "historical_det_v1"
                                                ),
                                                message_timestamp=msg.created_at,
                                                created_at=utc_now(),
                                            )
                                        )
                                        batch_insights_added += 1

                    # Advance durable checkpoint cleanly at end of batch
                    last_msg = batch[-1]
                    is_conv_done = (batch_start + len(batch)) >= len(unprocessed_msgs)
                    async with self.db.session() as session:
                        cp_row = await session.get(ConversationIngestionCheckpointORM, conv.id)
                        if cp_row is not None:
                            cp_row.last_analyzed_sequence = last_msg.sequence_number
                            cp_row.last_analyzed_message_id = last_msg.id
                            cp_row.status = "completed" if is_conv_done else "pending"
                            cp_row.last_error = None
                            cp_row.updated_at = utc_now()

                        run_row = await session.get(HistoricalIngestionRunORM, run_id)
                        if run_row is not None:
                            run_row.completed_batches += 1
                            run_row.total_batches += 1
                            run_row.last_conversation_id = conv.id
                            run_row.last_message_seq = last_msg.sequence_number
                            run_row.extracted_insights_count += batch_insights_added
                            run_row.skipped_duplicates_count += batch_dups_skipped
                            if is_conv_done:
                                run_row.processed_conversations += 1
                            run_row.updated_at = utc_now()

                    batches_executed += 1

            except Exception as exc:
                logger.exception("Historical ingestion failed for conversation %s", conv.id)
                async with self.db.session() as session:
                    cp_row = await session.get(ConversationIngestionCheckpointORM, conv.id)
                    if cp_row is not None:
                        cp_row.status = "failed"
                        cp_row.last_error = str(exc)[:500]
                        cp_row.updated_at = utc_now()
                    run_row = await session.get(HistoricalIngestionRunORM, run_id)
                    if run_row is not None:
                        run_row.last_error = f"Conversation {conv.id}: {str(exc)[:300]}"
                        run_row.updated_at = utc_now()

        async with self.db.session() as session:
            run_row = await session.get(HistoricalIngestionRunORM, run_id)
            if run_row is not None:
                run_row.status = "paused" if stopped_early else "completed"
                if not stopped_early:
                    run_row.completed_at = utc_now()
                run_row.updated_at = utc_now()

        await DomainConsolidationEngine(self.db).consolidate_all(record_version=False)
        status_resp = await self.get_status()
        status_resp.facts_extracted = facts_extracted
        status_resp.observations_updated = observations_updated
        return status_resp
