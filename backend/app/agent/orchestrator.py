"""Agent orchestrator with research policy, full-text enforcement, grounding review, and SSE output."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import TYPE_CHECKING, Any

from app.agent.agent_models import AgentChatRequest, ToolCallRequest
from app.agent.execution_context import ExecutionContext, SessionContextManager
from app.agent.prompts import build_agent_system_prompt
from app.agent.tool_executor import INTERNET_RESEARCH_TOOLS, ToolExecutor
from app.agent.tool_registry import ToolRegistry
from app.core.errors import build_sse_error_event, sanitize_error_message
from app.core.identity import get_configured_identity
from app.core.logging_config import conversation_id_var, request_id_var
from app.personalization.explicit_fact_extractor import extract_explicit_personal_facts
from app.personalization.personalizer import PersonalizationGuidance, detect_domain

if TYPE_CHECKING:
    from app.personalization.cognitive_twin import CognitiveTwinEngine
    from app.personalization.discovery_engine import GuidedDiscoveryEngine
    from app.personalization.learning_manager import LearningManager
    from app.personalization.personalizer import ResponsePersonalizer
from app.research.grounding import (
    VerificationStatus,
    build_evidence_bundle,
    compute_deterministic_verification_status,
    review_grounded_answer,
)
from app.research.policy import ResearchPlan, ResearchPolicyConfig, ResearchPolicyEngine
from app.research.store import ResearchStore
from app.schemas.settings import EffectiveResearchSettings
from app.services.ollama_service import (
    OllamaConnectionError,
    OllamaGenerationError,
    OllamaModelNotFoundError,
    OllamaService,
)

SOURCE_GROUP_PATTERN = re.compile(r"\[((?:src_\d+(?:\s*,\s*src_\d+)*))\]")
logger = logging.getLogger(__name__)


def _chunk_text_for_stream(text: str, words_per_chunk: int = 2) -> list[str]:
    """Split text into small whitespace-preserving chunks for progressive SSE streaming."""
    tokens = re.findall(r"\S+\s*|\s+", text)
    if not tokens:
        return [text] if text else []
    chunks: list[str] = []
    for idx in range(0, len(tokens), words_per_chunk):
        chunks.append("".join(tokens[idx : idx + words_per_chunk]))
    return chunks


def _tool_status_message(tool_name: str) -> tuple[str, str]:
    """Return UI stage and user-facing activity message for a tool invocation."""
    if tool_name == "search_news":
        return "searching_news", "Searching news..."
    if tool_name == "search_web":
        return "searching_web", "Searching the web..."
    if tool_name == "read_webpage":
        return "reading_webpage", "Reading webpage..."
    if tool_name == "get_weather":
        return "checking_weather", "Checking live local weather..."
    return "calling_tool", f"Calling {tool_name}..."


def _finalize_citations(
    answer: str,
    research_store: ResearchStore,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify source IDs against ResearchStore, separate failed extractions, and number citations."""
    ordered_ids: list[str] = []
    seen_ids: set[str] = set()

    def register_valid_source(sid: str) -> int | None:
        source = research_store.get_source(sid)
        if source is None or source.fetch_status == "failed":
            return None
        if sid not in seen_ids:
            seen_ids.add(sid)
            ordered_ids.append(sid)
        return ordered_ids.index(sid) + 1

    def replace_group(match: re.Match[str]) -> str:
        raw_ids = [part.strip() for part in match.group(1).split(",")]
        replacements: list[str] = []
        for sid in raw_ids:
            num = register_valid_source(sid)
            if num is not None:
                replacements.append(f"[{num}]")
        return "".join(replacements)

    normalized_answer = SOURCE_GROUP_PATTERN.sub(replace_group, answer)
    normalized_answer = re.sub(r"\n+\s*((?:\[\d+\])+)", r" \1", normalized_answer)
    normalized_answer = re.sub(r"[ \t]{2,}", " ", normalized_answer)
    normalized_answer = re.sub(r"[ \t]+([.,;!?])", r"\1", normalized_answer).strip()

    # If model omitted [src_N] markers but successfully read pages, attach verified read sources
    if not ordered_ids:
        for src in research_store.list_sources():
            if src.fetch_status == "fetched" and src.source_id not in seen_ids:
                seen_ids.add(src.source_id)
                ordered_ids.append(src.source_id)

    citations: list[dict[str, Any]] = []
    for idx, sid in enumerate(ordered_ids, start=1):
        src = research_store.get_source(sid)
        if src is None or src.fetch_status == "failed":
            continue
        payload = src.to_citation_payload()
        payload["citation_number"] = idx
        citations.append(payload)

    failed_sources: list[dict[str, Any]] = [
        src.to_citation_payload()
        for src in research_store.list_sources()
        if src.fetch_status == "failed"
    ]

    return normalized_answer, citations, failed_sources


def _compact_tool_activity(ev: dict[str, Any]) -> dict[str, Any]:
    """Build a compact UI-ready tool activity record without storing full webpage HTML/text."""
    raw_output = ev.get("output")
    compact_output: Any = None
    if isinstance(raw_output, dict):
        compact_output = {}
        for key in (
            "query",
            "result_count",
            "title",
            "source_id",
            "fetch_method",
            "fetch_status",
            "browser_rendered",
            "extracted_characters",
            "operation",
            "a",
            "b",
            "result",
            "expression",
            "date",
            "time",
            "weekday",
            "timezone_name",
            "utc_offset",
            "resolved_location",
            "condition",
            "temperature_c",
            "humidity_pct",
            "wind_speed_kmh",
        ):
            if key in raw_output:
                compact_output[key] = raw_output[key]
        if not compact_output:
            compact_output = None
    elif raw_output is not None:
        compact_output = raw_output

    return {
        "callId": ev.get("call_id"),
        "toolName": ev.get("tool_name"),
        "status": "success" if ev.get("success") else "error",
        "output": compact_output,
        "error": ev.get("error"),
        "durationMs": ev.get("duration_ms"),
    }


class AgentOrchestrator:
    """Runs the model-driven tool-calling loop with evidence verification and safeguards."""

    def __init__(
        self,
        ollama_service: OllamaService,
        tool_registry: ToolRegistry,
        tool_executor: ToolExecutor,
        session_manager: SessionContextManager,
        max_iterations: int = 8,
        max_execution_seconds: float = 120.0,
        max_search_calls: int = 4,
        max_webpage_reads: int = 4,
        max_browser_pages: int = 2,
        min_full_text_broad: int = 2,
        min_full_text_narrow: int = 1,
        enable_fallback_reading: bool = True,
        enable_grounding_review: bool = True,
        default_timezone: str = "Asia/Kolkata",
        policy_engine: ResearchPolicyEngine | None = None,
        settings_loader: Callable[[], Awaitable[EffectiveResearchSettings]] | None = None,
        personalizer: ResponsePersonalizer | None = None,
        learning_manager: LearningManager | None = None,
        discovery_engine: GuidedDiscoveryEngine | None = None,
        cognitive_twin_engine: CognitiveTwinEngine | None = None,
    ) -> None:
        self.ollama_service = ollama_service
        self.tool_registry = tool_registry
        self.tool_executor = tool_executor
        self.session_manager = session_manager
        self.max_iterations = max_iterations
        self.max_execution_seconds = max_execution_seconds
        self.max_search_calls = max_search_calls
        self.max_webpage_reads = max_webpage_reads
        self.max_browser_pages = max_browser_pages
        self.enable_fallback_reading = enable_fallback_reading
        self.enable_grounding_review = enable_grounding_review
        self.default_timezone = default_timezone
        self.settings_loader = settings_loader
        self.personalizer = personalizer
        self.learning_manager = learning_manager
        self.discovery_engine = discovery_engine
        self.cognitive_twin_engine = cognitive_twin_engine
        self.policy_engine = policy_engine or ResearchPolicyEngine(
            ResearchPolicyConfig(
                min_full_text_broad=min_full_text_broad,
                min_full_text_narrow=min_full_text_narrow,
            )
        )

    @staticmethod
    def _parse_tool_call(raw_call: Any, iteration: int, index: int) -> ToolCallRequest:
        """Normalize an Ollama tool_call entry into a ToolCallRequest without crashing."""
        default_id = f"call_{iteration}_{index}_{uuid.uuid4().hex[:8]}"
        if not isinstance(raw_call, dict):
            return ToolCallRequest(call_id=default_id, name="", raw_arguments={})

        call_id = str(raw_call.get("id") or default_id)
        func = raw_call.get("function")
        if not isinstance(func, dict):
            return ToolCallRequest(call_id=call_id, name="", raw_arguments={})

        name = str(func.get("name") or "")
        raw_arguments = func.get("arguments", {})
        return ToolCallRequest(
            call_id=call_id,
            name=name,
            raw_arguments=raw_arguments,
        )

    async def _execute_tool_with_progress(
        self,
        call_req: ToolCallRequest,
        context: ExecutionContext,
    ) -> AsyncIterator[dict[str, Any]]:
        """Execute a tool while streaming intermediate progress events live."""
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def progress_listener(stage_slug: str, stage_msg: str) -> None:
            await queue.put(
                {"type": "status", "stage": stage_slug, "message": stage_msg}
            )

        previous_listener = context.on_progress
        context.on_progress = progress_listener

        async def run_exec() -> Any:
            try:
                return await self.tool_executor.execute(call_req, context=context)
            finally:
                await queue.put(None)

        task = asyncio.create_task(run_exec())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
            tool_result = await task
        finally:
            context.on_progress = previous_listener
            if not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass

        context.append_tool_result(tool_result)
        display_name = tool_result.tool_name
        yield {
            "type": "status",
            "stage": "receiving_result",
            "message": (
                f"Received result from {display_name}"
                if tool_result.success
                else f"Tool {display_name} reported an error"
            ),
        }
        yield {
            "type": "tool_result",
            "call_id": tool_result.call_id,
            "tool_name": tool_result.tool_name,
            "success": tool_result.success,
            "output": tool_result.output,
            "error": tool_result.error,
            "truncated": tool_result.truncated,
            "duration_ms": tool_result.duration_ms,
        }

    async def _run_controlled_tool_call(
        self,
        *,
        tool_name: str,
        raw_arguments: dict[str, Any],
        iteration: int,
        index: int,
        context: ExecutionContext,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Execute a backend-initiated fallback tool call and return SSE events + success flag."""
        call_req = ToolCallRequest(
            call_id=f"fallback_{iteration}_{index}_{uuid.uuid4().hex[:8]}",
            name=tool_name,
            raw_arguments=raw_arguments,
        )
        stage, status_msg = _tool_status_message(tool_name)
        events: list[dict[str, Any]] = [
            {"type": "status", "stage": stage, "message": status_msg},
            {
                "type": "tool_call",
                "call_id": call_req.call_id,
                "tool_name": tool_name,
                "arguments": raw_arguments,
                "iteration": iteration,
            },
        ]

        context.append_assistant_tool_calls(
            content="",
            tool_calls=[
                {
                    "id": call_req.call_id,
                    "function": {"name": tool_name, "arguments": raw_arguments},
                }
            ],
        )

        succeeded = False
        async for ev in self._execute_tool_with_progress(call_req, context):
            events.append(ev)
            if ev.get("type") == "tool_result":
                succeeded = bool(ev.get("success", False))
        return events, succeeded

    async def _enforce_full_text_reading(
        self,
        *,
        research_store: ResearchStore,
        policy_plan: ResearchPlan,
        context: ExecutionContext,
        iteration: int,
        deadline: float,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Ensure required full-text webpages are read when Qwen skipped read_webpage."""
        required_reads = self.policy_engine.required_full_text_for_executed_tools(
            initial_plan=policy_plan,
            used_news_search=research_store.used_news_search,
            used_web_search=research_store.used_web_search,
        )
        if required_reads <= 0:
            return [], False

        current_indep = research_store.independent_fetched_count()
        needed = required_reads - current_indep
        if needed <= 0 or research_store.remaining_webpage_reads() <= 0:
            return [], False

        budget = min(needed, research_store.remaining_webpage_reads())
        candidates = research_store.select_candidates_for_reading(
            limit=budget,
            prefer_official=policy_plan.prefer_official_sources,
        )
        if not candidates:
            return [], False

        emitted: list[dict[str, Any]] = [
            {
                "type": "status",
                "stage": "enforcing_full_text",
                "message": "Retrieving full article content for evidence verification...",
            }
        ]

        # Try up to two rounds so if an article is 403/paywalled, a backup source is fetched
        for round_idx in range(2):
            current_indep = research_store.independent_fetched_count()
            still_needed = required_reads - current_indep
            if still_needed <= 0 or research_store.remaining_webpage_reads() <= 0:
                break

            round_budget = min(still_needed, research_store.remaining_webpage_reads())
            round_candidates = research_store.select_candidates_for_reading(
                limit=round_budget,
                prefer_official=policy_plan.prefer_official_sources,
            )
            if not round_candidates:
                break

            if len(round_candidates) == 1:
                tool_events, _ = await self._run_controlled_tool_call(
                    tool_name="read_webpage",
                    raw_arguments={"source_id": round_candidates[0].source_id},
                    iteration=iteration,
                    index=round_idx * 10,
                    context=context,
                )
                emitted.extend(tool_events)
                continue

            # Execute multiple candidate webpage reads concurrently to minimize wall-clock latency
            call_requests = [
                ToolCallRequest(
                    call_id=f"fallback_{iteration}_{round_idx}_{idx}_{uuid.uuid4().hex[:8]}",
                    name="read_webpage",
                    raw_arguments={"source_id": src.source_id},
                )
                for idx, src in enumerate(round_candidates)
            ]
            results = await asyncio.gather(
                *(self.tool_executor.execute(req, context=context) for req in call_requests)
            )

            context.append_assistant_tool_calls(
                content="",
                tool_calls=[
                    {
                        "id": req.call_id,
                        "function": {"name": req.name, "arguments": req.raw_arguments},
                    }
                    for req in call_requests
                ],
            )

            for req, tool_result in zip(call_requests, results):
                context.append_tool_result(tool_result)
                emitted.append({"type": "status", "stage": "reading_webpage", "message": "Reading webpage..."})
                emitted.append(
                    {
                        "type": "tool_call",
                        "call_id": req.call_id,
                        "tool_name": req.name,
                        "arguments": req.raw_arguments,
                        "iteration": iteration,
                    }
                )
                emitted.append(
                    {
                        "type": "status",
                        "stage": "receiving_result",
                        "message": (
                            f"Received result from {tool_result.tool_name}"
                            if tool_result.success
                            else f"Tool {tool_result.tool_name} reported an error"
                        ),
                    }
                )
                emitted.append(
                    {
                        "type": "tool_result",
                        "call_id": tool_result.call_id,
                        "tool_name": tool_result.tool_name,
                        "success": tool_result.success,
                        "output": tool_result.output,
                        "error": tool_result.error,
                        "truncated": tool_result.truncated,
                        "duration_ms": tool_result.duration_ms,
                    }
                )

        return emitted, True

    async def run_stream(
        self,
        request_data: AgentChatRequest,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Execute the agent loop under per-conversation lock with persistent turn storage."""
        raw_conv_id = request_data.conversation_id or request_data.session_id or ""
        req_token = request_id_var.set(request_data.request_id or "-")
        conv_token = conversation_id_var.set(raw_conv_id or "-")
        try:
            async with self.session_manager.conversation_lock(raw_conv_id):
                conv_id, is_duplicate, replay_msg = await self.session_manager.begin_user_turn(
                    conversation_id=raw_conv_id,
                    user_message=request_data.message,
                    request_id=request_data.request_id,
                )
                conversation_id_var.set(conv_id)
                target_model = self.ollama_service.resolve_model(request_data.model)

                if is_duplicate and replay_msg is not None:
                    logger.info("Replaying previously persisted turn for duplicate request_id")
                    yield {
                        "type": "start",
                        "conversation_id": conv_id,
                        "session_id": conv_id,
                        "model": replay_msg.get("model") or target_model,
                    }
                    for chunk in _chunk_text_for_stream(str(replay_msg.get("content") or "")):
                        if is_disconnected is not None and await is_disconnected():
                            return
                        yield {"type": "token", "content": chunk}
                        await asyncio.sleep(0.005)
                    citations = replay_msg.get("citations") or []
                    failed_sources = replay_msg.get("failed_sources") or []
                    ver_status = replay_msg.get("verification_status")
                    counts = replay_msg.get("counts")
                    if citations or failed_sources or ver_status is not None:
                        yield {
                            "type": "sources",
                            "citations": citations,
                            "failed_sources": failed_sources,
                            "verification_status": ver_status,
                            "counts": counts,
                        }
                    yield {
                        "type": "done",
                        "conversation_id": conv_id,
                        "session_id": conv_id,
                        "model": replay_msg.get("model") or target_model,
                        "iterations": 1,
                        "tool_calls_count": len(replay_msg.get("tool_activities") or []),
                        "sources_count": len(citations),
                        "verification_status": ver_status,
                    }
                    return

                tool_activities_by_id: dict[str, dict[str, Any]] = {}
                tool_activity_order: list[str] = []
                streamed_tokens: list[str] = []
                error_message: str | None = None
                active_research_mode: str | None = None
                completed = False

                logger.info("Agent run started (model=%s)", target_model)
                try:
                    async for ev in self._run_locked_stream(
                        conv_id=conv_id,
                        request_data=request_data,
                        target_model=target_model,
                        is_disconnected=is_disconnected,
                    ):
                        ev_type = ev.get("type")
                        if ev_type == "start":
                            active_research_mode = ev.get("research_mode")
                        elif ev_type == "tool_call":
                            cid = str(ev.get("call_id") or "")
                            if cid and cid not in tool_activities_by_id:
                                tool_activity_order.append(cid)
                                tool_activities_by_id[cid] = {
                                    "callId": cid,
                                    "toolName": ev.get("tool_name"),
                                    "arguments": ev.get("arguments"),
                                    "status": "running",
                                }
                        elif ev_type == "tool_result":
                            cid = str(ev.get("call_id") or "")
                            compact = _compact_tool_activity(ev)
                            if not ev.get("success", True):
                                logger.warning(
                                    "Tool '%s' failed: %s",
                                    ev.get("tool_name"),
                                    sanitize_error_message(str(ev.get("error") or "")),
                                )
                            if cid in tool_activities_by_id:
                                tool_activities_by_id[cid].update(compact)
                            elif cid:
                                tool_activity_order.append(cid)
                                tool_activities_by_id[cid] = compact
                        elif ev_type == "token":
                            streamed_tokens.append(str(ev.get("content") or ""))
                        elif ev_type == "error":
                            error_message = str(ev.get("error") or "Agent execution failed.")
                        elif ev_type == "done":
                            completed = True
                            ev["tool_activities"] = [
                                tool_activities_by_id[cid] for cid in tool_activity_order
                            ]
                            logger.info(
                                "Agent run completed (mode=%s, iterations=%s, tools=%s, sources=%s)",
                                ev.get("research_mode"),
                                ev.get("iterations"),
                                ev.get("tool_calls_count"),
                                ev.get("sources_count"),
                            )

                        yield ev
                finally:
                    if not completed:
                        ordered_activities = [
                            tool_activities_by_id[cid] for cid in tool_activity_order
                        ]
                        partial_text = "".join(streamed_tokens).strip()
                        turn_status = "failed" if error_message else "interrupted"
                        logger.warning(
                            "Agent run ended without completion (status=%s, mode=%s)",
                            turn_status,
                            active_research_mode,
                        )
                        meta: dict[str, Any] = {
                            "model": target_model,
                            "research_mode": active_research_mode,
                            "tool_activities": ordered_activities,
                        }
                        if error_message:
                            meta["error"] = error_message
                        commit_coro = self.session_manager.commit_turn(
                            session_id=conv_id,
                            user_message=request_data.message,
                            assistant_message=(
                                partial_text
                                or (f"Error: {error_message}" if error_message else "_Generation interrupted._")
                            ),
                            status=turn_status,
                            metadata=meta,
                        )
                        commit_task = asyncio.ensure_future(commit_coro)
                        try:
                            await asyncio.shield(commit_task)
                        except BaseException:
                            try:
                                await commit_task
                            except Exception as exc:
                                logger.error(
                                    "Failed persisting non-completed turn: %s",
                                    sanitize_error_message(str(exc)),
                                )
                            raise
        finally:
            conversation_id_var.reset(conv_token)
            request_id_var.reset(req_token)

    async def _run_locked_stream(
        self,
        *,
        conv_id: str,
        request_data: AgentChatRequest,
        target_model: str,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Execute the agent loop inside a locked conversation turn."""
        deadline = time.monotonic() + self.max_execution_seconds
        effective_settings = (
            await self.settings_loader()
            if self.settings_loader is not None
            else EffectiveResearchSettings(timezone=self.default_timezone)
        )
        is_local_only = effective_settings.research_mode == "local_only"
        tools_payload = self.tool_registry.to_ollama_tools(
            exclude=INTERNET_RESEARCH_TOOLS if is_local_only else None
        )

        research_store = ResearchStore(
            max_search_calls=self.max_search_calls,
            max_webpage_reads=self.max_webpage_reads,
            max_browser_pages=self.max_browser_pages,
        )
        policy_plan = self.policy_engine.evaluate_query(
            request_data.message,
            research_mode=effective_settings.research_mode,
        )
        base_intent = self.policy_engine.evaluate_query(
            request_data.message,
            research_mode="auto",
        )

        # Persist any explicit facts in this user message first so identity & domain profile are immediate.
        identity_cfg = get_configured_identity()
        confirmed_user_name = identity_cfg.user_name
        pci_guidance: PersonalizationGuidance | None = None
        if self.personalizer is not None:
            try:
                user_msg_id = self.session_manager.get_latest_user_message_id(conv_id)
                for explicit_fact in extract_explicit_personal_facts(request_data.message):
                    await self.personalizer.profile_manager.upsert_personal_knowledge(
                        explicit_fact,
                        conversation_id=conv_id,
                        message_id=user_msg_id,
                        source_type="explicit_user_statement",
                        source_role="user",
                        confidence=1.0,
                        status="user_confirmed",
                    )
                confirmed_user_name = await self.personalizer.memory_manager.get_confirmed_user_name()
                pci_guidance = await self.personalizer.build_guidance(
                    request_data.message,
                    conversation_id=conv_id,
                )
            except Exception as exc:
                logger.warning(
                    "PCI personalization retrieval failed safely: %s",
                    type(exc).__name__,
                )

        if self.discovery_engine is not None:
            user_msg_id = self.session_manager.get_latest_user_message_id(conv_id)
            disc_result = await self.discovery_engine.handle_chat_turn(
                conversation_id=conv_id,
                user_message=request_data.message,
                user_message_id=user_msg_id,
                model=target_model,
            )
            if disc_result is not None:
                disc_reply, disc_session = disc_result
                yield {
                    "type": "start",
                    "conversation_id": conv_id,
                    "session_id": conv_id,
                    "model": target_model,
                    "research_mode": effective_settings.research_mode,
                }
                yield {
                    "type": "status",
                    "stage": "cognitive_discovery",
                    "message": f"Guided Cognitive Discovery ({disc_session.domain})...",
                }
                for chunk in _chunk_text_for_stream(disc_reply):
                    if is_disconnected is not None and await is_disconnected():
                        return
                    yield {"type": "token", "content": chunk}
                    await asyncio.sleep(0.005)
                assistant_msg_id = await self.session_manager.commit_turn(
                    session_id=conv_id,
                    user_message=request_data.message,
                    assistant_message=disc_reply,
                    status="completed",
                    metadata={
                        "model": target_model,
                        "research_mode": effective_settings.research_mode,
                        "discovery_session_id": disc_session.id,
                        "discovery_status": disc_session.status,
                        "discovery_domain": disc_session.domain,
                    },
                    sources=[],
                )
                yield {
                    "type": "done",
                    "conversation_id": conv_id,
                    "session_id": conv_id,
                    "message_id": assistant_msg_id,
                    "model": target_model,
                    "research_mode": effective_settings.research_mode,
                    "iterations": 1,
                    "tool_calls_count": 0,
                    "sources_count": 0,
                    "verification_status": None,
                }
                return

        if self.cognitive_twin_engine is not None:
            from app.personalization.cognitive_twin import is_cognitive_twin_simulation_query
            from app.personalization.schemas import TwinSimulateRequest

            if is_cognitive_twin_simulation_query(request_data.message):
                pred = await self.cognitive_twin_engine.simulate_decision(
                    TwinSimulateRequest(scenario=request_data.message, use_llm=True)
                )
                twin_reply = self.cognitive_twin_engine.format_simulation_reply(pred)
                yield {
                    "type": "start",
                    "conversation_id": conv_id,
                    "session_id": conv_id,
                    "model": target_model,
                    "research_mode": effective_settings.research_mode,
                }
                yield {
                    "type": "status",
                    "stage": "cognitive_twin",
                    "message": f"Running Cognitive Twin simulation ({pred.domain})...",
                }
                for chunk in _chunk_text_for_stream(twin_reply):
                    if is_disconnected is not None and await is_disconnected():
                        return
                    yield {"type": "token", "content": chunk}
                    await asyncio.sleep(0.005)
                assistant_msg_id = await self.session_manager.commit_turn(
                    session_id=conv_id,
                    user_message=request_data.message,
                    assistant_message=twin_reply,
                    status="completed",
                    metadata={
                        "model": target_model,
                        "research_mode": effective_settings.research_mode,
                        "twin_prediction_id": pred.id,
                        "twin_domain": pred.domain,
                        "twin_confidence": pred.confidence,
                    },
                    sources=[],
                )
                yield {
                    "type": "done",
                    "conversation_id": conv_id,
                    "session_id": conv_id,
                    "message_id": assistant_msg_id,
                    "model": target_model,
                    "research_mode": effective_settings.research_mode,
                    "iterations": 1,
                    "tool_calls_count": 0,
                    "sources_count": 0,
                    "verification_status": None,
                }
                return

        system_prompt = build_agent_system_prompt(
            effective_settings,
            current_info_requested_in_local_mode=(
                is_local_only and base_intent.requires_research
            ),
            identity=identity_cfg,
            confirmed_user_name=confirmed_user_name,
        )
        if pci_guidance is not None and pci_guidance.prompt_addendum:
            system_prompt = f"{system_prompt}\n\n{pci_guidance.prompt_addendum}"

        context: ExecutionContext = await self.session_manager.prepare_execution_context(
            session_id=conv_id,
            user_message=request_data.message,
            system_prompt=system_prompt,
            client_messages=request_data.messages,
            research_store=research_store,
            research_settings=effective_settings,
            exclude_latest_user_turn=True,
        )

        yield {
            "type": "start",
            "conversation_id": conv_id,
            "session_id": conv_id,
            "model": target_model,
            "research_mode": effective_settings.research_mode,
        }
        yield {
            "type": "status",
            "stage": "understanding",
            "message": "Understanding your request...",
        }

        draft_answer: str | None = None
        used_model = target_model
        fallback_search_attempted = False
        fallback_read_attempted = False
        synthesis_ready = False
        already_streamed_tokens = False

        for iteration in range(1, self.max_iterations + 1):
            if is_disconnected is not None and await is_disconnected():
                return

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                yield {
                    "type": "error",
                    "error": (
                        f"Agent execution exceeded the maximum allowed time "
                        f"of {self.max_execution_seconds:.0f}s."
                    ),
                }
                return

            context.iterations = iteration
            can_stream_live = (
                synthesis_ready
                and not self.enable_grounding_review
                and inspect.isasyncgenfunction(getattr(self.ollama_service, "stream_chat_step", None))
            )

            if can_stream_live:
                yield {
                    "type": "status",
                    "stage": "research_complete",
                    "message": "Research complete. Streaming cited response...",
                }
                streamed_parts: list[str] = []
                try:
                    async for stream_ev in self.ollama_service.stream_chat_step(
                        messages=context.snapshot_messages(),
                        model=target_model,
                        temperature=request_data.temperature,
                        timeout_override=remaining,
                        is_disconnected=is_disconnected,
                    ):
                        if stream_ev.get("type") == "token":
                            tok = str(stream_ev.get("content") or "")
                            if tok:
                                streamed_parts.append(tok)
                                yield {"type": "token", "content": tok}
                        elif stream_ev.get("type") == "done":
                            used_model = str(stream_ev.get("model") or target_model)
                except OllamaConnectionError as exc:
                    yield build_sse_error_event(
                        code="ollama_unavailable",
                        message=str(exc),
                        recoverable=True,
                        hint="Start Ollama locally and ensure it is listening on port 11434.",
                    )
                    return
                except OllamaModelNotFoundError as exc:
                    yield build_sse_error_event(
                        code="model_not_found",
                        message=str(exc),
                        recoverable=False,
                        hint=f"Pull the configured model manually with 'ollama pull {target_model}'.",
                    )
                    return
                except OllamaGenerationError as exc:
                    yield build_sse_error_event(
                        code="ollama_generation_error",
                        message=str(exc),
                        recoverable=True,
                    )
                    return

                joined = "".join(streamed_parts).strip()
                if not joined:
                    yield {
                        "type": "error",
                        "error": "The local model returned an empty response.",
                    }
                    return
                draft_answer = "".join(streamed_parts)
                already_streamed_tokens = True
                break

            if synthesis_ready:
                yield {
                    "type": "status",
                    "stage": "synthesizing",
                    "message": "Writing cited answer from retrieved sources...",
                }

            try:
                step_result = await self.ollama_service.chat_step(
                    messages=context.snapshot_messages(),
                    tools=None if synthesis_ready else tools_payload,
                    model=target_model,
                    temperature=request_data.temperature,
                    timeout_override=remaining,
                )
            except OllamaConnectionError as exc:
                yield build_sse_error_event(
                    code="ollama_unavailable",
                    message=str(exc),
                    recoverable=True,
                    hint="Start Ollama locally and ensure it is listening on port 11434.",
                )
                return
            except OllamaModelNotFoundError as exc:
                yield build_sse_error_event(
                    code="model_not_found",
                    message=str(exc),
                    recoverable=False,
                    hint=f"Pull the configured model manually with 'ollama pull {target_model}'.",
                )
                return
            except OllamaGenerationError as exc:
                yield build_sse_error_event(
                    code="ollama_generation_error",
                    message=str(exc),
                    recoverable=True,
                )
                return

            used_model = step_result.get("model") or target_model
            assistant_msg = step_result.get("message") or {}
            content = (assistant_msg.get("content") or "").strip()
            raw_tool_calls = assistant_msg.get("tool_calls")

            if raw_tool_calls is None:
                raw_tool_calls = []
            elif not isinstance(raw_tool_calls, list):
                yield {
                    "type": "error",
                    "error": "Model returned a malformed tool_calls structure.",
                }
                return

            if not raw_tool_calls:
                # Guard 1: If policy requires research and Qwen tried to answer without searching
                if (
                    not is_local_only
                    and policy_plan.requires_research
                    and research_store.search_calls_used == 0
                    and not research_store.list_sources()
                    and not fallback_search_attempted
                    and (self.enable_fallback_reading or effective_settings.research_mode == "always_research")
                    and self.tool_registry.has(policy_plan.preferred_search_tool)
                    and iteration < self.max_iterations
                ):
                    fallback_search_attempted = True
                    yield {
                        "type": "status",
                        "stage": "enforcing_research",
                        "message": "Verifying query with live lookup...",
                    }
                    if policy_plan.preferred_search_tool == "get_weather":
                        search_args = {"location": request_data.message[:180]}
                    else:
                        search_args = {
                            "query": request_data.message[:350],
                            "count": effective_settings.default_search_results,
                        }
                        if policy_plan.preferred_search_tool == "search_news" and effective_settings.brave_freshness:
                            search_args["freshness"] = effective_settings.brave_freshness
                    search_events, _ = await self._run_controlled_tool_call(
                        tool_name=policy_plan.preferred_search_tool,
                        raw_arguments=search_args,
                        iteration=iteration,
                        index=0,
                        context=context,
                    )
                    for ev in search_events:
                        yield ev

                    # Immediately retrieve full webpage(s) if search returned candidates
                    if research_store.list_sources():
                        read_events, did_read = await self._enforce_full_text_reading(
                            research_store=research_store,
                            policy_plan=policy_plan,
                            context=context,
                            iteration=iteration,
                            deadline=deadline,
                        )
                        if did_read:
                            fallback_read_attempted = True
                            for ev in read_events:
                                yield ev

                    evidence_bundle = build_evidence_bundle(
                        user_question=request_data.message,
                        research_plan=policy_plan,
                        research_store=research_store,
                        timezone_name=effective_settings.timezone,
                    )
                    context.messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Use ONLY the retrieved search and full-text evidence below to answer "
                                "the original question concisely with [src_N] citations. If search failed or evidence "
                                "is insufficient, state that clearly without guessing.\n\n"
                                f"{evidence_bundle}"
                            ),
                        }
                    )
                    synthesis_ready = True
                    continue

                # Guard 2: Search ran, but Qwen skipped read_webpage on unread sources
                if (
                    not is_local_only
                    and self.enable_fallback_reading
                    and research_store.list_sources()
                    and not fallback_read_attempted
                    and iteration < self.max_iterations
                ):
                    read_events, did_read = await self._enforce_full_text_reading(
                        research_store=research_store,
                        policy_plan=policy_plan,
                        context=context,
                        iteration=iteration,
                        deadline=deadline,
                    )
                    if did_read:
                        fallback_read_attempted = True
                        for ev in read_events:
                            yield ev
                        evidence_bundle = build_evidence_bundle(
                            user_question=request_data.message,
                            research_plan=policy_plan,
                            research_store=research_store,
                            timezone_name=effective_settings.timezone,
                        )
                        context.messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "Full webpage evidence has now been retrieved. Write your concise final answer "
                                    "strictly grounded in the full-text evidence below and cite [src_N].\n\n"
                                    f"{evidence_bundle}"
                                ),
                            }
                        )
                        synthesis_ready = True
                        continue

                if not content:
                    yield {
                        "type": "error",
                        "error": "The local model returned an empty response.",
                    }
                    return
                draft_answer = assistant_msg.get("content") or content
                break

            context.append_assistant_tool_calls(
                content=assistant_msg.get("content") or "",
                tool_calls=raw_tool_calls,
            )

            for idx, raw_call in enumerate(raw_tool_calls):
                if is_disconnected is not None and await is_disconnected():
                    return

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    yield {
                        "type": "error",
                        "error": (
                            f"Agent execution exceeded the maximum allowed time "
                            f"of {self.max_execution_seconds:.0f}s."
                        ),
                    }
                    return

                parsed_call = self._parse_tool_call(raw_call, iteration, idx)
                display_name = parsed_call.name or "unknown_tool"
                stage, status_msg = _tool_status_message(display_name)

                yield {
                    "type": "status",
                    "stage": stage,
                    "message": status_msg,
                }
                yield {
                    "type": "tool_call",
                    "call_id": parsed_call.call_id,
                    "tool_name": display_name,
                    "arguments": parsed_call.raw_arguments,
                    "iteration": iteration,
                }

                async for tool_ev in self._execute_tool_with_progress(parsed_call, context):
                    yield tool_ev

            # Immediately prefetch full-text articles right after search so Qwen does not waste
            # an extra slow generation pass drafting from snippets alone.
            if (
                not is_local_only
                and self.enable_fallback_reading
                and policy_plan.requires_research
                and research_store.search_calls_used > 0
                and not fallback_read_attempted
                and research_store.list_sources()
                and iteration < self.max_iterations
            ):
                read_events, did_read = await self._enforce_full_text_reading(
                    research_store=research_store,
                    policy_plan=policy_plan,
                    context=context,
                    iteration=iteration,
                    deadline=deadline,
                )
                if did_read:
                    fallback_read_attempted = True
                    for ev in read_events:
                        yield ev
                    evidence_bundle = build_evidence_bundle(
                        user_question=request_data.message,
                        research_plan=policy_plan,
                        research_store=research_store,
                        timezone_name=effective_settings.timezone,
                    )
                    context.messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Full webpage evidence has now been retrieved. Write a clear, natural, well-structured answer "
                                "synthesizing all verified facts, numbers, and dates directly from the evidence below. "
                                "Place [src_N] citations inline at the end of sentences, and avoid meta-commentary about "
                                "snippet-only or failed URLs.\n\n"
                                f"{evidence_bundle}"
                            ),
                        }
                    )
                    synthesis_ready = True

            # Also move straight to live synthesis when a primary telemetry tool (e.g. get_weather) already retrieved verified data
            if (
                not is_local_only
                and not synthesis_ready
                and research_store.search_calls_used == 0
                and research_store.independent_fetched_count() >= 1
                and iteration < self.max_iterations
            ):
                evidence_bundle = build_evidence_bundle(
                    user_question=request_data.message,
                    research_plan=policy_plan,
                    research_store=research_store,
                    timezone_name=effective_settings.timezone,
                )
                context.messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Live verified telemetry/evidence has been retrieved below. "
                            "Answer the user's exact question clearly with numbers, conditions, "
                            "location details, and cite [src_N].\n\n"
                            f"{evidence_bundle}"
                        ),
                    }
                )
                synthesis_ready = True

            if iteration >= self.max_iterations:
                yield {
                    "type": "error",
                    "error": (
                        f"Maximum tool-call iterations ({self.max_iterations}) reached "
                        "without a final assistant answer. Execution stopped safely."
                    ),
                }
                return

        if draft_answer is None:
            yield {
                "type": "error",
                "error": "Agent failed to produce a final response.",
            }
            return

        final_text = draft_answer
        verification_status: VerificationStatus | None = None

        # Run local Qwen evidence-grounding review pass whenever research sources exist
        if research_store.list_sources():
            if self.enable_grounding_review:
                remaining = deadline - time.monotonic()
                if remaining > 3.0:
                    yield {
                        "type": "status",
                        "stage": "verifying_evidence",
                        "message": "Verifying claims against retrieved evidence...",
                    }
                    final_text, verification_status = await review_grounded_answer(
                        ollama_service=self.ollama_service,
                        model=used_model,
                        user_question=request_data.message,
                        draft_answer=draft_answer,
                        research_plan=policy_plan,
                        research_store=research_store,
                        timezone_name=effective_settings.timezone,
                        timeout_override=remaining,
                    )
                else:
                    verification_status = compute_deterministic_verification_status(research_store)
            else:
                verification_status = compute_deterministic_verification_status(research_store)

        normalized_answer, citations, failed_sources = _finalize_citations(
            final_text, research_store
        )
        if pci_guidance is not None and self.personalizer is not None:
            normalized_answer = self.personalizer.validate_personalised_response(
                normalized_answer, pci_guidance
            )
        counts_summary = research_store.build_counts_summary()

        if already_streamed_tokens:
            if normalized_answer != final_text:
                yield {"type": "replace_content", "content": normalized_answer}
        else:
            if research_store.search_calls_used > 0 or research_store.webpage_reads_used > 0:
                yield {
                    "type": "status",
                    "stage": "research_complete",
                    "message": "Research complete. Preparing cited response...",
                }
            else:
                yield {
                    "type": "status",
                    "stage": "preparing_response",
                    "message": "Preparing response...",
                }

            for chunk in _chunk_text_for_stream(normalized_answer):
                if is_disconnected is not None and await is_disconnected():
                    return
                yield {"type": "token", "content": chunk}
                await asyncio.sleep(0.01)

        weather_widget: dict[str, Any] | None = None
        for tr in reversed(context.tool_executions):
            if tr.tool_name == "get_weather" and tr.success and isinstance(tr.output, dict):
                weather_widget = tr.output
                break

        if citations or failed_sources or verification_status is not None or weather_widget is not None:
            sources_event: dict[str, Any] = {
                "type": "sources",
                "citations": citations,
                "failed_sources": failed_sources,
                "verification_status": verification_status,
                "counts": counts_summary,
            }
            if weather_widget is not None:
                sources_event["weather_widget"] = weather_widget
            yield sources_event

        tool_activities_summary = [
            {
                "callId": tr.call_id,
                "toolName": tr.tool_name,
                "status": "success" if tr.success else "error",
                "output": (
                    {
                        k: tr.output[k]
                        for k in (
                            "query",
                            "result_count",
                            "title",
                            "source_id",
                            "fetch_method",
                            "fetch_status",
                            "browser_rendered",
                            "extracted_characters",
                            "operation",
                            "a",
                            "b",
                            "result",
                            "expression",
                            "date",
                            "time",
                            "weekday",
                            "timezone_name",
                            "utc_offset",
                            "resolved_location",
                            "condition",
                            "temperature_c",
                            "humidity_pct",
                            "wind_speed_kmh",
                        )
                        if k in tr.output
                    }
                    if isinstance(tr.output, dict)
                    else tr.output
                ),
                "error": tr.error,
                "durationMs": tr.duration_ms,
            }
            for tr in context.tool_executions
        ]

        turn_meta: dict[str, Any] = {
            "model": used_model,
            "research_mode": effective_settings.research_mode,
            "verification_status": verification_status,
            "counts": counts_summary,
            "tool_activities": tool_activities_summary,
        }
        if weather_widget is not None:
            turn_meta["weather_widget"] = weather_widget
        if pci_guidance is not None:
            turn_meta["pci_domain"] = pci_guidance.domain
            turn_meta["pci_task_intent"] = pci_guidance.task_intent
            turn_meta["pci_pcm_version"] = pci_guidance.pcm_version
            turn_meta["applied_observation_slugs"] = pci_guidance.applied_observation_slugs

        assistant_message_id = await self.session_manager.commit_turn(
            session_id=conv_id,
            user_message=request_data.message,
            assistant_message=normalized_answer,
            status="completed",
            metadata=turn_meta,
            sources=[*citations, *failed_sources],
        )

        if self.learning_manager is not None and assistant_message_id:
            try:
                user_message_id = self.session_manager.get_latest_user_message_id(conv_id)
                await self.learning_manager.enqueue_and_trigger(
                    conversation_id=conv_id,
                    user_message_id=user_message_id,
                    assistant_message_id=assistant_message_id,
                    domain=pci_guidance.domain if pci_guidance else detect_domain(request_data.message),
                )
            except Exception as exc:
                logger.warning(
                    "PCI learning enqueue failed safely: %s",
                    type(exc).__name__,
                )

        yield {
            "type": "done",
            "conversation_id": conv_id,
            "session_id": conv_id,
            "message_id": assistant_message_id,
            "model": used_model,
            "research_mode": effective_settings.research_mode,
            "iterations": context.iterations,
            "tool_calls_count": len(context.tool_executions),
            "sources_count": len(citations),
            "verification_status": verification_status,
        }
