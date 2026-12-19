"""Comprehensive tests for Personal Cognitive Intelligence (PCI)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.agent.agent_models import AgentChatRequest
from app.agent.execution_context import SessionContextManager
from app.agent.orchestrator import AgentOrchestrator
from app.agent.tool_executor import ToolExecutor
from app.agent.tool_registry import create_default_tool_registry
from app.config import get_settings
from app.db.database import DatabaseManager
from app.db.models import ProfileUpdateJobORM, utc_now
from app.db.repository import ConversationRepository
from app.dependencies import _cached_database_manager, _cached_learning_manager, _cached_session_manager
from app.main import create_app
from app.personalization.bias_classifier import BiasClassificationEngine
from app.personalization.explicit_fact_extractor import extract_explicit_personal_facts
from app.personalization.learning_manager import LearningManager
from app.personalization.memory_manager import MemoryManager
from app.personalization.pattern_extractor import PatternExtractor
from app.personalization.personalizer import ResponsePersonalizer, detect_domain
from app.personalization.profile_manager import ProfileManager
from app.personalization.schemas import CandidateKnowledge, CandidateObservation, ObservationPatchRequest, ProfileFeedbackRequest
from app.research.webpage_reader import WebpageReader
from app.schemas.settings import EffectiveResearchSettings
from app.services.ollama_service import OllamaConnectionError


class _MockOllamaForExtraction:
    """Mock OllamaService returning deterministic JSON extractions or simulating outages."""

    def __init__(self, *, offline: bool = False, response_payload: dict[str, Any] | None = None) -> None:
        self.offline = offline
        self.response_payload = response_payload or {"observations": [], "personal_knowledge": []}
        self.calls: list[dict[str, Any]] = []

    async def ping(self) -> bool:
        return not self.offline

    async def chat_step(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        timeout_override: float | None = None,
    ) -> dict[str, Any]:
        self.calls.append({"messages": messages, "model": model, "temperature": temperature})
        if self.offline:
            raise OllamaConnectionError("Mock Ollama is offline")
        return {
            "model": model or "qwen2.5:7b",
            "message": {
                "role": "assistant",
                "content": json.dumps(self.response_payload),
            },
        }


class _MockOllamaForOrchestrator:
    """Mock OllamaService capturing system prompts injected by ResponsePersonalizer."""

    def __init__(self) -> None:
        self.captured_messages: list[list[dict[str, Any]]] = []

    def resolve_model(self, model: str | None) -> str:
        return model or "qwen2.5:7b"

    async def ensure_model_available(self, model_name: str) -> str:
        return model_name

    async def chat_step(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        timeout_override: float | None = None,
    ) -> dict[str, Any]:
        self.captured_messages.append(messages)
        return {
            "model": model or "qwen2.5:7b",
            "message": {
                "role": "assistant",
                "content": "Here is the structured why-first answer grounded in your preferences.",
            },
        }


class _FailingPersonalizer:
    async def build_guidance(self, user_query: str) -> Any:
        raise RuntimeError("Simulated PCI retrieval outage")


class PersonalCognitiveIntelligenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_time_seeding_and_persistence_across_restarts(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_path = Path(tmpdir) / "pci_seed.db"
            db1 = DatabaseManager(db_path)
            await db1.initialize()
            try:
                pm1 = ProfileManager(db1)
                seeded_first = await pm1.ensure_seeded()
                self.assertTrue(seeded_first)

                seeded_again = await pm1.ensure_seeded()
                self.assertFalse(seeded_again)

                obs_list = await pm1.list_observations()
                self.assertEqual(len(obs_list), 8)
                slugs = {o.slug for o in obs_list}
                self.assertIn("why_first_reasoning", slugs)
                self.assertIn("constructive_challenge_preference", slugs)
                self.assertTrue(all(o.status == "seeded_hypothesis" for o in obs_list))

                # Reject one observation and confirm another
                target_reject = next(o for o in obs_list if o.slug == "simplicity_preference")
                target_confirm = next(o for o in obs_list if o.slug == "why_first_reasoning")
                await pm1.patch_observation(
                    target_reject.id,
                    ObservationPatchRequest(action="reject", comment="Not needed"),
                )
                await pm1.patch_observation(
                    target_confirm.id,
                    ObservationPatchRequest(action="confirm", comment="Spot on"),
                )
            finally:
                await db1.close()

            # Reopen DB to simulate FastAPI restart; initial_profile must NOT overwrite edits
            db2 = DatabaseManager(db_path)
            await db2.initialize()
            try:
                pm2 = ProfileManager(db2)
                self.assertFalse(await pm2.ensure_seeded())
                obs_after = {o.slug: o for o in await pm2.list_observations()}
                self.assertEqual(obs_after["simplicity_preference"].status, "rejected")
                self.assertEqual(obs_after["why_first_reasoning"].status, "user_confirmed")
                history = await pm2.get_history()
                self.assertGreaterEqual(len(history), 3)
            finally:
                await db2.close()

    async def test_bias_classification_distinguishes_preferences_and_hedges_wording(self) -> None:
        classifier = BiasClassificationEngine()

        pref_candidate = CandidateObservation(
            slug="prefers_short_examples",
            category="cognitive_bias",  # Misclassified by LLM!
            label="Prefers concise practical examples",
            description="User always exhibits preference for practical examples.",
            domains=["technology"],
        )
        classified_pref = classifier.classify_candidate(pref_candidate)
        self.assertEqual(classified_pref.category, "learning_preference")

        bias_candidate = CandidateObservation(
            slug="confirmation_bias_in_news",
            category="cognitive_bias",
            label="Confirmation bias toward optimistic forecasts",
            description="User diagnosed with confirmation bias on market headlines.",
            domains=["finance"],
        )
        classified_bias = classifier.classify_candidate(bias_candidate)
        self.assertEqual(classified_bias.category, "cognitive_bias")
        self.assertNotIn("diagnosed with", classified_bias.description.lower())

    async def test_single_turn_never_confirms_and_multi_conversation_promotes_and_contradicts(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db = DatabaseManager(Path(tmpdir) / "pci_rules.db")
            await db.initialize()
            try:
                pm = ProfileManager(db)
                await pm.ensure_seeded()
                repo = ConversationRepository(db)
                c1 = (await repo.create_conversation(title="Chat 1"))["id"]
                c2 = (await repo.create_conversation(title="Chat 2"))["id"]

                # Single interaction -> strictly tentative
                cand = CandidateObservation(
                    slug="anchoring_on_first_price",
                    category="decision_bias",
                    label="Anchoring on initial price figures",
                    description="Anchored on first valuation estimate.",
                    domains=["finance"],
                    signal_type="supporting",
                    excerpt="Since it started at 500, 480 must be cheap.",
                    rationale="Anchored to initial reference point.",
                )
                r1 = await pm.apply_validated_observation(
                    cand, conversation_id=c1, message_id=None, domain="finance"
                )
                self.assertTrue(r1["applied"])
                self.assertEqual(r1["status"], "tentative")
                self.assertLessEqual(r1["confidence"], 0.35)

                # Repeating inside the SAME conversation must NOT promote to repeated
                r1_same = await pm.apply_validated_observation(
                    cand, conversation_id=c1, message_id=None, domain="finance"
                )
                self.assertEqual(r1_same["status"], "tentative")

                # Supporting signal in a SECOND independent conversation -> bias needs >=3 evidence & >=2 convs
                r2 = await pm.apply_validated_observation(
                    cand, conversation_id=c2, message_id=None, domain="finance"
                )
                self.assertEqual(r2["status"], "repeated")

                # Now add contradicting evidence -> confidence attenuates & repeated downgrades when contradictions match support
                contra = cand.model_copy(
                    update={
                        "signal_type": "contradicting",
                        "excerpt": "Compared against multiple historical benchmarks.",
                        "rationale": "Evaluated multiple independent valuations.",
                    }
                )
                await pm.apply_validated_observation(
                    contra, conversation_id=c2, message_id=None, domain="finance"
                )
                await pm.apply_validated_observation(
                    contra, conversation_id=c1, message_id=None, domain="finance"
                )
                r_contra = await pm.apply_validated_observation(
                    contra, conversation_id=c2, message_id=None, domain="finance"
                )
                self.assertEqual(r_contra["status"], "tentative")

                # Verify rejected observations cannot be re-added
                obs = next(o for o in await pm.list_observations() if o.slug == "anchoring_on_first_price")
                self.assertEqual(obs.contradiction_count, 3)
                await pm.patch_observation(obs.id, ObservationPatchRequest(action="reject"))
                r_after_reject = await pm.apply_validated_observation(
                    cand, conversation_id=c2, message_id=None, domain="finance"
                )
                self.assertFalse(r_after_reject["applied"])

                # Verify user_confirmed stays user_confirmed even after contradiction
                why_obs = next(o for o in await pm.list_observations() if o.slug == "why_first_reasoning")
                await pm.patch_observation(why_obs.id, ObservationPatchRequest(action="confirm"))
                contra_why = CandidateObservation(
                    slug="why_first_reasoning",
                    category="reasoning_pattern",
                    label=why_obs.label,
                    description=why_obs.description,
                    domains=["technology"],
                    signal_type="contradicting",
                    excerpt="Just give me the final command.",
                    rationale="Asked for quick fix only.",
                )
                r_why = await pm.apply_validated_observation(
                    contra_why, conversation_id=c1, message_id=None, domain="technology"
                )
                self.assertEqual(r_why["status"], "user_confirmed")
            finally:
                await db.close()

    async def test_three_layer_memory_domain_personalization_and_feedback(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db = DatabaseManager(Path(tmpdir) / "pci_memory.db")
            await db.initialize()
            try:
                pm = ProfileManager(db)
                await pm.ensure_seeded()
                repo = ConversationRepository(db)
                mm = MemoryManager(db, repo)
                personalizer = ResponsePersonalizer(pm, mm)

                c1 = (await repo.create_conversation(title="C1"))["id"]
                c2 = (await repo.create_conversation(title="C2"))["id"]
                await repo.append_user_message(c1, "Secret finance question in C1")
                await repo.append_user_message(c2, "Secret health question in C2")

                # Layer 1 isolation check
                h1 = await mm.get_conversation_memory(c1)
                h2 = await mm.get_conversation_memory(c2)
                self.assertEqual(len(h1), 1)
                self.assertIn("finance", h1[0]["content"])
                self.assertNotIn("health", h1[0]["content"])
                self.assertEqual(len(h2), 1)

                # Layer 2 personal knowledge domain filtering
                await pm.upsert_personal_knowledge(
                    CandidateKnowledge(
                        key="india_equity_focus",
                        domain="finance",
                        title="Indian Equities Focus",
                        content="Tracks Nifty 50 and RBI policy announcements closely.",
                    ),
                    source_type="user_explicit",
                )
                await pm.upsert_personal_knowledge(
                    CandidateKnowledge(
                        key="python_fastapi_stack",
                        domain="technology",
                        title="Backend Stack",
                        content="Uses Python + FastAPI + SQLite.",
                    ),
                    source_type="user_explicit",
                )

                # Domain routing + prompt shaping
                self.assertEqual(detect_domain("How does RBI repo rate affect Nifty 50 stocks?"), "finance")
                guidance = await personalizer.build_guidance("How does RBI repo rate affect Nifty 50 stocks?")
                self.assertEqual(guidance.domain, "finance")
                self.assertIn("india_equity_focus", guidance.used_knowledge_keys)
                self.assertNotIn("python_fastapi_stack", guidance.used_knowledge_keys)
                self.assertIn("respectfully challenge incorrect assumptions", guidance.prompt_addendum.lower())
                self.assertIn("never let it weaken", guidance.prompt_addendum.lower())

                # Feedback updates preferred_depth immediately
                fb_res = await pm.record_feedback(
                    ProfileFeedbackRequest(feedback_type="too_detailed", conversation_id=c1)
                )
                self.assertEqual(fb_res["preferred_depth"], "concise")
                guidance_after = await personalizer.build_guidance("Explain SQLite WAL mode")
                self.assertEqual(guidance_after.preferred_depth, "concise")
                self.assertIn("concise", guidance_after.prompt_addendum.lower())
            finally:
                await db.close()

    async def test_learning_manager_survives_ollama_outage_and_restarts_without_reanalysis(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_path = Path(tmpdir) / "pci_learning.db"
            db1 = DatabaseManager(db_path)
            await db1.initialize()
            try:
                repo = ConversationRepository(db1)
                cid = (await repo.create_conversation(title="Learning Turn"))["id"]
                u_msg, _, _ = await repo.append_user_message(
                    cid, "Why does SQLite WAL prevent reader-writer blocking? Walk me through the internals first."
                )
                a_msg = await repo.append_assistant_message(
                    cid, content="WAL appends frames to a separate write-ahead log...", status="completed"
                )

                pm1 = ProfileManager(db1)
                await pm1.ensure_seeded()
                offline_ollama = _MockOllamaForExtraction(offline=True)
                lm1 = LearningManager(db1, pm1, PatternExtractor(offline_ollama))

                job1 = await lm1.enqueue_turn(
                    conversation_id=cid,
                    user_message_id=u_msg["id"],
                    assistant_message_id=a_msg["id"],
                    domain="technology",
                )
                self.assertIsNotNone(job1)
                # Duplicate enqueue for same assistant_message_id must skip cleanly
                self.assertIsNone(
                    await lm1.enqueue_turn(
                        conversation_id=cid,
                        user_message_id=u_msg["id"],
                        assistant_message_id=a_msg["id"],
                        domain="technology",
                    )
                )

                # While Ollama is offline, job defers cleanly without losing pending work
                stats_offline = await lm1.process_pending_jobs(limit=5)
                self.assertEqual(stats_offline["deferred"], 1)
                status_mid = await lm1.get_status(ollama_available=False)
                self.assertEqual(status_mid.pending_count, 1)

                # Simulate crash with stuck 'processing' and clear next_retry_at
                async with db1.session() as s:
                    row = await s.get(ProfileUpdateJobORM, job1)
                    assert row is not None
                    row.status = "processing"
                    row.next_retry_at = utc_now()
            finally:
                await db1.close()

            # Reopen DB with Ollama back online -> start() recovers stuck job and processes it
            db2 = DatabaseManager(db_path)
            await db2.initialize()
            try:
                pm2 = ProfileManager(db2)
                online_ollama = _MockOllamaForExtraction(
                    offline=False,
                    response_payload={
                        "observations": [
                            {
                                "slug": "why_first_reasoning",
                                "category": "reasoning_pattern",
                                "label": "Why-first reasoning preference",
                                "description": "Asks how internals work first.",
                                "domains": ["technology"],
                                "signal_type": "supporting",
                                "excerpt": "Walk me through the internals first.",
                                "rationale": "Explicitly asked for internal mechanism.",
                            }
                        ],
                        "personal_knowledge": [
                            {
                                "key": "sqlite_interest",
                                "domain": "technology",
                                "title": "SQLite Internals Focus",
                                "content": "Interested in SQLite WAL concurrency mechanics.",
                            }
                        ],
                    },
                )
                lm2 = LearningManager(db2, pm2, PatternExtractor(online_ollama))
                recovered = await lm2._recover_interrupted_jobs()
                self.assertEqual(recovered, 1)
                stats_online = await lm2.process_pending_jobs(limit=5)
                self.assertEqual(stats_online["completed"], 1)

                obs = next(o for o in await pm2.list_observations() if o.slug == "why_first_reasoning")
                self.assertGreaterEqual(obs.evidence_count, 2)
                prof = await pm2.get_profile()
                self.assertTrue(any(k.key == "sqlite_interest" for k in prof.personal_knowledge))
            finally:
                await db2.close()

    async def test_orchestrator_injects_personalization_and_resists_pci_failure(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db = DatabaseManager(Path(tmpdir) / "pci_orch.db")
            await db.initialize()
            try:
                repo = ConversationRepository(db)
                sm = SessionContextManager(repository=repo)
                pm = ProfileManager(db)
                await pm.ensure_seeded()
                mm = MemoryManager(db, repo)
                personalizer = ResponsePersonalizer(pm, mm)
                lm = LearningManager(db, pm, PatternExtractor(_MockOllamaForExtraction()))

                mock_ollama = _MockOllamaForOrchestrator()
                registry = create_default_tool_registry(webpage_reader=WebpageReader())

                async def local_settings() -> EffectiveResearchSettings:
                    return EffectiveResearchSettings(research_mode="local_only", timezone="Asia/Kolkata")

                orch = AgentOrchestrator(
                    ollama_service=mock_ollama,  # type: ignore[arg-type]
                    tool_registry=registry,
                    tool_executor=ToolExecutor(registry=registry),
                    session_manager=sm,
                    enable_grounding_review=False,
                    settings_loader=local_settings,
                    personalizer=personalizer,
                    learning_manager=lm,
                )

                events = [
                    ev
                    async for ev in orch.run_stream(
                        AgentChatRequest(
                            conversation_id="pci-test-conv-1",
                            message="Explain how FastAPI dependency injection works internally.",
                        )
                    )
                ]
                done_ev = next(e for e in events if e.get("type") == "done")
                self.assertTrue(done_ev.get("message_id"))
                # System prompt passed to Qwen must contain PCI instructions
                sys_msg = mock_ollama.captured_messages[0][0]["content"]
                self.assertIn("PERSONAL COGNITIVE INTELLIGENCE", sys_msg)

                # Turn must have enqueued one background learning job
                lstat = await lm.get_status()
                self.assertEqual(lstat.pending_count, 1)

                # Now simulate failing personalizer -> chat MUST still succeed!
                orch_resilient = AgentOrchestrator(
                    ollama_service=mock_ollama,  # type: ignore[arg-type]
                    tool_registry=registry,
                    tool_executor=ToolExecutor(registry=registry),
                    session_manager=sm,
                    enable_grounding_review=False,
                    settings_loader=local_settings,
                    personalizer=_FailingPersonalizer(),  # type: ignore[arg-type]
                    learning_manager=lm,
                )
                events2 = [
                    ev
                    async for ev in orch_resilient.run_stream(
                        AgentChatRequest(
                            conversation_id="pci-test-conv-2",
                            message="What is Python asyncio?",
                        )
                    )
                ]
                self.assertTrue(any(e.get("type") == "done" for e in events2))
            finally:
                await db.close()

    def test_profile_rest_endpoints_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            prev_env = {k: os.environ.get(k) for k in ("DATABASE_PATH", "LOG_DIR", "BROWSER_ENABLED")}
            os.environ["DATABASE_PATH"] = str(Path(tmpdir) / "pci_rest.db")
            os.environ["LOG_DIR"] = str(Path(tmpdir) / "logs")
            os.environ["BROWSER_ENABLED"] = "false"
            get_settings.cache_clear()
            _cached_database_manager.cache_clear()
            _cached_session_manager.cache_clear()
            _cached_learning_manager.cache_clear()

            try:
                app = create_app()
                with TestClient(app) as client:
                    prof = client.get("/api/profile")
                    self.assertEqual(prof.status_code, 200)
                    pd = prof.json()
                    self.assertTrue(pd["initial_seeded"])
                    self.assertEqual(pd["version"], 1)

                    obs_resp = client.get("/api/profile/observations")
                    self.assertEqual(obs_resp.status_code, 200)
                    obs_items = obs_resp.json()
                    self.assertEqual(len(obs_items), 8)

                    first_id = obs_items[0]["id"]
                    patch_resp = client.patch(
                        f"/api/profile/observations/{first_id}",
                        json={"action": "correct", "description": "Prefers concise why-first architecture notes."},
                    )
                    self.assertEqual(patch_resp.status_code, 200)
                    self.assertEqual(patch_resp.json()["status"], "user_confirmed")

                    missing_patch = client.patch(
                        "/api/profile/observations/non-existent-id",
                        json={"action": "confirm"},
                    )
                    self.assertEqual(missing_patch.status_code, 404)

                    fb_resp = client.post(
                        "/api/profile/feedback",
                        json={"feedback_type": "too_detailed", "comment": "Keep replies tighter"},
                    )
                    self.assertEqual(fb_resp.status_code, 200)
                    self.assertEqual(fb_resp.json()["preferred_depth"], "concise")

                    hist_resp = client.get("/api/profile/history")
                    self.assertEqual(hist_resp.status_code, 200)
                    self.assertGreaterEqual(len(hist_resp.json()), 3)

                    learn_resp = client.get("/api/profile/learning/status")
                    self.assertEqual(learn_resp.status_code, 200)
                    self.assertTrue(learn_resp.json()["worker_running"])
            finally:
                for key, val in prev_env.items():
                    if val is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = val
                get_settings.cache_clear()
                _cached_database_manager.cache_clear()
                _cached_session_manager.cache_clear()
                _cached_learning_manager.cache_clear()

    async def test_explicit_identity_persists_across_new_conversations_and_restarts(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_path = Path(tmpdir) / "pci_identity.db"

            # Conversation 1: user provides explicit name, location, trading experience, and Python skill
            db1 = DatabaseManager(db_path)
            await db1.initialize()
            try:
                repo1 = ConversationRepository(db1)
                sm1 = SessionContextManager(repository=repo1)
                pm1 = ProfileManager(db1)
                await pm1.ensure_seeded()
                mm1 = MemoryManager(db1, repo1)
                personalizer1 = ResponsePersonalizer(pm1, mm1)
                lm1 = LearningManager(db1, pm1, PatternExtractor(_MockOllamaForExtraction()))
                mock_ollama = _MockOllamaForOrchestrator()
                registry = create_default_tool_registry(webpage_reader=WebpageReader())

                async def local_settings() -> EffectiveResearchSettings:
                    return EffectiveResearchSettings(research_mode="local_only", timezone="Asia/Kolkata")

                orch1 = AgentOrchestrator(
                    ollama_service=mock_ollama,  # type: ignore[arg-type]
                    tool_registry=registry,
                    tool_executor=ToolExecutor(registry=registry),
                    session_manager=sm1,
                    enable_grounding_review=False,
                    settings_loader=local_settings,
                    personalizer=personalizer1,
                    learning_manager=lm1,
                )

                # Turn 1 in Conversation 1
                events_c1 = [
                    ev
                    async for ev in orch1.run_stream(
                        AgentChatRequest(
                            conversation_id="conv-identity-1",
                            message="My name is ABC. I live in India. I have three years of trading experience. I prefer swing trading. I work with Python.",
                        )
                    )
                ]
                self.assertTrue(any(e.get("type") == "done" for e in events_c1))

                # Attempted inferred overwrite MUST NOT replace explicit_user_statement
                overwrite_res = await pm1.upsert_personal_knowledge(
                    CandidateKnowledge(
                        key="user.name",
                        category="identity",
                        domain="general",
                        title="Guessed Name",
                        value="WrongGuess",
                        content="Guessed name WrongGuess",
                        scope="global",
                    ),
                    source_type="inferred",
                )
                self.assertFalse(overwrite_res["updated"])
            finally:
                await db1.close()

            # Simulate full FastAPI + Ollama restart by opening a brand new DatabaseManager on same file
            db2 = DatabaseManager(db_path)
            await db2.initialize()
            try:
                repo2 = ConversationRepository(db2)
                sm2 = SessionContextManager(repository=repo2)
                pm2 = ProfileManager(db2)
                mm2 = MemoryManager(db2, repo2)
                personalizer2 = ResponsePersonalizer(pm2, mm2)
                mock_ollama2 = _MockOllamaForOrchestrator()
                registry2 = create_default_tool_registry(webpage_reader=WebpageReader())

                async def local_settings2() -> EffectiveResearchSettings:
                    return EffectiveResearchSettings(research_mode="local_only", timezone="Asia/Kolkata")

                orch2 = AgentOrchestrator(
                    ollama_service=mock_ollama2,  # type: ignore[arg-type]
                    tool_registry=registry2,
                    tool_executor=ToolExecutor(registry=registry2),
                    session_manager=sm2,
                    enable_grounding_review=False,
                    settings_loader=local_settings2,
                    personalizer=personalizer2,
                )

                # New Conversation 2 asks for name -> Global identity MUST be injected!
                events_c2 = [
                    ev
                    async for ev in orch2.run_stream(
                        AgentChatRequest(
                            conversation_id="conv-identity-2",
                            message="What is my name?",
                        )
                    )
                ]
                self.assertTrue(any(e.get("type") == "done" for e in events_c2))
                sys_prompt_c2 = mock_ollama2.captured_messages[0][0]["content"]
                self.assertIn("user.name", sys_prompt_c2)
                self.assertIn("ABC", sys_prompt_c2)
                self.assertIn("India", sys_prompt_c2)

                # Conversation 3 asks a trading question -> retrieves global identity + trading profile, excludes Python skill
                await orch2.run_stream(
                    AgentChatRequest(
                        conversation_id="conv-trading-3",
                        message="What position sizing helps in swing trading?",
                    )
                ).__aiter__().__anext__()
                guidance_trading = await personalizer2.build_guidance("What position sizing helps in swing trading?")
                self.assertEqual(guidance_trading.domain, "trading")
                self.assertIn("user.name", guidance_trading.global_identity_keys)
                self.assertIn("trading.experience", guidance_trading.used_knowledge_keys)
                self.assertIn("swing_trading", " ".join(guidance_trading.used_knowledge_keys))
                self.assertNotIn("technology.expertise", " ".join(guidance_trading.used_knowledge_keys))
                self.assertNotIn("Python", guidance_trading.prompt_addendum)

                # Explicit correction updates the existing user.name record cleanly
                events_fix = [
                    ev
                    async for ev in orch2.run_stream(
                        AgentChatRequest(
                            conversation_id="conv-identity-4",
                            message="Actually my name is XYZ.",
                        )
                    )
                ]
                self.assertTrue(any(e.get("type") == "done" for e in events_fix))
                prof_after = await pm2.get_profile()
                name_items = [k for k in prof_after.personal_knowledge if k.key == "user.name"]
                self.assertEqual(len(name_items), 1)
                self.assertEqual(name_items[0].value, "XYZ")
                self.assertEqual(name_items[0].source_type, "explicit_user_statement")
                self.assertEqual(name_items[0].scope, "global")
                self.assertEqual(name_items[0].status, "user_confirmed")
            finally:
                await db2.close()

    def test_explicit_fact_extractor_ignores_third_person_and_classifies_experience(self) -> None:
        third_person = extract_explicit_personal_facts(
            "My friend's name is Bob and he lives in France. What if my name is Fake?"
        )
        self.assertEqual(third_person, [])

        facts = extract_explicit_personal_facts(
            "My name is Rohan. I have three years of trading experience. I prefer swing trading. I prefer detailed technical explanations."
        )
        by_key = {f.key: f for f in facts}
        self.assertEqual(by_key["user.name"].category, "identity")
        self.assertEqual(by_key["user.name"].scope, "global")
        self.assertEqual(by_key["trading.experience"].category, "domain_experience")
        self.assertEqual(by_key["trading.experience"].domain, "trading")
        self.assertIn("3 years", by_key["trading.experience"].value)
        pref_keys = [k for k in by_key if k.startswith("trading.preference")]
        self.assertTrue(len(pref_keys) == 1)
        self.assertEqual(by_key[pref_keys[0]].category, "domain_preference")
        comm_keys = [k for k in by_key if k.startswith("communication.pref")]
        self.assertTrue(len(comm_keys) == 1)

        # Verify BiasClassificationEngine never turns trading experience or preference into bias
        classifier = BiasClassificationEngine()
        exp_as_bias = classifier.classify_candidate(
            CandidateObservation(
                slug="trading_experience",
                category="cognitive_bias",
                label="Has 3 years of trading experience",
                description="User has 3 years of trading experience.",
                domains=["trading"],
            )
        )
        self.assertEqual(exp_as_bias.category, "domain_experience")

    def test_manual_knowledge_domain_profiles_and_restart_persistence(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            prev_env = {k: os.environ.get(k) for k in ("DATABASE_PATH", "LOG_DIR", "BROWSER_ENABLED")}
            db_file = str(Path(tmpdir) / "pci_manual.db")
            os.environ["DATABASE_PATH"] = db_file
            os.environ["LOG_DIR"] = str(Path(tmpdir) / "logs")
            os.environ["BROWSER_ENABLED"] = "false"
            get_settings.cache_clear()
            _cached_database_manager.cache_clear()
            _cached_session_manager.cache_clear()
            _cached_learning_manager.cache_clear()

            try:
                app1 = create_app()
                with TestClient(app1) as client1:
                    k_resp = client1.post(
                        "/api/profile/knowledge",
                        json={
                            "category": "domain_expertise",
                            "domain": "trading",
                            "title": "Options Risk",
                            "value": "Defined-risk spreads",
                        },
                    )
                    self.assertEqual(k_resp.status_code, 201)
                    k_id = k_resp.json()["id"]
                    self.assertEqual(k_resp.json()["source_type"], "user_reported")

                    obs_resp = client1.post(
                        "/api/profile/observations",
                        json={
                            "category": "decision_bias",
                            "label": "Possible disposition effect on losing trades",
                            "description": "Self-reported tendency to hold losing trades longer than winners.",
                            "domains": ["trading"],
                            "confirmed": False,
                        },
                    )
                    self.assertEqual(obs_resp.status_code, 201)

                    patch_k = client1.patch(
                        f"/api/profile/knowledge/{k_id}",
                        json={"value": "Defined-risk iron condors"},
                    )
                    self.assertEqual(patch_k.status_code, 200)
                    self.assertIn("iron condors", patch_k.json()["value"])

                    doms = client1.get("/api/profile/domains")
                    self.assertEqual(doms.status_code, 200)
                    trading_dom = next((d for d in doms.json() if d["domain"] == "trading"), None)
                    self.assertIsNotNone(trading_dom)
                    self.assertEqual(len(trading_dom["expertise"]), 1)
                    self.assertEqual(len(trading_dom["potential_biases"]), 1)

                # Restart FastAPI cleanly against same SQLite file -> manual data must survive
                _cached_database_manager.cache_clear()
                _cached_session_manager.cache_clear()
                _cached_learning_manager.cache_clear()
                app2 = create_app()
                with TestClient(app2) as client2:
                    prof2 = client2.get("/api/profile").json()
                    self.assertTrue(
                        any("iron condors" in k["value"] for k in prof2["personal_knowledge"])
                    )
                    del_resp = client2.delete(f"/api/profile/knowledge/{k_id}")
                    self.assertEqual(del_resp.status_code, 200)
            finally:
                for key, val in prev_env.items():
                    if val is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = val
                get_settings.cache_clear()
                _cached_database_manager.cache_clear()
                _cached_session_manager.cache_clear()
                _cached_learning_manager.cache_clear()
