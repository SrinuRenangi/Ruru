"""Part 05 verification tests: Guided Cognitive Discovery, counterevidence, validation, and lifecycle."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.agent.agent_models import AgentChatRequest  # noqa: E402
from app.agent.execution_context import SessionContextManager  # noqa: E402
from app.agent.orchestrator import AgentOrchestrator  # noqa: E402
from app.agent.tool_executor import ToolExecutor  # noqa: E402
from app.agent.tool_registry import create_default_tool_registry  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db.database import DatabaseManager  # noqa: E402
from app.db.models import ConversationORM, utc_now  # noqa: E402
from app.db.repository import ConversationRepository  # noqa: E402
from app.dependencies import _cached_database_manager, _cached_learning_manager  # noqa: E402
from app.main import create_app  # noqa: E402
from app.personalization.bias_classifier import BiasClassificationEngine  # noqa: E402
from app.personalization.discovery_engine import (  # noqa: E402
    GuidedDiscoveryEngine,
    _sanitize_question,
    detect_discovery_intent,
)
from app.personalization.memory_manager import MemoryManager  # noqa: E402
from app.personalization.personalizer import ResponsePersonalizer  # noqa: E402
from app.personalization.profile_manager import ProfileManager  # noqa: E402
from app.personalization.schemas import (  # noqa: E402
    CandidateObservation,
    DiscoveryAnswerRequest,
    DiscoveryStartRequest,
    DiscoveryValidateRequest,
)
from app.research.webpage_reader import WebpageReader  # noqa: E402
from app.schemas.settings import EffectiveResearchSettings  # noqa: E402
from app.services.ollama_service import OllamaService  # noqa: E402


class Part05DiscoveryClassificationAndGuardsTests(unittest.TestCase):
    def test_trigger_detection_avoids_ordinary_informational_queries(self) -> None:
        self.assertIsNone(detect_discovery_intent("What is confirmation bias?"))
        self.assertIsNone(detect_discovery_intent("Explain loss aversion with examples."))
        self.assertIsNone(detect_discovery_intent("Give me latest semiconductor news in India."))

        tr = detect_discovery_intent("Help me identify my cognitive biases in trading.")
        self.assertIsNotNone(tr)
        assert tr is not None
        self.assertEqual(tr.action, "start")
        self.assertEqual(tr.domain, "trading")

        biz = detect_discovery_intent("Help me understand how I approach business decisions.")
        self.assertIsNotNone(biz)
        assert biz is not None
        self.assertEqual(biz.action, "start")
        self.assertEqual(biz.domain, "business")

        ctrl = detect_discovery_intent("Pause discovery", has_active_session=True)
        self.assertIsNotNone(ctrl)
        assert ctrl is not None
        self.assertEqual(ctrl.action, "control_pause")

    def test_leading_and_bias_revealing_questions_are_sanitized(self) -> None:
        self.assertIsNone(
            _sanitize_question("Do you suffer from confirmation bias or loss aversion?")
        )
        self.assertIsNone(
            _sanitize_question("Wouldn't you agree that sunk cost affects your trades?")
        )
        self.assertIsNotNone(
            _sanitize_question(
                "Suppose new data contradicts your trading thesis before target hit—what criteria decide your next move?"
            )
        )

    def test_non_bias_classification_guards_risk_roi_persistence_and_updating(self) -> None:
        clf = BiasClassificationEngine()

        rm = clf.classify_candidate(
            CandidateObservation(
                slug="possible_loss_aversion",
                category="decision_bias",
                label="Uses Stop-Losses",
                description="Uses strict stop-losses and position sizing for risk management.",
                domains=["trading"],
                excerpt="I always cap risk with a stop-loss and fixed position sizing.",
                rationale="Risk management discipline.",
            )
        )
        self.assertEqual(rm.category, "reasoning_pattern")
        self.assertNotIn("loss_aversion", rm.slug)

        roi = clf.classify_candidate(
            CandidateObservation(
                slug="greed_overconfidence",
                category="cognitive_bias",
                label="Focuses on ROI",
                description="Prioritizes ROI and realistic expected value.",
                domains=["business"],
                excerpt="I prioritize ROI and unit economics before committing capital.",
                rationale="ROI prioritization.",
            )
        )
        self.assertEqual(roi.category, "personal_value")

        persist = clf.classify_candidate(
            CandidateObservation(
                slug="sunk_cost_persistence",
                category="decision_bias",
                label="Dedicated Effort",
                description="Committed to long-term debugging.",
                domains=["software_engineering"],
                excerpt="I am persistent and determined on tough engineering bugs.",
                rationale="High commitment without sunk-cost distortion.",
            )
        )
        self.assertEqual(persist.category, "behavioral_pattern")

        mind_change = clf.classify_candidate(
            CandidateObservation(
                slug="confirmation_bias_test",
                category="cognitive_bias",
                label="Revises Views",
                description="Changed my mind after reviewing contrary evidence.",
                domains=["business"],
                excerpt="I changed my mind and walked away when metrics contradicted me.",
                rationale="Evidence updating.",
            )
        )
        self.assertEqual(mind_change.category, "reasoning_pattern")


class Part05DiscoveryLifecycleAdaptiveAndEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self._tmp.name) / "part05_disc.db"
        self.db = DatabaseManager(self.db_path)
        asyncio.run(self.db.initialize())
        self.pm = ProfileManager(self.db)
        asyncio.run(self.pm.ensure_seeded())
        self.mm = MemoryManager(self.db)

    def tearDown(self) -> None:
        asyncio.run(self.db.close())
        self._tmp.cleanup()

    def test_adaptive_counterprobe_tentative_status_counterevidence_and_restart_recovery(self) -> None:
        # Scripted model outputs simulating adaptive follow-up + counterprobe + reasoning extraction
        turn_calls = {"count": 0}

        async def scripted_chat_step(*, messages, **kwargs):
            turn_calls["count"] += 1
            sys_txt = messages[0]["content"]
            if "Generate ONE concise, realistic, non-leading scenario" in sys_txt:
                if "counterexample" in sys_txt:
                    return {
                        "message": {
                            "content": json.dumps(
                                {
                                    "question_type": "counterexample",
                                    "target_hypothesis_slug": "possible_sunk_cost_pull",
                                    "question_text": (
                                        "Think of a past situation where strong counterevidence showed an investment wasn't working—"
                                        "did you stay in or exit early, and what settled it?"
                                    ),
                                }
                            )
                        }
                    }
                return {
                    "message": {
                        "content": json.dumps(
                            {
                                "question_type": "scenario",
                                "target_hypothesis_slug": "open_exploration",
                                "question_text": (
                                    "Imagine a trade is down below entry and new earnings news weakens your original premise. "
                                    "What factors govern your decision to exit or stay?"
                                ),
                            }
                        )
                    }
                }
            # Answer analysis
            user_txt = messages[1]["content"].lower()
            if "already spent so much" in user_txt:
                return {
                    "message": {
                        "content": json.dumps(
                            {
                                "reasoning_summary": "Weighted prior effort heavily when deciding whether to exit.",
                                "alternatives_considered": ["immediate stop"],
                                "evidence_type_found": "supporting",
                                "alternative_interpretations": ["Belief fundamentals may recover"],
                                "candidates": [
                                    {
                                        "slug": "possible_sunk_cost_pull",
                                        "category": "decision_bias",
                                        "label": "Possible Sunk-Cost Attachment",
                                        "description": "Possible tendency to weigh past sunk effort when deciding to exit.",
                                        "domains": ["trading"],
                                        "signal_type": "supporting",
                                        "excerpt": "I already spent so much researching and refuse to cut now.",
                                        "rationale": "Explicitly anchored exit decision on prior effort spent.",
                                    }
                                ],
                            }
                        )
                    }
                }
            return {
                "message": {
                    "content": json.dumps(
                        {
                            "reasoning_summary": "Exited promptly when metrics contradicted thesis.",
                            "alternatives_considered": ["exit", "reduce size"],
                            "evidence_type_found": "contradicting",
                            "alternative_interpretations": ["Adaptive thesis invalidation"],
                            "candidates": [
                                {
                                    "slug": "possible_sunk_cost_pull",
                                    "category": "decision_bias",
                                    "label": "Possible Sunk-Cost Attachment",
                                    "description": "Counterexample showing disciplined exit on opposing data.",
                                    "domains": ["trading"],
                                    "signal_type": "contradicting",
                                    "excerpt": "Last month I changed my mind immediately and exited when data contradicted me.",
                                    "rationale": "Demonstrated flexible exit rather than sunk-cost hold.",
                                }
                            ],
                        }
                    )
                }
            }

        mock_ollama = MagicMock(spec=OllamaService)
        mock_ollama.chat_step = AsyncMock(side_effect=scripted_chat_step)

        async def run() -> None:
            now = utc_now()
            conv_id = "99999999-9999-4999-8999-999999999001"
            async with self.db.session() as session:
                session.add(
                    ConversationORM(
                        id=conv_id,
                        title="Trading Cognitive Discovery",
                        created_at=now,
                        updated_at=now,
                        last_message_at=now,
                    )
                )

            engine = GuidedDiscoveryEngine(self.db, self.pm, self.mm, mock_ollama)
            started = await engine.start_session(
                DiscoveryStartRequest(
                    domain="trading",
                    focus_area="Trading exit & risk patterns",
                    conversation_id=conv_id,
                    target_questions=2,
                )
            )
            self.assertEqual(started.status, "active")
            self.assertEqual(started.asked_questions, 1)

            # Turn 1: answer triggers tentative hypothesis AND adapts Turn 2 into a counterevidence probe!
            after_1 = await engine.submit_answer(
                started.id,
                DiscoveryAnswerRequest(
                    answer="I already spent so much researching and refuse to cut now."
                ),
            )
            assert after_1 is not None
            self.assertEqual(after_1.status, "active")
            self.assertEqual(after_1.asked_questions, 2)
            self.assertEqual(after_1.turns[1].question_type, "counterexample")

            # Candidate observation stays strictly tentative (never promoted silently inside discovery)
            obs_list = await self.pm.list_observations(domain="trading", include_rejected=False)
            sunk_obs = next(o for o in obs_list if o.slug == "possible_sunk_cost_pull")
            self.assertEqual(sunk_obs.status, "tentative")

            # Pause & simulate DB restart -> session must survive cleanly and resume!
            paused = await engine.control_session(started.id, "pause")
            assert paused is not None
            self.assertEqual(paused.status, "paused")
            await self.db.close()

            db2 = DatabaseManager(self.db_path)
            await db2.initialize()
            try:
                pm2 = ProfileManager(db2)
                mm2 = MemoryManager(db2)
                engine2 = GuidedDiscoveryEngine(db2, pm2, mm2, mock_ollama)
                resumed = await engine2.control_session(started.id, "resume")
                assert resumed is not None
                self.assertEqual(resumed.status, "active")

                # Turn 2 counterexample answer records contradicting evidence & completes summary
                completed = await engine2.submit_answer(
                    started.id,
                    DiscoveryAnswerRequest(
                        answer="Last month I changed my mind immediately and exited when data contradicted me."
                    ),
                )
                assert completed is not None
                self.assertEqual(completed.status, "completed")
                self.assertGreaterEqual(len(completed.summary.contradictory_examples), 1)
                self.assertGreaterEqual(len(completed.summary.supporting_examples), 1)

                # Reject observation -> must NOT be injected as active profile trait
                rejected_obs = await engine2.validate_observation(
                    started.id,
                    DiscoveryValidateRequest(
                        observation_id=sunk_obs.id,
                        action="reject",
                        domain="trading",
                        context_note="That scenario was atypical; I normally cut quickly.",
                    ),
                )
                assert rejected_obs is not None
                self.assertEqual(rejected_obs.status, "rejected")

                pers2 = ResponsePersonalizer(pm2, mm2)
                guidance = await pers2.build_guidance("How should I size a trading stop-loss?")
                self.assertNotIn("possible_sunk_cost_pull", guidance.applied_observation_slugs)
            finally:
                await db2.close()

        asyncio.run(run())

    def test_orchestrator_conversational_discovery_and_normal_chat_isolation(self) -> None:
        mock_ollama = MagicMock(spec=OllamaService)
        mock_ollama.resolve_model = MagicMock(return_value="qwen2.5:7b")
        mock_ollama.chat_step = AsyncMock(
            return_value={
                "message": {"content": "Normal factual response without starting discovery."}
            }
        )

        async def run() -> None:
            repo = ConversationRepository(self.db)
            sm = SessionContextManager(repository=repo)
            pers = ResponsePersonalizer(self.pm, self.mm)
            disc_engine = GuidedDiscoveryEngine(self.db, self.pm, self.mm, mock_ollama)
            reg = create_default_tool_registry(webpage_reader=WebpageReader())

            async def local_settings() -> EffectiveResearchSettings:
                return EffectiveResearchSettings(research_mode="local_only", timezone="Asia/Kolkata")

            orch = AgentOrchestrator(
                ollama_service=mock_ollama,  # type: ignore[arg-type]
                tool_registry=reg,
                tool_executor=ToolExecutor(registry=reg),
                session_manager=sm,
                enable_grounding_review=False,
                settings_loader=local_settings,
                personalizer=pers,
                discovery_engine=disc_engine,
            )

            # 1. Informational question must NOT start discovery
            info_conv = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaa001"
            info_events = [
                e
                async for e in orch.run_stream(
                    AgentChatRequest(
                        conversation_id=info_conv,
                        message="What is confirmation bias?",
                    )
                )
            ]
            self.assertTrue(any(e.get("type") == "done" for e in info_events))
            self.assertEqual(await disc_engine.list_sessions(conversation_id=info_conv), [])

            # 2. Explicit discovery trigger starts session conversationally, accepts answer, then cancels cleanly
            disc_conv = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbb002"
            start_events = [
                e
                async for e in orch.run_stream(
                    AgentChatRequest(
                        conversation_id=disc_conv,
                        message="Ask me questions to understand how I think about software engineering decisions.",
                    )
                )
            ]
            self.assertTrue(any(e.get("type") == "done" for e in start_events))
            sessions = await disc_engine.list_sessions(conversation_id=disc_conv)
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0].status, "active")

            # Answer in natural language inside chat -> advances turn 1 -> question 2
            ans_events = [
                e
                async for e in orch.run_stream(
                    AgentChatRequest(
                        conversation_id=disc_conv,
                        message="I weigh simplicity and maintainability first, and I switch patterns if benchmarks show a bottleneck.",
                    )
                )
            ]
            self.assertTrue(any(e.get("type") == "done" for e in ans_events))
            refreshed = await disc_engine.get_session(sessions[0].id)
            assert refreshed is not None
            self.assertEqual(refreshed.asked_questions, 2)

            # Cancel via chat -> terminates cleanly without forcing more questions
            cancel_events = [
                e
                async for e in orch.run_stream(
                    AgentChatRequest(
                        conversation_id=disc_conv,
                        message="Cancel cognitive discovery",
                    )
                )
            ]
            self.assertTrue(any(e.get("type") == "done" for e in cancel_events))
            cancelled = await disc_engine.get_session(sessions[0].id)
            assert cancelled is not None
            self.assertEqual(cancelled.status, "cancelled")

        asyncio.run(run())


class Part05DiscoveryEndpointsAndLiveTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self._tmp.name) / "api_part05.db"
        self._prev_db = os.environ.get("DATABASE_PATH")
        self._prev_br = os.environ.get("BROWSER_ENABLED")
        os.environ["DATABASE_PATH"] = str(self.db_path)
        os.environ["BROWSER_ENABLED"] = "false"
        _cached_database_manager.cache_clear()
        _cached_learning_manager.cache_clear()
        get_settings.cache_clear()
        self.app = create_app()

    def tearDown(self) -> None:
        for k, prev in (("DATABASE_PATH", self._prev_db), ("BROWSER_ENABLED", self._prev_br)):
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
        get_settings.cache_clear()
        _cached_database_manager.cache_clear()
        _cached_learning_manager.cache_clear()
        self._tmp.cleanup()

    def test_discovery_rest_endpoints_lifecycle(self) -> None:
        with TestClient(self.app) as client:
            start_res = client.post(
                "/api/profile/discovery/sessions",
                json={"domain": "business", "target_questions": 2},
            )
            self.assertEqual(start_res.status_code, 201)
            sess = start_res.json()
            sid = sess["id"]
            self.assertEqual(sess["status"], "active")
            self.assertTrue(bool(sess["current_question"]))

            ans_res = client.post(
                f"/api/profile/discovery/sessions/{sid}/answer",
                json={"answer": "I prioritize ROI and unit economics before launching any feature."},
            )
            self.assertEqual(ans_res.status_code, 200)
            self.assertEqual(ans_res.json()["asked_questions"], 2)

            comp_res = client.post(
                f"/api/profile/discovery/sessions/{sid}/control",
                json={"action": "complete"},
            )
            self.assertEqual(comp_res.status_code, 200)
            completed = comp_res.json()
            self.assertEqual(completed["status"], "completed")
            cands = completed["summary"]["candidate_observations"]
            self.assertGreaterEqual(len(cands), 1)

            val_res = client.post(
                f"/api/profile/discovery/sessions/{sid}/validate",
                json={
                    "observation_id": cands[0]["id"],
                    "action": "confirm",
                    "domain": "business",
                    "context_note": "Verified accurate for my product decisions.",
                },
            )
            self.assertEqual(val_res.status_code, 200)
            self.assertEqual(val_res.json()["status"], "user_confirmed")

    @unittest.skipUnless(
        os.environ.get("RUN_LIVE_TESTS") == "1",
        "Set RUN_LIVE_TESTS=1 to run live Ollama Qwen discovery verification.",
    )
    def test_live_ollama_qwen_discovery_turn(self) -> None:
        s = get_settings()
        ollama = OllamaService(
            base_url=s.normalized_ollama_url,
            default_model=s.ollama_model,
            timeout=s.ollama_request_timeout,
        )
        db = DatabaseManager(self.db_path)

        async def run() -> None:
            await db.initialize()
            try:
                pm = ProfileManager(db)
                mm = MemoryManager(db)
                engine = GuidedDiscoveryEngine(db, pm, mm, ollama)
                started = await engine.start_session(
                    DiscoveryStartRequest(domain="trading", target_questions=2)
                )
                self.assertEqual(started.status, "active")
                self.assertIsNotNone(started.current_question)
                assert started.current_question is not None
                self.assertGreater(len(started.current_question), 25)

                ans = await engine.submit_answer(
                    started.id,
                    DiscoveryAnswerRequest(
                        answer="I set a clear stop-loss beforehand and exit if support breaks, though I sometimes hesitate when volume is thin."
                    ),
                )
                assert ans is not None
                self.assertEqual(ans.asked_questions, 2)
                self.assertIsNotNone(ans.current_question)
            finally:
                await db.close()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
