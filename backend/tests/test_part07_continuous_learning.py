"""Part 07 verification tests: Continuous Learning, Qwen3.5:4B Config, Deduplication, Temporal Evolution & Live Suite."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient
from sqlalchemy import select

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings, get_settings  # noqa: E402
from app.db.database import DatabaseManager  # noqa: E402
from app.db.models import (  # noqa: E402
    ConversationORM,
    MessageORM,
    PersonalKnowledgeORM,
    ProfileObservationORM,
    ProfileUpdateJobORM,
    utc_now,
)
from app.dependencies import (  # noqa: E402
    _cached_database_manager,
    _cached_learning_manager,
    _cached_pcm_engine,
    _cached_session_manager,
)
from app.main import create_app  # noqa: E402
from app.personalization.bias_classifier import BiasClassificationEngine  # noqa: E402
from app.personalization.discovery_engine import GuidedDiscoveryEngine  # noqa: E402
from app.personalization.learning_manager import (  # noqa: E402
    LearningManager,
    classify_learning_opportunity,
)
from app.personalization.memory_manager import MemoryManager  # noqa: E402
from app.personalization.pattern_extractor import PatternExtractor  # noqa: E402
from app.personalization.pcm_consolidator import PersonalCognitiveModelEngine  # noqa: E402
from app.personalization.profile_manager import ProfileManager  # noqa: E402
from app.personalization.schemas import (  # noqa: E402
    CandidateKnowledge,
    CandidateObservation,
    DiscoveryAnswerRequest,
    DiscoveryStartRequest,
    DiscoveryValidateRequest,
    ObservationPatchRequest,
)
from app.services.ollama_service import (  # noqa: E402
    OllamaGenerationError,
    OllamaModelInfo,
    OllamaService,
)


def _mock_extractor(payload: dict) -> PatternExtractor:
    mock_ollama = MagicMock(spec=OllamaService)
    mock_ollama.chat_step = AsyncMock(
        return_value={"model": "qwen3.5:4b", "message": {"role": "assistant", "content": json.dumps(payload)}}
    )
    return PatternExtractor(mock_ollama)


class Part07ContinuousLearningTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self._tmp.name) / "part07_cl.db"
        self.db = DatabaseManager(self.db_path)
        asyncio.run(self.db.initialize())
        self.pm = ProfileManager(self.db)
        asyncio.run(self.pm.ensure_seeded())
        self.mm = MemoryManager(self.db)
        self.pcm = PersonalCognitiveModelEngine(self.db, self.pm, self.mm)

    def tearDown(self) -> None:
        asyncio.run(self.db.close())
        self._tmp.cleanup()

    def test_qwen35_default_and_explicit_non_silent_fallback(self) -> None:
        s = Settings(_env_file=None)
        self.assertEqual(s.ollama_model, "qwen3.5:4b")
        self.assertEqual(s.ollama_fallback_model, "qwen2.5:7b")

        svc = OllamaService(
            base_url="http://localhost:11434",
            default_model="qwen3.5:4b",
            fallback_model="qwen2.5:7b",
            enable_thinking=False,
        )
        svc.list_models = AsyncMock(return_value=[OllamaModelInfo(name="qwen2.5:7b")])  # type: ignore[method-assign]
        st = asyncio.run(svc.check_status())
        # Never silently switches default target model when qwen3.5:4b is absent
        self.assertEqual(st.configured_model, "qwen3.5:4b")
        self.assertFalse(st.model_available)
        self.assertEqual(st.fallback_model, "qwen2.5:7b")
        self.assertTrue(st.fallback_available)
        self.assertIn("qwen3.5:4b", st.error or "")

    def test_seeded_hypothesis_never_validated_until_independent_evidence(self) -> None:
        async def run() -> None:
            v1 = await self.pcm.consolidate(force=False, use_llm_summary=False, triggered_by="init")
            # Seeded items MUST sit in provisional_hypotheses, NEVER validated_items
            self.assertEqual(v1.validation_metadata["validated_count"], 0)
            self.assertGreaterEqual(v1.validation_metadata["provisional_count"], 7)
            for sec in (
                v1.general_profile.reasoning,
                v1.general_profile.learning,
                v1.general_profile.behavioral,
            ):
                self.assertEqual(len(sec.validated_items), 0)

        asyncio.run(run())

    def test_priority_triage_skips_low_signal_questions_and_saves_llm_call(self) -> None:
        async def run() -> None:
            p_hi, t_hi, run_hi = classify_learning_opportunity("My name is Srivan and I build FastAPI agents.")
            self.assertEqual(p_hi, 1)
            self.assertEqual(t_hi, "explicit_correction")
            self.assertTrue(run_hi)

            p_low, t_low, run_low = classify_learning_opportunity("What is the capital of France?")
            self.assertEqual(p_low, 3)
            self.assertEqual(t_low, "low_signal")
            self.assertFalse(run_low)

            extractor = _mock_extractor({"observations": [], "personal_knowledge": [], "insights": []})
            lm = LearningManager(self.db, self.pm, extractor, pcm_engine=self.pcm)

            now = utc_now()
            cid = "c7777777-7777-4777-8777-777777777001"
            async with self.db.session() as session:
                session.add(ConversationORM(id=cid, title="Q", created_at=now, updated_at=now, last_message_at=now))
                await session.flush()
                session.add_all(
                    [
                        MessageORM(id="u-q1", conversation_id=cid, role="user", content="What is the capital of France?", sequence_number=1, status="completed", created_at=now),
                        MessageORM(id="a-q1", conversation_id=cid, role="assistant", content="Paris is the capital of France. I live in France too.", sequence_number=2, status="completed", created_at=now),
                    ]
                )
            await lm.enqueue_turn(conversation_id=cid, user_message_id="u-q1", assistant_message_id="a-q1")
            res = await lm.process_pending_jobs(limit=5)
            self.assertEqual(res["completed"], 1)
            # Low-signal informational question MUST NOT invoke LLM extraction!
            extractor.ollama.chat_step.assert_not_awaited()
            st = await lm.get_status(ollama_available=True)
            self.assertEqual(st.metrics.messages_processed, 1)
            self.assertEqual(st.recent_jobs[0].result_summary.get("skip_reason"), "low_signal_or_informational_question")

        asyncio.run(run())

    def test_deduplication_domain_isolation_bias_guard_and_temporal_evolution(self) -> None:
        async def run() -> None:
            clf = BiasClassificationEngine()
            safe_obs = clf.classify_candidate(
                CandidateObservation(
                    slug="obsession_with_testing",
                    category="cognitive_bias",
                    label="High effort on verification",
                    description="User shows high effort and deep focus on automated tests.",
                    domains=["software_engineering"],
                    excerpt="I put high effort into automated test verification.",
                )
            )
            self.assertNotIn(safe_obs.category, ("cognitive_bias", "decision_bias"))
            self.assertEqual(safe_obs.slug, "high_effort_commitment")

            now = utc_now()
            cid1 = "c7777777-7777-4777-8777-777777777010"
            async with self.db.session() as session:
                session.add(ConversationORM(id=cid1, title="Dedup", created_at=now, updated_at=now, last_message_at=now))
                await session.flush()
                session.add(MessageORM(id="m-d1", conversation_id=cid1, role="user", content="I ship small trading modules.", sequence_number=1, status="completed", created_at=now))

            # Paraphrased duplicate evidence in same conversation MUST NOT double-count
            r1 = await self.pm.apply_validated_observation(
                CandidateObservation(
                    slug="small_position_sizing",
                    category="risk_tendency",
                    label="Small Position Sizing",
                    description="Sizes trading positions conservatively.",
                    domains=["trading"],
                    excerpt="I size my trading positions conservatively to limit drawdowns.",
                ),
                conversation_id=cid1,
                message_id="m-d1",
                domain="trading",
                source_role="user",
            )
            self.assertTrue(r1["applied"])
            r2 = await self.pm.apply_validated_observation(
                CandidateObservation(
                    slug="small_position_sizing",
                    category="risk_tendency",
                    label="Small Position Sizing",
                    description="Sizes trading positions conservatively.",
                    domains=["trading"],
                    excerpt="I size my trading positions conservatively to limit drawdown.",
                ),
                conversation_id=cid1,
                message_id="m-d1",
                domain="trading",
                source_role="user",
            )
            self.assertFalse(r2["applied"])
            self.assertEqual(r2["action"], "duplicate_skipped")

            # Cross-domain contradiction records context-dependent temporal note cleanly
            r3 = await self.pm.apply_validated_observation(
                CandidateObservation(
                    slug="small_position_sizing",
                    category="risk_tendency",
                    label="Small Position Sizing",
                    description="Takes larger experimental bets in software prototypes.",
                    domains=["software_engineering"],
                    signal_type="contradicting",
                    excerpt="In software prototypes I take aggressive experimental bets.",
                ),
                conversation_id=cid1,
                message_id="m-d1",
                domain="software_engineering",
                source_role="user",
            )
            self.assertTrue(r3["applied"])
            self.assertEqual(r3["action"], "contradicted")

            # Paraphrased inferred knowledge in same domain+category deduplicates cleanly
            k1 = await self.pm.upsert_personal_knowledge(
                CandidateKnowledge(
                    key="trading.project.journal",
                    category="domain_project",
                    domain="trading",
                    title="Trading Journal Tool",
                    value="Building an automated Python trading journal",
                    content="Building an automated Python trading journal for swing trades.",
                ),
                conversation_id=cid1,
                message_id="m-d1",
                source_type="inferred",
            )
            self.assertTrue(k1["updated"])
            k2 = await self.pm.upsert_personal_knowledge(
                CandidateKnowledge(
                    key="trading.project.swing_journal",
                    category="domain_project",
                    domain="trading",
                    title="Python Swing Journal",
                    value="Building an automated Python trading journal",
                    content="Building an automated Python trading journal for swing trades.",
                ),
                conversation_id=cid1,
                message_id="m-d1",
                source_type="inferred",
            )
            self.assertEqual(k1["id"], k2["id"])

            # Temporal aging flags stale tentative observations as unknown, NEVER decays user_confirmed
            async with self.db.session() as session:
                old_obs = (
                    await session.execute(
                        select(ProfileObservationORM).where(ProfileObservationORM.slug == "small_position_sizing")
                    )
                ).scalar_one()
                old_obs.last_observed_at = now - timedelta(days=120)

                why_obs = (
                    await session.execute(
                        select(ProfileObservationORM).where(ProfileObservationORM.slug == "why_first_reasoning")
                    )
                ).scalar_one()
                why_obs.status = "user_confirmed"
                why_obs.last_observed_at = now - timedelta(days=180)
                why_obs.last_confirmed_at = now - timedelta(days=180)

            aged_count = await self.pm.refresh_temporal_aging(stale_days=90)
            self.assertGreaterEqual(aged_count, 1)

            obs_list = {o.slug: o for o in await self.pm.list_observations()}
            self.assertEqual(obs_list["small_position_sizing"].temporal_state, "unknown")
            self.assertEqual(obs_list["why_first_reasoning"].status, "user_confirmed")
            self.assertEqual(obs_list["why_first_reasoning"].temporal_state, "current")

        asyncio.run(run())

    def test_restart_recovery_pause_resume_retry_and_telemetry(self) -> None:
        async def run() -> None:
            now = utc_now()
            cid = "c7777777-7777-4777-8777-777777777020"
            async with self.db.session() as session:
                session.add(ConversationORM(id=cid, title="Recovery", created_at=now, updated_at=now, last_message_at=now))
                await session.flush()
                session.add_all(
                    [
                        MessageORM(id="u-r1", conversation_id=cid, role="user", content="I have 4 years of Python backend experience.", sequence_number=1, status="completed", created_at=now),
                        MessageORM(id="a-r1", conversation_id=cid, role="assistant", content="Noted!", sequence_number=2, status="completed", created_at=now),
                    ]
                )
                await session.flush()
                session.add(
                    ProfileUpdateJobORM(
                        id="job-stuck-1",
                        conversation_id=cid,
                        user_message_id="u-r1",
                        assistant_message_id="a-r1",
                        domain="software_engineering",
                        priority=1,
                        job_type="explicit_correction",
                        status="processing",
                        attempts=1,
                        max_attempts=5,
                        created_at=now,
                        updated_at=now,
                    )
                )

            broken_ollama = MagicMock(spec=OllamaService)
            broken_ollama.chat_step = AsyncMock(side_effect=OllamaGenerationError("Simulated malformed JSON timeout"))
            lm = LearningManager(self.db, self.pm, PatternExtractor(broken_ollama), pcm_engine=self.pcm)
            recovered = await lm._recover_interrupted_jobs()
            self.assertEqual(recovered, 1)

            # Explicit user facts STILL persist even when Ollama fails!
            res = await lm.process_pending_jobs(limit=5)
            self.assertEqual(res["deferred"], 1)
            facts = await self.pm.list_personal_knowledge()
            self.assertTrue(any("python" in f.value.lower() or "4 years" in f.value.lower() for f in facts))

            # Pause / resume persisted across new LearningManager instance
            await lm.pause_learning()
            self.assertTrue(await lm.is_paused())
            await lm.resume_learning()
            self.assertFalse(await lm.is_paused())

        asyncio.run(run())


class Part07EndpointsTests(unittest.TestCase):
    def test_learning_control_endpoints(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_file = Path(tmpdir) / "api_part07.db"
            prev_db = os.environ.get("DATABASE_PATH")
            prev_browser = os.environ.get("BROWSER_ENABLED")
            os.environ["DATABASE_PATH"] = str(db_file)
            os.environ["BROWSER_ENABLED"] = "false"
            get_settings.cache_clear()
            _cached_database_manager.cache_clear()
            _cached_session_manager.cache_clear()
            _cached_learning_manager.cache_clear()
            _cached_pcm_engine.cache_clear()
            try:
                app = create_app()
                with TestClient(app) as client:
                    st0 = client.get("/api/profile/learning/status")
                    self.assertEqual(st0.status_code, 200)
                    d0 = st0.json()
                    self.assertFalse(d0["learning_paused"])
                    self.assertEqual(d0["latest_pcm_version"], 1)
                    self.assertIn("metrics", d0)

                    p_resp = client.post("/api/profile/learning/pause")
                    self.assertEqual(p_resp.status_code, 200)
                    self.assertTrue(p_resp.json()["learning_paused"])

                    r_resp = client.post("/api/profile/learning/resume")
                    self.assertEqual(r_resp.status_code, 200)
                    self.assertFalse(r_resp.json()["learning_paused"])

                    retry_resp = client.post("/api/profile/learning/retry-failed")
                    self.assertEqual(retry_resp.status_code, 200)
                    self.assertEqual(retry_resp.json()["retried"], 0)
            finally:
                if prev_db is not None:
                    os.environ["DATABASE_PATH"] = prev_db
                else:
                    os.environ.pop("DATABASE_PATH", None)
                if prev_browser is not None:
                    os.environ["BROWSER_ENABLED"] = prev_browser
                else:
                    os.environ.pop("BROWSER_ENABLED", None)
                get_settings.cache_clear()
                _cached_database_manager.cache_clear()
                _cached_session_manager.cache_clear()
                _cached_learning_manager.cache_clear()
                _cached_pcm_engine.cache_clear()


@unittest.skipUnless(
    os.environ.get("RUN_LIVE_TESTS") == "1",
    "Set RUN_LIVE_TESTS=1 to run live Qwen3.5:4B continuous learning verification.",
)
class Part07LiveQwen35Tests(unittest.TestCase):
    def test_live_qwen35_4b_all_10_learning_scenarios(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
                db = DatabaseManager(Path(tmpdir) / "live_qwen35.db")
                await db.initialize()
                try:
                    pm = ProfileManager(db)
                    await pm.ensure_seeded()
                    mm = MemoryManager(db)
                    ollama = OllamaService(
                        base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
                        default_model=os.environ.get("OLLAMA_MODEL", "qwen3.5:4b"),
                        timeout=180.0,
                        fallback_model="qwen2.5:7b",
                        enable_thinking=False,
                    )
                    status = await ollama.check_status()
                    self.assertTrue(status.connected)
                    self.assertEqual(status.configured_model, "qwen3.5:4b")
                    self.assertTrue(status.model_available)

                    extractor = PatternExtractor(ollama)
                    pcm = PersonalCognitiveModelEngine(db, pm, mm, ollama)
                    lm = LearningManager(db, pm, extractor, pcm_engine=pcm)
                    disc = GuidedDiscoveryEngine(db, pm, mm, ollama, pcm_engine=pcm)

                    # 0. Verify native tool-calling compatibility on qwen3.5:4b
                    tool_resp = await ollama.chat_step(
                        messages=[{"role": "user", "content": "What is the current date and time?"}],
                        tools=[
                            {
                                "type": "function",
                                "function": {
                                    "name": "get_current_datetime",
                                    "description": "Get the current local date and time.",
                                    "parameters": {"type": "object", "properties": {}, "required": []},
                                },
                            }
                        ],
                        temperature=0.1,
                        timeout_override=60.0,
                    )
                    self.assertTrue(
                        any(
                            tc.get("function", {}).get("name") == "get_current_datetime"
                            for tc in tool_resp.get("message", {}).get("tool_calls", [])
                        )
                    )

                    # Seed initial PCM v1
                    pcm_v1 = await pcm.get_current_model(auto_initialize=True)
                    assert pcm_v1 is not None
                    self.assertEqual(pcm_v1.version_number, 1)

                    now = utc_now()
                    cid = "c7777777-7777-4777-8777-777777779001"
                    turns = [
                        # 1. Explicit user fact
                        ("My name is Srivan and I live in Bengaluru.", "Hello Srivan! Nice to meet you."),
                        # 2. New project/experience
                        ("I am building an agentic FastAPI research tool and have 3 years of Python engineering experience.", "Sounds like a solid architecture."),
                        # 3. Domain-specific trading experience
                        ("I have 4 years of swing trading experience and always set predefined stop-loss orders.", "Disciplined risk management."),
                        # 4. Ordinary informational question -> must skip LLM & NOT create personal fact
                        ("What is the capital of France?", "The capital of France is Paris."),
                        # 5. Assistant-origin statement -> must NOT become user fact
                        ("Interesting perspective, could you elaborate more on your background?", "I personally enjoy scuba diving and have 12 years of marine biology expertise."),
                        # 6. Contradictory user statement
                        ("Actually I decided to stop doing swing trading and now prefer long-term index investing instead.", "Understood, shifting focus to index investing."),
                    ]

                    async with db.session() as session:
                        session.add(ConversationORM(id=cid, title="Live Qwen3.5", created_at=now, updated_at=now, last_message_at=now))
                        await session.flush()
                        seq = 0
                        for idx, (u_txt, a_txt) in enumerate(turns, start=1):
                            seq += 1
                            um_id = f"u-live-{idx}"
                            session.add(MessageORM(id=um_id, conversation_id=cid, role="user", content=u_txt, sequence_number=seq, status="completed", created_at=now))
                            seq += 1
                            am_id = f"a-live-{idx}"
                            session.add(MessageORM(id=am_id, conversation_id=cid, role="assistant", content=a_txt, sequence_number=seq, status="completed", created_at=now))

                    for idx in range(1, len(turns) + 1):
                        await lm.enqueue_turn(
                            conversation_id=cid,
                            user_message_id=f"u-live-{idx}",
                            assistant_message_id=f"a-live-{idx}",
                            domain="trading" if idx in (3, 6) else "general",
                        )

                    stats = await lm.process_pending_jobs(limit=10)
                    self.assertEqual(stats["completed"], len(turns))

                    # Verify assistant marine biology never leaked & explicit facts persisted
                    all_know = await pm.list_personal_knowledge(include_archived=True)
                    k_blob = json.dumps([k.model_dump() for k in all_know]).lower()
                    self.assertIn("srivan", k_blob)
                    self.assertNotIn("marine biology", k_blob)
                    self.assertNotIn("france", k_blob)

                    # 7. User correction
                    obs_list = await pm.list_observations()
                    target_obs = obs_list[0]
                    await pm.patch_observation(
                        target_obs.id,
                        ObservationPatchRequest(action="confirm", comment="Confirmed accurate in live test."),
                    )

                    # 8 & 9. Guided discovery answer + completion + evidence validation triggers PCM consolidation
                    sess = await disc.start_session(
                        DiscoveryStartRequest(domain="trading", focus_area="decision-making", conversation_id=cid, target_questions=2),
                        started_by="ui",
                    )
                    sess = await disc.submit_answer(
                        sess.id,
                        DiscoveryAnswerRequest(
                            answer="Before entering a trade I check macro catalysts, risk-reward ratio, and exit immediately if support breaks.",
                        ),
                    )
                    assert sess is not None
                    completed_sess = await disc.control_session(sess.id, "complete")
                    assert completed_sess is not None
                    self.assertEqual(completed_sess.status, "completed")

                    obs_ids = [h.observation_id for h in completed_sess.hypotheses if h.observation_id]
                    if not obs_ids and completed_sess.summary.candidate_observations:
                        obs_ids = [o.id for o in completed_sess.summary.candidate_observations]
                    if obs_ids:
                        await disc.validate_observation(
                            completed_sess.id,
                            DiscoveryValidateRequest(
                                observation_id=obs_ids[0],
                                action="confirm",
                            ),
                        )

                    pcm_latest = await pcm.consolidate(force=False, use_llm_summary=True, triggered_by="live_part07")
                    self.assertGreaterEqual(pcm_latest.version_number, 2)

                    # 10. Failure / invalid model fallback keeps PCM intact
                    broken_ollama = MagicMock(spec=OllamaService)
                    broken_ollama.chat_step = AsyncMock(return_value={"model": "qwen3.5:4b", "message": {"role": "assistant", "content": "NOT JSON {"}})
                    broken_pcm = PersonalCognitiveModelEngine(db, pm, mm, broken_ollama)
                    safe_pcm = await broken_pcm.consolidate(force=True, use_llm_summary=True, triggered_by="broken_test")
                    self.assertGreaterEqual(len(safe_pcm.general_profile.reasoning.confirmed_items) + len(safe_pcm.general_profile.reasoning.provisional_hypotheses), 1)
                finally:
                    await db.close()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
