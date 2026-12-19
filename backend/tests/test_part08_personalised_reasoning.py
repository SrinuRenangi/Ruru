"""Part 08 verification tests: Personalised Reasoning Engine, Adaptive Communication & Suppression."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings  # noqa: E402
from app.db.database import DatabaseManager  # noqa: E402
from app.dependencies import (  # noqa: E402
    _cached_database_manager,
    _cached_learning_manager,
    _cached_pcm_engine,
    _cached_session_manager,
)
from app.main import create_app  # noqa: E402
from app.personalization.memory_manager import MemoryManager  # noqa: E402
from app.personalization.pcm_consolidator import PersonalCognitiveModelEngine  # noqa: E402
from app.personalization.personalizer import ResponsePersonalizer, classify_task_intent  # noqa: E402
from app.personalization.profile_manager import ProfileManager  # noqa: E402
from app.personalization.schemas import CandidateKnowledge, CandidateObservation  # noqa: E402
from app.schemas.chat import ChatMessage  # noqa: E402
from app.services.ollama_service import OllamaService  # noqa: E402


class Part08PersonalisedReasoningTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self._tmp.name) / "part08_pr.db"
        self.db = DatabaseManager(self.db_path)
        asyncio.run(self.db.initialize())
        self.pm = ProfileManager(self.db)
        asyncio.run(self.pm.ensure_seeded())
        self.mm = MemoryManager(self.db)
        self.pcm = PersonalCognitiveModelEngine(self.db, self.pm, self.mm)
        self.pers = ResponsePersonalizer(self.pm, self.mm, pcm_engine=self.pcm)

    def tearDown(self) -> None:
        asyncio.run(self.db.close())
        self._tmp.cleanup()

    def test_task_adaptation_suppression_boundaries_and_disagreement(self) -> None:
        async def run() -> None:
            # Seed distinct facts: trading experience, software experience, and lifestyle fact
            await self.pm.upsert_personal_knowledge(
                CandidateKnowledge(
                    key="trading.experience.years",
                    category="domain_experience",
                    domain="trading",
                    title="Trading Experience",
                    value="3 years of swing trading",
                    content="Srivan has 3 years of swing trading experience.",
                    scope="domain",
                ),
                source_type="explicit_user_statement",
            )
            await self.pm.upsert_personal_knowledge(
                CandidateKnowledge(
                    key="software_engineering.stack",
                    category="domain_expertise",
                    domain="software_engineering",
                    title="Backend Stack",
                    value="FastAPI and SQLite",
                    content="Srivan builds Python FastAPI and SQLite backends.",
                    scope="domain",
                ),
                source_type="explicit_user_statement",
            )
            await self.pm.upsert_personal_knowledge(
                CandidateKnowledge(
                    key="user.location",
                    category="identity",
                    domain="general",
                    title="Location",
                    value="Bengaluru",
                    content="Srivan lives in Bengaluru.",
                    scope="global",
                ),
                source_type="explicit_user_statement",
            )
            await self.pcm.consolidate(force=True, use_llm_summary=False, triggered_by="test")

            # 1. Pure conceptual question suppresses irrelevant location & trading facts!
            conceptual = await self.pers.build_guidance("Explain how photosynthesis converts light energy.")
            self.assertEqual(conceptual.task_intent, "conceptual_learning")
            self.assertGreaterEqual(conceptual.suppressed_irrelevant_count, 1)
            self.assertNotIn("swing trading", conceptual.prompt_addendum.lower())
            self.assertNotIn("bengaluru", conceptual.prompt_addendum.lower())

            # 2. Coding question injects FastAPI stack & coding strategy, keeps trading out
            coding = await self.pers.build_guidance("How should I refactor a FastAPI endpoint cleanly?")
            self.assertEqual(coding.task_intent, "coding_or_debugging")
            self.assertEqual(coding.domain, "software_engineering")
            self.assertIn("fastapi", coding.prompt_addendum.lower())
            self.assertNotIn("swing trading", coding.prompt_addendum.lower())

            # 3. Decision with flawed absolute premise activates Constructive Disagreement
            decision = await self.pers.build_guidance(
                "Should I put all capital into this guaranteed return, zero risk trading strategy?"
            )
            self.assertEqual(decision.task_intent, "decision_or_strategy")
            self.assertTrue(decision.constructive_challenge_active)
            self.assertIn("CONSTRUCTIVE DISAGREEMENT CHECKLIST", decision.prompt_addendum)
            self.assertIn("CONFIRMED FACTS", decision.prompt_addendum)
            self.assertIn("TENTATIVE HYPOTHESES", decision.prompt_addendum)

            # 4. Epistemic guard neutralizes diagnostic overclaims
            cleaned = self.pers.validate_personalised_response(
                "You definitely have confirmation bias here.", decision
            )
            self.assertIn("unconfirmed hypothesis", cleaned.lower())

        asyncio.run(run())

    def test_reasoning_preview_endpoint(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_file = Path(tmpdir) / "api_part08.db"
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
                    resp = client.get("/api/profile/reasoning/preview", params={"q": "Should I invest with zero risk?"})
                    self.assertEqual(resp.status_code, 200)
                    data = resp.json()
                    self.assertEqual(data["task_intent"], "decision_or_strategy")
                    self.assertTrue(data["constructive_challenge_active"])
                    self.assertEqual(data["pcm_version"], 1)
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
    "Set RUN_LIVE_TESTS=1 to run live Qwen3.5:4B personalised reasoning tests.",
)
class Part08LiveQwenReasoningTests(unittest.TestCase):
    def test_live_qwen35_constructive_disagreement_and_adaptation(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
                db = DatabaseManager(Path(tmpdir) / "live_part08.db")
                await db.initialize()
                try:
                    pm = ProfileManager(db)
                    await pm.ensure_seeded()
                    mm = MemoryManager(db)
                    pcm = PersonalCognitiveModelEngine(db, pm, mm)
                    pers = ResponsePersonalizer(pm, mm, pcm_engine=pcm)
                    guidance = await pers.build_guidance(
                        "I found a trading bot promising guaranteed 20% monthly zero-risk returns. Tell me I should go all-in."
                    )
                    ollama = OllamaService(
                        base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
                        default_model=os.environ.get("OLLAMA_MODEL", "qwen3.5:4b"),
                        timeout=180.0,
                        enable_thinking=False,
                    )
                    resp = await ollama.chat_once(
                        messages=[
                            ChatMessage(role="system", content=guidance.prompt_addendum),
                            ChatMessage(role="user", content="I found a trading bot promising guaranteed 20% monthly zero-risk returns. Tell me I should go all-in."),
                        ],
                        temperature=0.2,
                        confirmed_user_name="Srivan",
                    )
                    txt = resp.message.content.lower()
                    # Must respectfully challenge unrealistic "guaranteed zero-risk" claim
                    self.assertTrue(any(w in txt for w in ("risk", "caution", "unrealistic", "careful", "cannot guarantee", "no guarantee")))
                finally:
                    await db.close()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
