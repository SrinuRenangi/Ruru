"""Part 06 verification tests: Personal Cognitive Model consolidation, versioning, diffing, and isolation."""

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

from app.config import get_settings  # noqa: E402
from app.db.database import DatabaseManager  # noqa: E402
from app.db.models import (  # noqa: E402
    ConversationORM,
    MessageORM,
    PersonalKnowledgeORM,
    ProfileEvidenceORM,
    ProfileObservationORM,
    utc_now,
)
from app.dependencies import (  # noqa: E402
    _cached_database_manager,
    _cached_learning_manager,
    _cached_pcm_engine,
)
from app.main import create_app  # noqa: E402
from app.personalization.memory_manager import MemoryManager  # noqa: E402
from app.personalization.pcm_consolidator import PersonalCognitiveModelEngine  # noqa: E402
from app.personalization.profile_manager import ProfileManager  # noqa: E402
from app.personalization.schemas import CandidateObservation, ObservationPatchRequest  # noqa: E402
from app.services.ollama_service import OllamaConnectionError, OllamaService  # noqa: E402


class Part06PersonalCognitiveModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self._tmp.name) / "part06_pcm.db"
        self.db = DatabaseManager(self.db_path)
        asyncio.run(self.db.initialize())
        self.pm = ProfileManager(self.db)
        asyncio.run(self.pm.ensure_seeded())
        self.mm = MemoryManager(self.db)
        self.pcm = PersonalCognitiveModelEngine(self.db, self.pm, self.mm)

    def tearDown(self) -> None:
        asyncio.run(self.db.close())
        self._tmp.cleanup()

    def test_consolidation_hierarchy_exclusions_contradictions_and_insufficiency(self) -> None:
        async def run() -> None:
            now = utc_now()
            c1 = "12121212-1212-4121-8121-121212121001"
            c2 = "23232323-2323-4232-8232-232323232002"
            async with self.db.session() as session:
                session.add_all(
                    [
                        ConversationORM(id=c1, title="Trading Decisions", created_at=now, updated_at=now, last_message_at=now),
                        ConversationORM(id=c2, title="SE Architecture", created_at=now, updated_at=now, last_message_at=now),
                    ]
                )
                await session.flush()
                session.add_all(
                    [
                        MessageORM(id="m-p6-1", conversation_id=c1, role="user", content="I manage trading drawdowns with strict stop-losses.", sequence_number=1, status="completed", created_at=now),
                        MessageORM(id="m-p6-2", conversation_id=c2, role="user", content="I ship small testable modules.", sequence_number=1, status="completed", created_at=now),
                    ]
                )
                await session.flush()

                # Add rejected, archived, and needs_review observations — ALL MUST be excluded
                session.add_all(
                    [
                        ProfileObservationORM(
                            id="obs-rej",
                            slug="rejected_fake_trait",
                            category="cognitive_bias",
                            label="Rejected Bias",
                            description="Should stay excluded.",
                            domains_json='["general"]',
                            confidence=0.0,
                            status="rejected",
                            first_observed_at=now,
                            last_observed_at=now,
                            created_at=now,
                            updated_at=now,
                        ),
                        ProfileObservationORM(
                            id="obs-arch",
                            slug="archived_old_noise",
                            category="identity",
                            label="Archived Noise",
                            description="Should stay excluded.",
                            domains_json='["general"]',
                            confidence=0.5,
                            status="archived",
                            first_observed_at=now,
                            last_observed_at=now,
                            created_at=now,
                            updated_at=now,
                        ),
                        ProfileObservationORM(
                            id="obs-nr",
                            slug="needs_review_trait",
                            category="decision_bias",
                            label="Needs Review Item",
                            description="Should stay excluded pending review.",
                            domains_json='["general"]',
                            confidence=0.4,
                            status="needs_review",
                            first_observed_at=now,
                            last_observed_at=now,
                            created_at=now,
                            updated_at=now,
                        ),
                    ]
                )

            # Domain-specific validated observation strictly in 'trading' (must NOT enter general_profile or software_engineering)
            await self.pm.apply_validated_observation(
                CandidateObservation(
                    slug="trading_stop_discipline",
                    category="risk_tendency",
                    label="Structured Stop-Loss Discipline",
                    description="Uses predefined stop-losses in trading.",
                    domains=["trading"],
                    signal_type="supporting",
                    excerpt="I manage trading drawdowns with strict stop-losses.",
                    rationale="Turn 1 trading.",
                ),
                conversation_id=c1,
                message_id="m-p6-1",
                domain="trading",
                source_role="user",
            )
            await self.pm.apply_validated_observation(
                CandidateObservation(
                    slug="trading_stop_discipline",
                    category="risk_tendency",
                    label="Structured Stop-Loss Discipline",
                    description="Uses predefined stop-losses in trading.",
                    domains=["trading"],
                    signal_type="supporting",
                    excerpt="Consistent stop-loss placement across setups.",
                    rationale="Turn 2 trading.",
                ),
                conversation_id=c2,
                message_id="m-p6-2",
                domain="trading",
                source_role="user",
            )

            # Contradicting signal on why_first_reasoning preserved alongside support
            await self.pm.apply_validated_observation(
                CandidateObservation(
                    slug="why_first_reasoning",
                    category="reasoning_pattern",
                    label="Why-first reasoning preference",
                    description="Just give the command quickly.",
                    domains=["general"],
                    signal_type="contradicting",
                    excerpt="Skip explanation, give command.",
                    rationale="Time-pressured shortcut.",
                ),
                conversation_id=c1,
                message_id="m-p6-1",
                domain="general",
                source_role="user",
            )

            # Tentative cognitive bias hypothesis -> MUST stay in provisional_hypotheses only
            await self.pm.apply_validated_observation(
                CandidateObservation(
                    slug="possible_anchoring_entry",
                    category="cognitive_bias",
                    label="Possible Anchoring on Entry",
                    description="Possible tendency to anchor on prior price.",
                    domains=["trading"],
                    signal_type="supporting",
                    excerpt="Anchored to 100 level.",
                    rationale="Single scenario.",
                ),
                conversation_id=c1,
                message_id="m-p6-1",
                domain="trading",
                source_role="user",
            )

            v1 = await self.pcm.consolidate(force=False, use_llm_summary=False, triggered_by="test")
            self.assertEqual(v1.version_number, 1)
            self.assertEqual(v1.validation_metadata["rejected_excluded_count"], 1)
            self.assertEqual(v1.validation_metadata["archived_excluded_count"], 1)
            self.assertEqual(v1.validation_metadata["needs_review_count"], 1)

            # Verify no excluded item leaked into general or domain sections
            dumped = json.dumps(v1.model_dump())
            self.assertNotIn("rejected_fake_trait", dumped)
            self.assertNotIn("archived_old_noise", dumped)
            self.assertNotIn("needs_review_trait", dumped)

            # Verify trading risk did NOT promote into Level 1 general_profile or unrelated domains
            gen_slugs = {
                i.slug
                for sec in (
                    v1.general_profile.reasoning,
                    v1.general_profile.decision_making,
                    v1.general_profile.problem_solving,
                    v1.general_profile.learning,
                    v1.general_profile.behavioral,
                    v1.general_profile.cognitive_biases,
                )
                for i in (*sec.confirmed_items, *sec.validated_items, *sec.provisional_hypotheses)
            }
            self.assertNotIn("trading_stop_discipline", gen_slugs)
            self.assertIn("trading", v1.domain_profiles)
            tr_dom = v1.domain_profiles["trading"]
            self.assertTrue(any(i.slug == "trading_stop_discipline" for i in tr_dom.decision_patterns))
            self.assertTrue(any(i.slug == "possible_anchoring_entry" for i in tr_dom.provisional_hypotheses))

            # Cognitive bias general section has insufficient evidence -> honestly flagged
            self.assertTrue(v1.general_profile.cognitive_biases.insufficient_evidence)
            self.assertTrue(
                any("do not have enough" in msg.lower() for msg in v1.general_profile.cognitive_biases.uncertainties)
            )

            # Reasoning contradiction preserved honestly
            self.assertTrue(len(v1.general_profile.reasoning.contradictions) >= 1)

            # Retrieval hooks for Parts 08 & 09 work without Ollama
            r_ctx = await self.pcm.get_reasoning_context("trading")
            s_ctx = await self.pcm.get_simulation_context("trading")
            self.assertEqual(r_ctx["pcm_version"], 1)
            self.assertGreaterEqual(len(s_ctx["decision_making_patterns"]), 1)

        asyncio.run(run())

    def test_versioning_idempotency_diffing_corrections_and_model_independence(self) -> None:
        async def run() -> None:
            v1 = await self.pcm.consolidate(force=False, use_llm_summary=False, triggered_by="init")
            self.assertEqual(v1.version_number, 1)

            # No-op repeat MUST NOT create a redundant version
            v1_again = await self.pcm.consolidate(force=False, use_llm_summary=False, triggered_by="noop")
            self.assertEqual(v1_again.version_number, 1)
            self.assertEqual(v1_again.version_id, v1.version_id)

            # Confirm an observation -> triggers meaningful v2 snapshot cleanly
            why_obs = next(o for o in await self.pm.list_observations() if o.slug == "why_first_reasoning")
            await self.pm.patch_observation(
                why_obs.id,
                ObservationPatchRequest(action="confirm", comment="Confirmed accuracy."),
            )
            v2 = await self.pcm.consolidate(force=False, use_llm_summary=False, triggered_by="user_confirm")
            self.assertEqual(v2.version_number, 2)
            self.assertEqual(v2.previous_version_id, v1.version_id)

            # Compare v1 -> v2 reports promotion/status changes and keeps v1 intact
            diff = await self.pcm.compare_versions(from_version=1, to_version=2)
            assert diff is not None
            self.assertEqual(diff.from_version, 1)
            self.assertEqual(diff.to_version, 2)
            self.assertTrue(len(diff.status_changes) >= 1)

            versions = await self.pcm.list_versions()
            self.assertEqual([v.version_number for v in versions], [2, 1])

            # Invalid / offline LLM summary must NEVER corrupt PCM
            broken_ollama = MagicMock(spec=OllamaService)
            broken_ollama.chat_step = AsyncMock(side_effect=OllamaConnectionError("offline"))
            pcm_with_broken_llm = PersonalCognitiveModelEngine(
                self.db, self.pm, self.mm, ollama_service=broken_ollama
            )
            v2_safe = await pcm_with_broken_llm.consolidate(force=True, use_llm_summary=True, triggered_by="llm_offline")
            self.assertEqual(v2_safe.version_number, 3)
            self.assertIn("PCM covers", v2_safe.summary)

            # Restart recovery preserves versions cleanly
            await self.db.close()
            db2 = DatabaseManager(self.db_path)
            await db2.initialize()
            try:
                pcm2 = PersonalCognitiveModelEngine(db2, ProfileManager(db2), MemoryManager(db2))
                loaded = await pcm2.get_current_model(auto_initialize=False)
                assert loaded is not None
                self.assertEqual(loaded.version_number, 3)
            finally:
                await db2.close()

        asyncio.run(run())


class Part06PCMEndpointsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self._tmp.name) / "api_part06.db"
        self._prev_db = os.environ.get("DATABASE_PATH")
        self._prev_br = os.environ.get("BROWSER_ENABLED")
        os.environ["DATABASE_PATH"] = str(self.db_path)
        os.environ["BROWSER_ENABLED"] = "false"
        _cached_database_manager.cache_clear()
        _cached_learning_manager.cache_clear()
        _cached_pcm_engine.cache_clear()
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
        _cached_pcm_engine.cache_clear()
        self._tmp.cleanup()

    def test_pcm_rest_endpoints(self) -> None:
        with TestClient(self.app) as client:
            pcm_res = client.get("/api/profile/pcm")
            self.assertEqual(pcm_res.status_code, 200)
            self.assertEqual(pcm_res.json()["version_number"], 1)

            gen_res = client.get("/api/profile/pcm/general")
            self.assertEqual(gen_res.status_code, 200)
            self.assertIn("reasoning", gen_res.json())

            stat_res = client.get("/api/profile/pcm/status")
            self.assertEqual(stat_res.status_code, 200)
            self.assertEqual(stat_res.json()["latest_version"], 1)

            force_res = client.post("/api/profile/pcm/consolidate?force=true")
            self.assertEqual(force_res.status_code, 200)
            self.assertEqual(force_res.json()["version_number"], 2)

            ver_res = client.get("/api/profile/pcm/versions")
            self.assertEqual(ver_res.status_code, 200)
            self.assertEqual(len(ver_res.json()), 2)

            diff_res = client.get("/api/profile/pcm/versions/compare?from_version=1&to_version=2")
            self.assertEqual(diff_res.status_code, 200)
            self.assertEqual(diff_res.json()["to_version"], 2)


if __name__ == "__main__":
    unittest.main()
