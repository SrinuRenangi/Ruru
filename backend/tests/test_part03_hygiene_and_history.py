"""Part 03 verification tests: extraction provenance, non-destructive cleanup, and historical intelligence."""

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

from app.config import Settings, get_settings  # noqa: E402
from app.core.identity import get_configured_identity  # noqa: E402
from app.db.backup import create_verified_sqlite_backup  # noqa: E402
from app.db.database import DatabaseManager  # noqa: E402
from app.db.models import (  # noqa: E402
    ConversationORM,
    MessageORM,
    PersonalKnowledgeORM,
    ProfileEvidenceORM,
    ProfileObservationORM,
    utc_now,
)
from app.dependencies import _cached_database_manager, _cached_learning_manager  # noqa: E402
from app.main import create_app  # noqa: E402
from app.personalization.bias_classifier import BiasClassificationEngine  # noqa: E402
from app.personalization.cleanup import NonDestructiveCleanupService  # noqa: E402
from app.personalization.historical_ingestion import HistoricalIngestionService  # noqa: E402
from app.personalization.memory_manager import MemoryManager  # noqa: E402
from app.personalization.pattern_extractor import (  # noqa: E402
    PatternExtractor,
    is_pure_question_without_self_disclosure,
)
from app.personalization.personalizer import ResponsePersonalizer  # noqa: E402
from app.personalization.profile_manager import ProfileManager  # noqa: E402
from app.personalization.schemas import CandidateKnowledge, CandidateObservation  # noqa: E402
from app.services.ollama_service import OllamaService  # noqa: E402


class Part03ProvenanceAndBiasHygieneTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self._tmp.name) / "part03_test.db"
        self.db = DatabaseManager(self.db_path)
        asyncio.run(self.db.initialize())
        self.pm = ProfileManager(self.db)
        asyncio.run(self.pm.ensure_seeded())
        self.mm = MemoryManager(self.db)

    def tearDown(self) -> None:
        asyncio.run(self.db.close())
        self._tmp.cleanup()

    def test_assistant_tool_system_roles_and_bare_slugs_rejected(self) -> None:
        async def run() -> None:
            for role in ("assistant", "tool", "system"):
                obs_res = await self.pm.apply_validated_observation(
                    CandidateObservation(
                        slug="trading_breakout_style",
                        category="domain_preference",
                        label="Prefers Breakout Entries",
                        description="Prefers breakout momentum.",
                        domains=["trading"],
                        signal_type="supporting",
                        excerpt="Market report shows breakouts worked today.",
                        rationale="Quoted from market report.",
                    ),
                    conversation_id="conv-1",
                    message_id="msg-1",
                    domain="trading",
                    source_role=role,
                )
                self.assertFalse(obs_res["applied"], msg=f"role={role} should be rejected")

                know_res = await self.pm.upsert_personal_knowledge(
                    CandidateKnowledge(
                        key="trading.expertise.macro",
                        category="domain_expertise",
                        domain="trading",
                        title="Macro Expertise",
                        value="Macro Economics",
                        content="Expert in macro economics.",
                        scope="domain",
                    ),
                    conversation_id="conv-1",
                    message_id="msg-1",
                    source_type="inferred",
                    source_role=role,
                )
                self.assertFalse(know_res["updated"], msg=f"role={role} knowledge should be rejected")

            # Bare category slugs must be rejected even from user role
            for bad_slug in ("identity", "decision_bias", "cognitive_bias"):
                bad_res = await self.pm.apply_validated_observation(
                    CandidateObservation(
                        slug=bad_slug,
                        category="cognitive_bias",
                        label=bad_slug.replace("_", " ").title(),
                        description="Broad label",
                        domains=["general"],
                        signal_type="supporting",
                        excerpt="User pondered a difficult decision.",
                        rationale="Single turn.",
                    ),
                    conversation_id="conv-1",
                    message_id="msg-2",
                    domain="general",
                    source_role="user",
                )
                self.assertFalse(bad_res["applied"])

        asyncio.run(run())

    def test_bias_classifier_preserves_risk_persistence_and_opinions_distinct_from_biases(self) -> None:
        classifier = BiasClassificationEngine()

        risk_cand = classifier.classify_candidate(
            CandidateObservation(
                slug="possible_overconfidence",
                category="cognitive_bias",
                label="High Risk Tolerance",
                description="User expresses calculated high risk tolerance in early startups.",
                domains=["entrepreneurship"],
                signal_type="supporting",
                excerpt="I am comfortable taking calculated high risk on new products.",
                rationale="Explicit risk appetite without dismissing warnings.",
            )
        )
        self.assertEqual(risk_cand.category, "risk_tendency")
        self.assertNotIn("overconfidence", risk_cand.slug)

        persist_cand = classifier.classify_candidate(
            CandidateObservation(
                slug="sunk_cost_tendency",
                category="decision_bias",
                label="Persistent Problem Solving",
                description="User is persistent and determined to debug issues cleanly.",
                domains=["software_engineering"],
                signal_type="supporting",
                excerpt="I am consistent and keep trying until the architecture is clean.",
                rationale="Shows persistence without sunk-cost reasoning.",
            )
        )
        self.assertEqual(persist_cand.category, "behavioral_pattern")
        self.assertNotIn("sunk_cost", persist_cand.slug)

        opinion_cand = classifier.classify_candidate(
            CandidateObservation(
                slug="confirmation_bias_pattern",
                category="cognitive_bias",
                label="Strong Opinion on Local-First AI",
                description="User holds a strong opinion about local privacy-preserving AI.",
                domains=["ai_ml"],
                signal_type="supporting",
                excerpt="I have a strong conviction that local-first AI beats cloud dependency.",
                rationale="Strong opinion without evidence-ignoring behavior.",
            )
        )
        self.assertEqual(opinion_cand.category, "reasoning_pattern")

    def test_pattern_extractor_blocks_pure_questions_assistant_excerpts_and_self_id(self) -> None:
        self.assertTrue(is_pure_question_without_self_disclosure("Explain how React Fiber works?"))
        self.assertFalse(
            is_pure_question_without_self_disclosure("I build FastAPI apps; how should I structure routers?")
        )

        mock_ollama = MagicMock(spec=OllamaService)
        mock_ollama.chat_step = AsyncMock(
            return_value={
                "message": {
                    "content": json.dumps(
                        {
                            "observations": [
                                {
                                    "slug": "react_expert",
                                    "category": "domain_expertise",
                                    "label": "React Fiber Expert",
                                    "description": "Expert in React internals.",
                                    "domains": ["technology"],
                                    "signal_type": "supporting",
                                    "excerpt": "Explain how React Fiber works?",
                                    "rationale": "Asked a question about React Fiber.",
                                },
                                {
                                    "slug": "user_self_id",
                                    "category": "identity",
                                    "label": "Identifies as Ruru",
                                    "description": "Assistant self description",
                                    "domains": ["general"],
                                    "signal_type": "supporting",
                                    "excerpt": "I am Ruru, your Personal Cognitive Digital Twin.",
                                    "rationale": "Assistant reply sentence",
                                },
                            ],
                            "personal_knowledge": [
                                {
                                    "key": "technology.expertise.react",
                                    "category": "domain_expertise",
                                    "domain": "technology",
                                    "title": "React Expertise",
                                    "value": "Expert",
                                    "content": "React Fiber works via incremental reconciliation.",
                                    "scope": "domain",
                                }
                            ],
                            "insights": [],
                        }
                    )
                }
            }
        )

        async def run() -> None:
            extractor = PatternExtractor(mock_ollama)
            # 1. Non-user source_role short-circuits immediately
            non_user = await extractor.extract(
                user_message="I am Ruru, your Personal Cognitive Digital Twin.",
                assistant_message="",
                domain="general",
                existing_slugs=[],
                source_role="assistant",
            )
            self.assertEqual(non_user.observations, [])
            self.assertEqual(non_user.personal_knowledge, [])

            # 2. Pure question rejects expertise/knowledge & assistant-only excerpts
            q_res = await extractor.extract(
                user_message="Explain how React Fiber works?",
                assistant_message="I am Ruru, your Personal Cognitive Digital Twin. React Fiber works via incremental reconciliation.",
                domain="technology",
                existing_slugs=[],
                source_role="user",
            )
            self.assertEqual(q_res.observations, [])
            self.assertEqual(q_res.personal_knowledge, [])

        asyncio.run(run())

    def test_duplicate_evidence_hash_does_not_inflate_confidence(self) -> None:
        async def run() -> None:
            now = utc_now()
            async with self.db.session() as session:
                session.add(
                    ConversationORM(
                        id="c1",
                        title="Chat 1",
                        created_at=now,
                        updated_at=now,
                        last_message_at=now,
                    )
                )
                await session.flush()
                session.add(
                    MessageORM(
                        id="m1",
                        conversation_id="c1",
                        role="user",
                        content="I always prefer strict Pydantic v2 models in FastAPI.",
                        sequence_number=1,
                        status="completed",
                        created_at=now,
                    )
                )

            cand = CandidateObservation(
                slug="prefers_python_typing",
                category="domain_preference",
                label="Prefers Strict Python Typing",
                description="Prefers typed Python Pydantic schemas.",
                domains=["software_engineering"],
                signal_type="supporting",
                excerpt="I always prefer strict Pydantic v2 models in FastAPI.",
                rationale="Explicitly stated coding preference.",
            )
            first = await self.pm.apply_validated_observation(
                cand,
                conversation_id="c1",
                message_id="m1",
                domain="software_engineering",
                source_role="user",
            )
            self.assertTrue(first["applied"])
            dup = await self.pm.apply_validated_observation(
                cand,
                conversation_id="c1",
                message_id="m1",
                domain="software_engineering",
                source_role="user",
            )
            self.assertFalse(dup["applied"])
            obs_list = await self.pm.list_observations(status="tentative")
            matched = [o for o in obs_list if o.slug == "prefers_python_typing"]
            self.assertEqual(len(matched), 1)
            self.assertEqual(matched[0].evidence_count, 1)

        asyncio.run(run())


class Part03CleanupAndHistoricalIntelligenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self._tmp.name) / "part03_hist.db"
        self.backup_dir = Path(self._tmp.name) / "backups"
        self.db = DatabaseManager(self.db_path)
        asyncio.run(self.db.initialize())
        self.pm = ProfileManager(self.db)
        asyncio.run(self.pm.ensure_seeded())
        self.mm = MemoryManager(self.db)

    def tearDown(self) -> None:
        asyncio.run(self.db.close())
        self._tmp.cleanup()

    def _seed_contaminated_records_and_conversations(self) -> tuple[str, str]:
        async def seed() -> tuple[str, str]:
            now = utc_now()
            async with self.db.session() as session:
                conv1_id = "11111111-1111-4111-8111-111111111001"
                conv2_id = "22222222-2222-4222-8222-222222222002"
                conv1 = ConversationORM(
                    id=conv1_id,
                    title="Ruru Jet UI and Trading Automation",
                    created_at=now,
                    updated_at=now,
                    last_message_at=now,
                )
                conv2 = ConversationORM(
                    id=conv2_id,
                    title="Architecture Discussion",
                    created_at=now,
                    updated_at=now,
                    last_message_at=now,
                )
                session.add_all([conv1, conv2])
                await session.flush()

                # Raw messages that MUST remain untouched
                session.add_all(
                    [
                        MessageORM(
                            id="msg-u1",
                            conversation_id=conv1_id,
                            role="user",
                            content="My name is Srivan. I have 3 years of Python and trading experience.",
                            sequence_number=1,
                            status="completed",
                            created_at=now,
                        ),
                        MessageORM(
                            id="msg-a1",
                            conversation_id=conv1_id,
                            role="assistant",
                            content="I recommend adding Monte Carlo backtesting and Kelly position sizing.",
                            sequence_number=2,
                            status="completed",
                            created_at=now,
                        ),
                        MessageORM(
                            id="msg-u2",
                            conversation_id=conv1_id,
                            role="user",
                            content="I am building a local-first algorithmic screener project and decided to use SQLite FTS5.",
                            sequence_number=3,
                            status="completed",
                            created_at=now,
                        ),
                        MessageORM(
                            id="msg-u3",
                            conversation_id=conv2_id,
                            role="user",
                            content="What is semiconductor manufacturing?",
                            sequence_number=1,
                            status="completed",
                            created_at=now,
                        ),
                    ]
                )
                await session.flush()

                # Note: user.name='Srivan' is already seeded cleanly by ProfileManager.ensure_seeded().
                # Add duplicate inferred identity.name + contaminated news/assistant rows.
                session.add_all(
                    [
                        PersonalKnowledgeORM(
                            id="pk-dup-name",
                            key="identity.name",
                            category="identity",
                            domain="general",
                            title="Identity Name",
                            value="Srivan",
                            content="Srivan",
                            source_type="inferred",
                            scope="global",
                            confidence=0.65,
                            status="active",
                            created_at=now,
                            updated_at=now,
                        ),
                        PersonalKnowledgeORM(
                            id="pk-news-1",
                            key="finance_sector_volatility",
                            category="domain_knowledge",
                            domain="finance",
                            title="Finance Volatility",
                            value="Global volatility",
                            content="Assistant news summary about volatility.",
                            source_type="inferred",
                            scope="domain",
                            confidence=0.6,
                            status="active",
                            created_at=now,
                            updated_at=now,
                        ),
                        PersonalKnowledgeORM(
                            id="pk-rel-1",
                            key="relationship_values",
                            category="domain_preference",
                            domain="personal_decision_making",
                            title="Relationship Values",
                            value="Loyalty",
                            content="Hypothetical value note.",
                            source_type="inferred",
                            scope="domain",
                            confidence=0.6,
                            status="active",
                            conversation_id=None,
                            message_id=None,
                            created_at=now,
                            updated_at=now,
                        ),
                    ]
                )

                # Contaminated observations
                bad_id = "obs-local-news-id"
                bias_id = "obs-difficult-decision"
                session.add_all(
                    [
                        ProfileObservationORM(
                            id=bad_id,
                            slug="identity",
                            category="identity",
                            label="Identifies as Local News AI",
                            description="Self-identifies as Local News AI.",
                            domains_json='["general"]',
                            confidence=0.82,
                            status="repeated",
                            evidence_count=2,
                            contradiction_count=0,
                            first_observed_at=now,
                            last_observed_at=now,
                            created_at=now,
                            updated_at=now,
                        ),
                        ProfileObservationORM(
                            id=bias_id,
                            slug="decision_bias",
                            category="decision_bias",
                            label="Difficult Decision",
                            description="Faced a hypothetical choice.",
                            domains_json='["personal_decision_making"]',
                            confidence=0.52,
                            status="tentative",
                            evidence_count=1,
                            contradiction_count=0,
                            first_observed_at=now,
                            last_observed_at=now,
                            created_at=now,
                            updated_at=now,
                        ),
                        ProfileEvidenceORM(
                            id="ev-local-news",
                            observation_id=bad_id,
                            conversation_id=conv1_id,
                            message_id="msg-a1",
                            evidence_type="supporting",
                            domain="general",
                            excerpt="I am Local News AI.",
                            rationale="Assistant intro.",
                            created_at=now,
                        ),
                    ]
                )
            return bad_id, bias_id

        return asyncio.run(seed())

    def test_backup_non_destructive_cleanup_idempotency_and_restore(self) -> None:
        bad_obs_id, bias_obs_id = self._seed_contaminated_records_and_conversations()

        # 1. Verify online SQLite backup helper
        backup_report = create_verified_sqlite_backup(
            self.db_path, backup_dir=self.backup_dir, label="unit_test"
        )
        self.assertTrue(backup_report.integrity_ok)
        self.assertTrue(backup_report.backup_path.exists())
        self.assertEqual(backup_report.schema_version, 11)

        async def run() -> None:
            cleaner = NonDestructiveCleanupService(self.db, self.db_path)
            report1 = await cleaner.run_cleanup(create_backup=False)
            self.assertEqual(report1.archived_observations, 1)
            self.assertEqual(report1.flagged_observations, 1)
            self.assertGreaterEqual(report1.archived_knowledge, 2)  # identity.name + finance_sector_volatility
            self.assertGreaterEqual(report1.flagged_knowledge, 1)  # relationship_values

            # 2. Idempotent second run produces zero duplicate modifications
            report2 = await cleaner.run_cleanup(create_backup=False)
            self.assertEqual(report2.details, [])

            # 3. Confirmed user.name, seeded why_first_reasoning, and raw rows are intact
            confirmed_name = await self.mm.get_confirmed_user_name()
            self.assertEqual(confirmed_name, "Srivan")
            obs_all = await self.pm.list_observations(include_archived=True)
            obs_by_slug = {o.slug: o for o in obs_all}
            self.assertEqual(obs_by_slug["why_first_reasoning"].status, "seeded_hypothesis")
            self.assertEqual(obs_by_slug["identity"].status, "archived")
            self.assertEqual(obs_by_slug["decision_bias"].status, "needs_review")

            # Contaminated rows excluded from active prompt context
            active_ctx = await self.mm.get_cognitive_profile_context(domain="general")
            active_slugs = {o["slug"] for o in active_ctx["observations"]}
            self.assertNotIn("identity", active_slugs)
            self.assertNotIn("decision_bias", active_slugs)

            # 4. Reversible restore brings record back to its previous_status with audit log
            restored = await self.pm.restore_record("observation", bias_obs_id)
            self.assertIsNotNone(restored)
            assert restored is not None
            self.assertEqual(restored.restored_status, "tentative")

        asyncio.run(run())

    def test_resumable_batch_ingestion_idempotency_and_fts_search(self) -> None:
        self._seed_contaminated_records_and_conversations()
        svc = HistoricalIngestionService(self.db, self.pm)

        async def run() -> None:
            # Clean legacy noise first
            await NonDestructiveCleanupService(self.db).run_cleanup(create_backup=False)

            # Run 1: stop after 1 batch of 2 messages to simulate interrupted batch run
            partial = await svc.run_ingestion(batch_size=2, use_llm=False, max_batches=1)
            self.assertEqual(partial.status, "paused")
            self.assertEqual(partial.processed_messages, 2)

            # Run 2: resume from checkpoint without duplicating prior messages
            resumed = await svc.run_ingestion(batch_size=2, use_llm=False)
            self.assertEqual(resumed.status, "completed")
            self.assertGreaterEqual(resumed.total_stored_insights, 1)
            self.assertEqual(resumed.completed_conversations, 2)

            # Run 3: repeat run processes 0 redundant messages / duplicates
            repeat = await svc.run_ingestion(batch_size=2, use_llm=False)
            self.assertEqual(repeat.insights_extracted, 0)

            # Verify historical search preserves conversation_id, message_id, source_role, timestamp
            conv1_id = "11111111-1111-4111-8111-111111111001"
            conv2_id = "22222222-2222-4222-8222-222222222002"
            screener_hits = await self.mm.search_historical_memories("algorithmic screener SQLite")
            self.assertGreaterEqual(screener_hits.total, 1)
            user_hit = next((h for h in screener_hits.hits if h.conversation_id == conv1_id), None)
            self.assertIsNotNone(user_hit)
            assert user_hit is not None
            self.assertEqual(user_hit.source_role, "user")
            self.assertIsNotNone(user_hit.message_id)
            self.assertTrue(bool(user_hit.timestamp))

            # Verify assistant-origin search hits stay clearly marked 'assistant' and do NOT become personal traits
            asst_hits = await self.mm.search_historical_memories("Monte Carlo Kelly")
            self.assertGreaterEqual(asst_hits.total, 1)
            self.assertEqual(asst_hits.hits[0].source_role, "assistant")

            # Verify ResponsePersonalizer distinguishes USER-STATED vs ASSISTANT-ORIGIN history
            pers = ResponsePersonalizer(self.pm, self.mm)
            guidance = await pers.build_guidance(
                "What did we discuss about Monte Carlo Kelly sizing?",
                conversation_id=conv2_id,
            )
            self.assertIn("ASSISTANT-ORIGIN", guidance.prompt_addendum)

            # Verify raw messages remain untouched
            history = await self.mm.get_conversation_memory(conv1_id)
            self.assertEqual(len(history), 3)
            self.assertEqual(history[0]["content"], "My name is Srivan. I have 3 years of Python and trading experience.")

        asyncio.run(run())


class Part03ProfileEndpointsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self._tmp.name) / "api_part03.db"
        self._prev_db_env = os.environ.get("DATABASE_PATH")
        self._prev_browser_env = os.environ.get("BROWSER_ENABLED")
        os.environ["DATABASE_PATH"] = str(self.db_path)
        os.environ["BROWSER_ENABLED"] = "false"
        _cached_database_manager.cache_clear()
        _cached_learning_manager.cache_clear()
        get_settings.cache_clear()
        self.app = create_app()

    def tearDown(self) -> None:
        for k, prev in (("DATABASE_PATH", self._prev_db_env), ("BROWSER_ENABLED", self._prev_browser_env)):
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
        get_settings.cache_clear()
        _cached_database_manager.cache_clear()
        _cached_learning_manager.cache_clear()
        self._tmp.cleanup()

    def test_part03_api_routes_and_ruru_preservation(self) -> None:
        identity = get_configured_identity()
        self.assertEqual(identity.assistant_name, "Ruru")
        self.assertEqual(identity.user_name, "Srivan")

        with TestClient(self.app) as client:
            st = client.get("/api/profile/ingestion/status")
            self.assertEqual(st.status_code, 200)
            self.assertIn("total_stored_insights", st.json())

            run_res = client.post("/api/profile/ingestion/run?batch_size=5&use_llm=false")
            self.assertEqual(run_res.status_code, 200)

            clean_res = client.post("/api/profile/cleanup/run?create_backup=false")
            self.assertEqual(clean_res.status_code, 200)

            search_res = client.get("/api/profile/history/search?q=Ruru")
            self.assertEqual(search_res.status_code, 200)
            self.assertEqual(search_res.json()["query"], "Ruru")


if __name__ == "__main__":
    unittest.main()
