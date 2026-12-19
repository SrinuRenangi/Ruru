"""Part 04 verification tests: domain hierarchy, proficiency separation, consolidation, and retrieval."""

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
from app.db.models import (  # noqa: E402
    ConversationInsightORM,
    ConversationORM,
    DomainProfileORM,
    MessageORM,
    PersonalKnowledgeORM,
    utc_now,
)
from app.dependencies import _cached_database_manager, _cached_learning_manager  # noqa: E402
from app.main import create_app  # noqa: E402
from app.personalization.domain_consolidator import DomainConsolidationEngine  # noqa: E402
from app.personalization.domain_taxonomy import classify_proficiency_tier, get_parent_domain  # noqa: E402
from app.personalization.explicit_fact_extractor import extract_explicit_personal_facts  # noqa: E402
from app.personalization.memory_manager import MemoryManager  # noqa: E402
from app.personalization.personalizer import ResponsePersonalizer, detect_domain  # noqa: E402
from app.personalization.profile_manager import ProfileManager  # noqa: E402
from app.personalization.schemas import CandidateKnowledge  # noqa: E402


class Part04DomainIntelligenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self._tmp.name) / "part04_domain.db"
        self.db = DatabaseManager(self.db_path)
        asyncio.run(self.db.initialize())
        self.pm = ProfileManager(self.db)
        asyncio.run(self.pm.ensure_seeded())
        self.mm = MemoryManager(self.db)
        self.consolidator = DomainConsolidationEngine(self.db)

    def tearDown(self) -> None:
        asyncio.run(self.db.close())
        self._tmp.cleanup()

    def test_proficiency_tier_strict_separation_and_no_single_turn_expertise(self) -> None:
        facts = extract_explicit_personal_facts(
            "I am interested in quantitative finance. "
            "I am learning Rust. "
            "I understand the theory of options pricing. "
            "I work with Python. "
            "I have 3 years of trading experience."
        )
        by_cat = {f.category: f for f in facts}
        self.assertIn("domain_interest", by_cat)
        self.assertEqual(by_cat["domain_interest"].proficiency_tier, "interest")

        self.assertIn("domain_learning", by_cat)
        self.assertEqual(by_cat["domain_learning"].proficiency_tier, "learning")

        self.assertIn("domain_knowledge", by_cat)
        self.assertEqual(by_cat["domain_knowledge"].proficiency_tier, "theoretical_knowledge")

        # Single statement "I work with Python" -> practical_experience, NEVER premature expertise
        self.assertIn("domain_expertise", by_cat)
        self.assertEqual(by_cat["domain_expertise"].proficiency_tier, "practical_experience")
        self.assertNotEqual(by_cat["domain_expertise"].proficiency_tier, "expertise")

        # Questions alone must never produce interests/experience/expertise
        q_facts = extract_explicit_personal_facts("How does Kubernetes scheduling work? Have I worked with Python?")
        self.assertEqual(q_facts, [])

        # Even explicit "expertise" tier request stays gated until >= 2 corroborating signals
        single_tier = classify_proficiency_tier(
            category="domain_expertise",
            text="FastAPI backend architecture",
            source_type="explicit_user_statement",
            evidence_count=1,
            explicit_tier="expertise",
        )
        self.assertNotEqual(single_tier, "expertise")

    def test_dynamic_domain_hierarchy_consolidation_and_expertise_promotion(self) -> None:
        async def run() -> None:
            now = utc_now()
            async with self.db.session() as session:
                c1 = ConversationORM(
                    id="44444444-4444-4444-8444-444444444001",
                    title="FastAPI Work",
                    created_at=now,
                    updated_at=now,
                    last_message_at=now,
                )
                c2 = ConversationORM(
                    id="55555555-5555-4555-8555-555555555002",
                    title="Agentic Project",
                    created_at=now,
                    updated_at=now,
                    last_message_at=now,
                )
                c3 = ConversationORM(
                    id="66666666-6666-4666-8666-666666666003",
                    title="Botany Notes",
                    created_at=now,
                    updated_at=now,
                    last_message_at=now,
                )
                session.add_all([c1, c2, c3])
                await session.flush()

                m1 = MessageORM(
                    id="msg-p4-1",
                    conversation_id=c1.id,
                    role="user",
                    content="I work professionally with FastAPI and built multiple Python backend services.",
                    sequence_number=1,
                    status="completed",
                    created_at=now,
                )
                m2 = MessageORM(
                    id="msg-p4-2",
                    conversation_id=c2.id,
                    role="user",
                    content="I am building an autonomous robotics simulation using ROS2.",
                    sequence_number=1,
                    status="completed",
                    created_at=now,
                )
                m3 = MessageORM(
                    id="msg-p4-3",
                    conversation_id=c3.id,
                    role="user",
                    content="Quick note about indoor gardening.",
                    sequence_number=1,
                    status="completed",
                    created_at=now,
                )
                session.add_all([m1, m2, m3])
                await session.flush()

                # Single weak casual mention in 'gardening' (1 signal) must NOT create a dynamic domain
                session.add(
                    PersonalKnowledgeORM(
                        id="pk-garden-1",
                        key="gardening.interest.plants",
                        category="domain_interest",
                        domain="gardening",
                        title="Plants",
                        value="Indoor plants",
                        content="Interested in indoor plants.",
                        source_type="inferred",
                        scope="domain",
                        confidence=0.5,
                        status="active",
                        proficiency_tier="interest",
                        conversation_id=c3.id,
                        message_id=m3.id,
                        created_at=now,
                        updated_at=now,
                    )
                )

                # Multi-signal non-canonical domain 'robotics' (>= 2 insights/items) SHOULD create dynamic domain
                session.add_all(
                    [
                        ConversationInsightORM(
                            id="ins-rob-1",
                            conversation_id=c1.id,
                            message_id=m1.id,
                            source_role="user",
                            insight_type="project",
                            domain="robotics",
                            title="Project: ROS2 Navigation",
                            summary="Built ROS2 navigation stack.",
                            source_hash="robhash1",
                            confidence=0.8,
                            created_at=now,
                        ),
                        ConversationInsightORM(
                            id="ins-rob-2",
                            conversation_id=c2.id,
                            message_id=m2.id,
                            source_role="user",
                            insight_type="project",
                            domain="robotics",
                            title="Project: Kinematics Controller",
                            summary="Implemented inverse kinematics.",
                            source_hash="robhash2",
                            confidence=0.82,
                            created_at=now,
                        ),
                        # FastAPI project insight to corroborate skill across a 2nd independent conversation
                        ConversationInsightORM(
                            id="ins-fapi-2",
                            conversation_id=c2.id,
                            message_id=m2.id,
                            source_role="user",
                            insight_type="project",
                            domain="software_engineering",
                            title="Project: FastAPI Agent Server",
                            summary="Built FastAPI SSE streaming backend for Ruru.",
                            source_hash="fapihash1",
                            confidence=0.88,
                            created_at=now,
                        ),
                    ]
                )

            # Explicit FastAPI skill from conversation c1
            await self.pm.upsert_personal_knowledge(
                CandidateKnowledge(
                    key="software_engineering.expertise.fastapi",
                    category="domain_expertise",
                    domain="software_engineering",
                    title="FastAPI Backend",
                    value="FastAPI",
                    content="Works professionally with FastAPI backend architecture.",
                    scope="domain",
                ),
                conversation_id=c1.id,
                message_id=m1.id,
                source_type="explicit_user_statement",
                source_role="user",
            )

            report = await self.consolidator.consolidate_all(record_version=True)
            self.assertGreaterEqual(report.dynamic_domains_created, 1)
            self.assertGreaterEqual(report.expertise_promotions, 1)

            async with self.db.session() as session:
                rob = await session.get(DomainProfileORM, "robotics")
                self.assertIsNotNone(rob)
                assert rob is not None
                self.assertTrue(rob.is_dynamic)
                garden = await session.get(DomainProfileORM, "gardening")
                self.assertIsNone(garden)

            # Parent-child relationships
            self.assertEqual(get_parent_domain("trading"), "finance")
            self.assertEqual(get_parent_domain("agentic_ai"), "ai_ml")
            se_prof = await self.mm.get_domain_profile("software_engineering")
            self.assertIsNotNone(se_prof)
            assert se_prof is not None
            self.assertEqual(se_prof.parent_domain, "technology")
            self.assertEqual(len(se_prof.projects), 1)
            self.assertEqual(se_prof.expertise[0].proficiency_tier, "expertise")

        asyncio.run(run())

    def test_duplicate_prevention_contradiction_flagging_and_domain_isolation(self) -> None:
        async def run() -> None:
            now = utc_now()
            async with self.db.session() as session:
                c1 = ConversationORM(
                    id="77777777-7777-4777-8777-777777777001",
                    title="Trading Chat",
                    created_at=now,
                    updated_at=now,
                    last_message_at=now,
                )
                c2 = ConversationORM(
                    id="88888888-8888-4888-8888-888888888002",
                    title="Followup Trading Chat",
                    created_at=now,
                    updated_at=now,
                    last_message_at=now,
                )
                session.add_all([c1, c2])
                await session.flush()
                session.add_all(
                    [
                        MessageORM(
                            id="msg-tr-1",
                            conversation_id=c1.id,
                            role="user",
                            content="I have 4 years of swing trading experience.",
                            sequence_number=1,
                            status="completed",
                            created_at=now,
                        ),
                        MessageORM(
                            id="msg-tr-2",
                            conversation_id=c2.id,
                            role="user",
                            content="I am a complete beginner and have never traded before.",
                            sequence_number=1,
                            status="completed",
                            created_at=now,
                        ),
                    ]
                )

            exp_cand = CandidateKnowledge(
                key="trading.experience",
                category="domain_experience",
                domain="trading",
                title="Trading Experience",
                value="4 years of swing trading experience",
                content="User has 4 years of swing trading experience.",
                scope="domain",
            )
            r1 = await self.pm.upsert_personal_knowledge(
                exp_cand,
                conversation_id="77777777-7777-4777-8777-777777777001",
                message_id="msg-tr-1",
                source_type="explicit_user_statement",
                source_role="user",
            )
            self.assertTrue(r1["updated"])

            # Reprocessing identical (message_id, content) MUST NOT inflate evidence_count
            r_dup = await self.pm.upsert_personal_knowledge(
                exp_cand,
                conversation_id="77777777-7777-4777-8777-777777777001",
                message_id="msg-tr-1",
                source_type="explicit_user_statement",
                source_role="user",
            )
            self.assertFalse(r_dup["updated"])
            self.assertEqual(r_dup["action"], "duplicate_skipped")

            # Add distinct software skill
            await self.pm.upsert_personal_knowledge(
                CandidateKnowledge(
                    key="software_engineering.expertise.typescript",
                    category="domain_expertise",
                    domain="software_engineering",
                    title="TypeScript",
                    value="TypeScript",
                    content="Builds React frontends in TypeScript.",
                    scope="domain",
                ),
                conversation_id="88888888-8888-4888-8888-888888888002",
                message_id="msg-tr-2",
                source_type="explicit_user_statement",
                source_role="user",
            )

            # Domain isolation check: trading prompt must NOT pull software_engineering/TypeScript
            pers = ResponsePersonalizer(self.pm, self.mm)
            self.assertEqual(detect_domain("How should I size a swing trading position?"), "trading")
            tr_guidance = await pers.build_guidance("How should I size a swing trading position?")
            self.assertNotIn("TypeScript", tr_guidance.prompt_addendum)
            self.assertIn("4 years", tr_guidance.prompt_addendum)

            # Contradictory claim triggers conflict review instead of silently overwriting
            contra_res = await self.pm.upsert_personal_knowledge(
                CandidateKnowledge(
                    key="trading.experience",
                    category="domain_experience",
                    domain="trading",
                    title="Trading Experience",
                    value="beginner, never traded before",
                    content="User says beginner and has never traded before.",
                    scope="domain",
                ),
                conversation_id="88888888-8888-4888-8888-888888888002",
                message_id="msg-tr-2",
                source_type="explicit_user_statement",
                source_role="user",
            )
            self.assertTrue(contra_res.get("conflict"))

            # Verify conflict preserved original content cleanly & flagged status='needs_review'
            all_know = await self.pm.list_personal_knowledge(include_archived=True)
            tr_item = next(k for k in all_know if k.key == "trading.experience")
            self.assertEqual(tr_item.status, "needs_review")
            self.assertEqual(tr_item.validation_status, "conflicting")
            self.assertIn("4 years", tr_item.content)

            # Verify restart persistence across fresh DatabaseManager instance
            await self.db.close()
            db2 = DatabaseManager(self.db_path)
            await db2.initialize()
            try:
                mm2 = MemoryManager(db2)
                se2 = await mm2.get_domain_profile("software_engineering")
                self.assertIsNotNone(se2)
                assert se2 is not None
                self.assertEqual(se2.expertise[0].value, "TypeScript")
            finally:
                await db2.close()

        asyncio.run(run())


class Part04EndpointsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self._tmp.name) / "api_part04.db"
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

    def test_domain_consolidate_and_single_domain_routes(self) -> None:
        with TestClient(self.app) as client:
            create_res = client.post(
                "/api/profile/knowledge",
                json={
                    "category": "domain_learning",
                    "domain": "digital_marketing",
                    "title": "Technical SEO",
                    "value": "Technical SEO",
                },
            )
            self.assertEqual(create_res.status_code, 201)
            self.assertEqual(create_res.json()["proficiency_tier"], "learning")

            cons_res = client.post("/api/profile/domains/consolidate")
            self.assertEqual(cons_res.status_code, 200)
            self.assertGreaterEqual(cons_res.json()["domains_processed"], 1)

            single_res = client.get("/api/profile/domains/digital_marketing")
            self.assertEqual(single_res.status_code, 200)
            body = single_res.json()
            self.assertEqual(body["parent_domain"], "business")
            self.assertEqual(len(body["learning_topics"]), 1)

            missing_res = client.get("/api/profile/domains/nonexistent_domain_xyz")
            self.assertEqual(missing_res.status_code, 404)


if __name__ == "__main__":
    unittest.main()
