"""Tests for Part 02: Central Ruru identity, persistent Srivan identity, prompt unification, and compatibility."""

from __future__ import annotations

import inspect
import json
import os
import tempfile
import unittest
import uuid
from pathlib import Path
from typing import Any

from app.agent.agent_models import AgentChatRequest
from app.agent.execution_context import SessionContextManager
from app.agent.orchestrator import AgentOrchestrator
from app.agent.prompts import (
    AGENT_SYSTEM_PROMPT,
    LOCAL_ONLY_SYSTEM_PROMPT,
    build_agent_system_prompt,
)
from app.agent.tool_executor import ToolExecutor
from app.agent.tool_registry import create_default_tool_registry
from app.core.identity import build_identity_system_block, ensure_unified_system_message, get_configured_identity
from app.db.database import DatabaseManager
from app.db.repository import ConversationRepository, normalize_session_to_uuid
from app.personalization.explicit_fact_extractor import extract_explicit_personal_facts
from app.personalization.memory_manager import MemoryManager
from app.personalization.pattern_extractor import PatternExtractor
from app.personalization.personalizer import ResponsePersonalizer
from app.personalization.profile_manager import ProfileManager
from app.research.free_search import FreeSearchProvider
from app.research.grounding import GROUNDING_REVIEW_SYSTEM_PROMPT
from app.research.webpage_reader import WebpageReader
from app.schemas.chat import ChatMessage
from app.schemas.settings import EffectiveResearchSettings
from app.services.ollama_service import DEFAULT_SYSTEM_PROMPT, OllamaService, _prepare_messages


class _CapturingOllama:
    """Mock OllamaService capturing all prompts sent across conversations."""

    def __init__(self) -> None:
        self.calls: list[list[dict[str, Any]]] = []

    def resolve_model(self, model: str | None = None) -> str:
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
        self.calls.append(messages)
        return {
            "model": model or "qwen2.5:7b",
            "message": {
                "role": "assistant",
                "content": "Hello Srivan, I am Ruru, your Personal Cognitive Digital Twin.",
            },
        }


class _MockContaminatedExtractionOllama:
    """Mock Ollama proposing assistant identity contamination as a user trait."""

    async def chat_step(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        timeout_override: float | None = None,
    ) -> dict[str, Any]:
        return {
            "model": model or "qwen2.5:7b",
            "message": {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "observations": [
                            {
                                "slug": "identity",
                                "category": "identity",
                                "label": "Identifies as Ruru",
                                "description": "User is Personal Cognitive Digital Twin Ruru.",
                                "domains": ["general"],
                            },
                            {
                                "slug": "legacy_bot",
                                "category": "identity",
                                "label": "Identifies as Local News AI",
                                "description": "Assistant self-introduction.",
                                "domains": ["general"],
                            },
                        ],
                        "personal_knowledge": [
                            {
                                "key": "user.name",
                                "category": "identity",
                                "domain": "general",
                                "title": "User Name",
                                "value": "Ruru",
                                "content": "The user's name is Ruru.",
                                "scope": "global",
                            }
                        ],
                    }
                ),
            },
        }


class RuruIdentityTests(unittest.IsolatedAsyncioTestCase):
    def test_central_identity_and_prompt_unification(self) -> None:
        ident = get_configured_identity()
        self.assertEqual(ident.assistant_name, "Ruru")
        self.assertEqual(ident.assistant_role, "Personal Cognitive Digital Twin")
        self.assertEqual(ident.user_name, "Srivan")

        id_block = build_identity_system_block(ident)
        self.assertIn("You are Ruru", id_block)
        self.assertIn("Srivan", id_block)
        self.assertIn("Personal Cognitive Digital Twin", id_block)

        # No active system prompt should declare itself as Local News AI or Meridian
        for prompt_text in (
            AGENT_SYSTEM_PROMPT,
            LOCAL_ONLY_SYSTEM_PROMPT,
            DEFAULT_SYSTEM_PROMPT,
            GROUNDING_REVIEW_SYSTEM_PROMPT,
            build_agent_system_prompt(EffectiveResearchSettings(research_mode="auto")),
            build_agent_system_prompt(EffectiveResearchSettings(research_mode="always_research")),
            build_agent_system_prompt(
                EffectiveResearchSettings(research_mode="local_only"),
                current_info_requested_in_local_mode=True,
            ),
        ):
            self.assertIn("Ruru", prompt_text)
            self.assertNotIn("You are Local News AI", prompt_text)
            self.assertNotIn("You are Meridian", prompt_text)
            self.assertNotIn("Ask Meridian", prompt_text)

        # Functional differences preserved
        local_p = build_agent_system_prompt(
            EffectiveResearchSettings(research_mode="local_only"),
            current_info_requested_in_local_mode=True,
        )
        self.assertIn("Local Only mode", local_p)
        auto_p = build_agent_system_prompt(EffectiveResearchSettings(research_mode="auto"))
        self.assertIn("read_webpage", auto_p)

        # Preserve latest complete-code-generation & Web Preview prompt/budget improvements
        self.assertIn("Interactive UI & Code Generation", auto_p)
        self.assertIn("live interactive preview", local_p.lower())
        for method in (
            OllamaService.chat_once,
            OllamaService.stream_chat,
            OllamaService.chat_step,
            OllamaService.stream_chat_step,
        ):
            self.assertIn('"num_predict": 3072', inspect.getsource(method))

        # Single unified system message invariant & user/assistant order preservation
        prepared = _prepare_messages(
            [
                ChatMessage(role="system", content="Be concise."),
                ChatMessage(role="user", content="First question"),
                ChatMessage(role="assistant", content="First reply"),
                ChatMessage(role="user", content="Second question"),
            ],
            confirmed_user_name="Srivan",
        )
        sys_msgs = [m for m in prepared if m["role"] == "system"]
        self.assertEqual(len(sys_msgs), 1)
        self.assertIn("You are Ruru", sys_msgs[0]["content"])
        self.assertIn("Srivan", sys_msgs[0]["content"])
        self.assertIn("Be concise.", sys_msgs[0]["content"])
        self.assertEqual([m["role"] for m in prepared], ["system", "user", "assistant", "user"])

        # Direct ensure_unified_system_message without system input creates 1 leading system message
        unified_empty = ensure_unified_system_message([{"role": "user", "content": "Hi"}])
        self.assertEqual([m["role"] for m in unified_empty], ["system", "user"])

    async def test_new_conversations_restart_persistence_and_legacy_compatibility(self) -> None:
        # Backward compatibility: UUIDv5 namespace must remain 'local-news-ai:'
        expected_legacy_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, "local-news-ai:legacy-session-1"))
        self.assertEqual(normalize_session_to_uuid("legacy-session-1"), expected_legacy_uuid)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_path = Path(tmpdir) / "ruru_identity.db"

            # Phase 1: Fresh DB should seed Srivan & respond in two independent conversations
            db1 = DatabaseManager(db_path)
            await db1.initialize()
            try:
                repo1 = ConversationRepository(db1)
                # Store a pre-existing legacy conversation with messages to ensure untouched retrieval
                legacy_conv = await repo1.create_conversation(
                    conversation_id=expected_legacy_uuid, title="Historical Chat"
                )
                await repo1.append_user_message(legacy_conv["id"], "Historical prompt")
                await repo1.append_assistant_message(
                    legacy_conv["id"], content="Historical answer", status="completed"
                )

                pm1 = ProfileManager(db1)
                await pm1.ensure_seeded()
                mm1 = MemoryManager(db1, repo1)
                personalizer1 = ResponsePersonalizer(pm1, mm1)
                sm1 = SessionContextManager(repository=repo1)
                mock_ollama1 = _CapturingOllama()
                registry1 = create_default_tool_registry(
                    search_provider=FreeSearchProvider(),
                    webpage_reader=WebpageReader(),
                )

                async def auto_settings() -> EffectiveResearchSettings:
                    return EffectiveResearchSettings(research_mode="local_only", timezone="Asia/Kolkata")

                orch1 = AgentOrchestrator(
                    ollama_service=mock_ollama1,  # type: ignore[arg-type]
                    tool_registry=registry1,
                    tool_executor=ToolExecutor(registry=registry1),
                    session_manager=sm1,
                    enable_grounding_review=False,
                    settings_loader=auto_settings,
                    personalizer=personalizer1,
                )

                for conv_id in ("new-chat-alpha", "new-chat-beta"):
                    evs = [
                        ev
                        async for ev in orch1.run_stream(
                            AgentChatRequest(conversation_id=conv_id, message="Who are you and who am I?")
                        )
                    ]
                    self.assertTrue(any(e.get("type") == "start" for e in evs))
                    self.assertTrue(any(e.get("type") == "token" for e in evs))
                    self.assertTrue(any(e.get("type") == "done" for e in evs))

                self.assertEqual(len(mock_ollama1.calls), 2)
                for sent_msgs in mock_ollama1.calls:
                    sys_msgs = [m for m in sent_msgs if m["role"] == "system"]
                    self.assertEqual(len(sys_msgs), 1)
                    self.assertIn("You are Ruru", sys_msgs[0]["content"])
                    self.assertIn("User Name: Srivan", sys_msgs[0]["content"])
                    self.assertNotIn("You are Local News AI", sys_msgs[0]["content"])

                # Regression check on tools list
                self.assertEqual(
                    registry1.list_names(),
                    ["calculate", "get_current_datetime", "get_weather", "read_webpage", "search_news", "search_web"],
                )
            finally:
                await db1.close()

            # Phase 2: Simulated restart — new DB instance, verify Srivan + legacy history remain intact
            db2 = DatabaseManager(db_path)
            await db2.initialize()
            try:
                repo2 = ConversationRepository(db2)
                detail = await repo2.get_conversation_detail(expected_legacy_uuid)
                self.assertEqual(len(detail["messages"]), 2)
                self.assertEqual(detail["messages"][0]["content"], "Historical prompt")

                pm2 = ProfileManager(db2)
                mm2 = MemoryManager(db2, repo2)
                self.assertEqual(await mm2.get_confirmed_user_name(), "Srivan")
                personalizer2 = ResponsePersonalizer(pm2, mm2)
                sm2 = SessionContextManager(repository=repo2)
                mock_ollama2 = _CapturingOllama()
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
                evs_after = [
                    ev
                    async for ev in orch2.run_stream(
                        AgentChatRequest(conversation_id="new-chat-gamma", message="Hello Ruru!")
                    )
                ]
                self.assertTrue(any(e.get("type") == "done" for e in evs_after))
                sys_after = mock_ollama2.calls[0][0]["content"]
                self.assertIn("You are Ruru", sys_after)
                self.assertIn("User Name: Srivan", sys_after)
            finally:
                await db2.close()

    async def test_identity_contamination_protection(self) -> None:
        # 1. Explicit extractor never assigns assistant self-names as user.name
        facts = extract_explicit_personal_facts("Your name is Ruru, my name is Srivan.")
        name_facts = [f for f in facts if f.key == "user.name"]
        self.assertEqual(len(name_facts), 1)
        self.assertEqual(name_facts[0].value, "Srivan")

        facts_ruru_only = extract_explicit_personal_facts("Call me Ruru.")
        self.assertFalse(any(f.key == "user.name" for f in facts_ruru_only))

        # 2. PatternExtractor filters out assistant-identity claims from observations and personal_knowledge
        extractor = PatternExtractor(_MockContaminatedExtractionOllama())  # type: ignore[arg-type]
        result = await extractor.extract(
            user_message="Who are you?",
            assistant_message="I am Ruru, your Personal Cognitive Digital Twin.",
            domain="general",
            existing_slugs=[],
        )
        self.assertEqual(result.observations, [])
        self.assertEqual(result.personal_knowledge, [])

    @unittest.skipUnless(
        os.environ.get("RUN_LIVE_TESTS") == "1",
        "Set RUN_LIVE_TESTS=1 to run live Ollama Qwen Ruru identity check.",
    )
    async def test_live_qwen_recognizes_ruru_and_srivan(self) -> None:
        ollama = OllamaService(
            base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
            default_model=os.environ.get("OLLAMA_MODEL", "qwen3.5:4b"),
        )
        resp = await ollama.chat_once(
            messages=[ChatMessage(role="user", content="What is your name and what is my name?")],
            temperature=0.1,
            confirmed_user_name="Srivan",
        )
        reply_lower = resp.message.content.lower()
        self.assertIn("ruru", reply_lower)
        self.assertIn("srivan", reply_lower)
