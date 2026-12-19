"""Tests for SQLite persistence, migrations, conversations API, and Part 7 settings enforcement."""

from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from sqlalchemy import select, text

from app.agent.agent_models import AgentChatRequest, ToolCallRequest
from app.agent.execution_context import ExecutionContext, SessionContextManager
from app.agent.orchestrator import AgentOrchestrator
from app.agent.tool_executor import ToolExecutor
from app.agent.tool_registry import create_default_tool_registry
from app.config import get_settings
from app.db.database import DatabaseManager
from app.db.models import SchemaMigrationORM
from app.db.repository import ConversationRepository
from app.db.settings_repository import SettingsRepository
from app.main import create_app
from app.research.brave_search import BraveSearchProvider
from app.research.store import ResearchStore
from app.research.webpage_reader import WebpageReader
from app.schemas.settings import AppSettingsUpdateRequest, EffectiveResearchSettings


class DatabaseAndSettingsTests(unittest.IsolatedAsyncioTestCase):
    async def test_sqlite_pragmas_migrations_transactions_and_concurrency(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db = DatabaseManager(Path(tmpdir) / "db_suite.db")
            await db.initialize()
            try:
                async with db.session() as s:
                    self.assertEqual((await s.execute(text("PRAGMA foreign_keys"))).scalar_one(), 1)
                    self.assertEqual(str((await s.execute(text("PRAGMA journal_mode"))).scalar_one()).lower(), "wal")
                    versions = (await s.execute(select(SchemaMigrationORM.version))).scalars().all()
                    self.assertEqual(versions, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])

                repo = ConversationRepository(db)
                cid = (await repo.create_conversation())["id"]
                await repo.append_user_message(cid, "Q1", request_id="dup-1")
                dup_msg, is_dup, _ = await repo.append_user_message(cid, "Q1", request_id="dup-1")
                self.assertTrue(is_dup)

                await repo.append_assistant_message(
                    cid,
                    content="Answer referencing [1].",
                    status="completed",
                    sources=[
                        {
                            "source_id": "src_1",
                            "citation_number": 1,
                            "title": "Sample Article",
                            "url": "https://93.184.216.35/art",
                            "publisher": "Example Daily",
                            "fetch_status": "fetched",
                            "fetch_method": "http",
                            "browser_rendered": False,
                            "classification": "independent_reporting",
                        }
                    ],
                )
                detail = await repo.get_conversation_detail(cid)
                self.assertEqual(len(detail["messages"]), 2)
                self.assertEqual(len(detail["messages"][1]["citations"]), 1)

                # Rollback safety
                import uuid as _uuid
                with self.assertRaises(RuntimeError):
                    async with db.session() as s:
                        from app.db.models import ConversationORM
                        s.add(ConversationORM(id=str(_uuid.uuid4()), title="SHOULD_ROLLBACK"))
                        await s.flush()
                        raise RuntimeError("boom")
                all_titles = [c["title"] for c in await repo.list_conversations()]
                self.assertNotIn("SHOULD_ROLLBACK", all_titles)

                # Settings snapshot isolation across concurrent runs
                settings_repo = SettingsRepository(db)
                await settings_repo.update_settings(AppSettingsUpdateRequest(research_mode="always_research"))
                observed_modes: dict[str, list[str]] = {}
                req1_in_flight = asyncio.Event()
                settings_flipped = asyncio.Event()

                class ConcOllama:
                    def resolve_model(self, m=None):
                        return m or "qwen2.5:7b"

                    async def chat_step(self, messages, tools=None, **kwargs):
                        q = messages[-1]["content"]
                        names = [t["function"]["name"] for t in (tools or [])]
                        if q == "First":
                            observed_modes["first"] = names
                            req1_in_flight.set()
                            await settings_flipped.wait()
                        elif q == "Second":
                            observed_modes["second"] = names
                        return {"model": "qwen2.5:7b", "message": {"role": "assistant", "content": "OK", "tool_calls": []}}

                reg = create_default_tool_registry(
                    BraveSearchProvider(
                        api_key="m",
                        transport=httpx.MockTransport(
                            lambda _req: httpx.Response(
                                200,
                                json={"type": "search", "web": {"results": []}},
                            )
                        ),
                    ),
                    WebpageReader(),
                )
                orch = AgentOrchestrator(
                    ollama_service=ConcOllama(),  # type: ignore[arg-type]
                    tool_registry=reg,
                    tool_executor=ToolExecutor(reg),
                    session_manager=SessionContextManager(repository=repo),
                    settings_loader=settings_repo.get_effective_settings,
                    enable_fallback_reading=False,
                    enable_grounding_review=False,
                )
                c1 = (await repo.create_conversation())["id"]
                c2 = (await repo.create_conversation())["id"]

                async def run1():
                    return [e async for e in orch.run_stream(AgentChatRequest(conversation_id=c1, message="First"))]

                async def run2():
                    await req1_in_flight.wait()
                    await settings_repo.update_settings(AppSettingsUpdateRequest(research_mode="local_only"))
                    settings_flipped.set()
                    return [e async for e in orch.run_stream(AgentChatRequest(conversation_id=c2, message="Second"))]

                ev1, ev2 = await asyncio.gather(run1(), run2())
                self.assertEqual(next(e for e in ev1 if e["type"] == "start")["research_mode"], "always_research")
                self.assertEqual(next(e for e in ev2 if e["type"] == "start")["research_mode"], "local_only")
                self.assertIn("search_news", observed_modes["first"])
                self.assertNotIn("search_news", observed_modes["second"])
            finally:
                await db.close()

    def test_settings_rest_persistence_across_restart(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            os.environ["DATABASE_PATH"] = str(Path(tmpdir) / "settings_rest.db")
            os.environ["LOG_DIR"] = str(Path(tmpdir) / "logs")
            os.environ["BROWSER_ENABLED"] = "false"
            get_settings.cache_clear()
            try:
                with TestClient(create_app()) as c1:
                    r = c1.patch(
                        "/api/settings",
                        json={"research_mode": "local_only", "timezone": "America/New_York", "default_search_results": 3},
                    )
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(c1.patch("/api/settings", json={"timezone": "Bad/Zone"}).status_code, 422)

                get_settings.cache_clear()
                with TestClient(create_app()) as c2:
                    loaded = c2.get("/api/settings").json()
                    self.assertEqual(loaded["research_mode"], "local_only")
                    self.assertEqual(loaded["timezone"], "America/New_York")
                    self.assertEqual(loaded["default_search_results"], 3)
                    reset = c2.post("/api/settings/reset").json()
                    self.assertEqual(reset["research_mode"], "auto")
                    self.assertEqual(reset["timezone"], "Asia/Kolkata")
            finally:
                for key in ("DATABASE_PATH", "LOG_DIR", "BROWSER_ENABLED"):
                    os.environ.pop(key, None)
                get_settings.cache_clear()


if __name__ == "__main__":
    unittest.main()
