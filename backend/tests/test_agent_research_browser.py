"""Unit and mocked integration tests for Agent, Research Policy, Browser, and SSRF controls."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

import httpx

from app.agent.agent_models import AgentChatRequest, ToolCallRequest
from app.agent.execution_context import ExecutionContext, SessionContextManager
from app.agent.orchestrator import AgentOrchestrator
from app.agent.tool_executor import ToolExecutor
from app.agent.tool_registry import create_default_tool_registry
from app.db.database import DatabaseManager
from app.db.repository import ConversationRepository
from app.research.brave_search import BraveSearchProvider
from app.research.browser_reader import BrowserReader
from app.research.dates import extract_mentioned_dates, get_local_time_context
from app.research.free_search import FreeSearchProvider, _is_valid_http_url
from app.research.grounding import compute_deterministic_verification_status
from app.research.policy import ResearchPolicyEngine
from app.research.safety import UnsafeURLError, validate_public_url
from app.research.store import ResearchStore
from app.research.webpage_reader import WebpageReader
from app.schemas.settings import EffectiveResearchSettings

STATIC_HTML = """<!doctype html>
<html>
  <head>
    <title>Static News Article</title>
    <meta property="og:site_name" content="Press Information Bureau" />
    <meta property="article:published_time" content="2026-12-16T07:00:00+05:30" />
    <link rel="canonical" href="https://93.184.216.35/official-release" />
  </head>
  <body>
    <article>
      <h1>Clean Transport Mission Update</h1>
      <p>On December 14, 2026, authorities approved 120 electric bus depots across urban transit corridors under the national mobility mission.</p>
      <p>Officials noted that commuter operations will begin next quarter across participating state transport undertakings.</p>
    </article>
  </body>
</html>"""

JS_SHELL = """<!doctype html>
<html>
  <head><title>JS Article</title></head>
  <body>
    <div id="root"></div>
    <noscript>Enable JavaScript.</noscript>
    <script>
      window.addEventListener("DOMContentLoaded", () => {
        document.getElementById("root").innerHTML =
          "<article><h1>JS Headline</h1><p>JavaScript rendered article body with detailed urban transit metrics verified via isolated Chromium context execution.</p></article>";
      });
    </script>
  </body>
</html>"""


class AgentResearchBrowserTests(unittest.IsolatedAsyncioTestCase):
    async def test_policy_dates_syndication_and_citation_isolation(self) -> None:
        policy = ResearchPolicyEngine()
        self.assertFalse(policy.evaluate_query("What is democracy?").requires_research)
        self.assertTrue(policy.evaluate_query("What happened in India today?").requires_research)
        self.assertEqual(policy.evaluate_query("What happened in India today?").preferred_search_tool, "search_news")

        tz_info = get_local_time_context("Asia/Kolkata")
        self.assertEqual(tz_info["utc_offset"], "+05:30")
        self.assertIn("2026-12-14", extract_mentioned_dates("Approved on December 14, 2026 in Delhi."))

        store = ResearchStore()
        sources = store.register_search_results(
            [
                {
                    "title": "Cabinet clears new battery grid incentives",
                    "url": "https://93.184.216.35/a",
                    "publisher": "reuters.com",
                    "published_at": "2026-12-16T06:00:00Z",
                },
                {
                    "title": "Cabinet clears new battery grid incentives",
                    "url": "https://93.184.216.35/b",
                    "publisher": "syndicated-daily.example",
                    "published_at": "2026-12-16T06:15:00Z",
                },
            ]
        )
        s1, s2 = sources[0], sources[1]
        store.mark_fetched(s1.source_id, title=s1.title, content="Wire report content." * 10, fetch_method="http")
        store.mark_fetched(s2.source_id, title=s2.title, content="Wire report content." * 10, fetch_method="http")
        self.assertEqual(store.independent_fetched_count(), 1)
        self.assertEqual(store.build_counts_summary()["syndicated"], 1)
        self.assertEqual(compute_deterministic_verification_status(store), "verified")

        # Cross-execution isolation: source from store cannot be read from an empty ResearchStore
        empty_ctx = ExecutionContext("other", "SYS", [], "q", research_store=ResearchStore())
        provider = BraveSearchProvider(api_key="mock")
        registry = create_default_tool_registry(provider, WebpageReader())
        executor = ToolExecutor(registry)
        miss = await executor.execute(
            ToolCallRequest(call_id="x1", name="read_webpage", raw_arguments={"source_id": s1.source_id}),
            context=empty_ctx,
        )
        self.assertFalse(miss.success)

    async def test_ssrf_and_browser_fallback_cleanup(self) -> None:
        for unsafe in ("http://127.0.0.1:8000/", "http://169.254.169.254/latest", "file:///C:/Windows/win.ini"):
            with self.assertRaises(UnsafeURLError):
                await validate_public_url(unsafe)

        async def route_fulfiller(route, req) -> bool:
            if str(req.url) == "https://93.184.216.35/js-page":
                await route.fulfill(status=200, content_type="text/html", body=JS_SHELL)
                return True
            if str(req.url) == "https://93.184.216.35/redir-local":
                await route.fulfill(status=302, headers={"Location": "http://127.0.0.1/admin"})
                return True
            return False

        def http_handler(req: httpx.Request) -> httpx.Response:
            if str(req.url).endswith("/static"):
                return httpx.Response(200, text=STATIC_HTML, headers={"content-type": "text/html"})
            return httpx.Response(200, text=JS_SHELL, headers={"content-type": "text/html"})

        br = BrowserReader(enabled=True, render_wait_ms=250, route_fulfiller=route_fulfiller)
        await br.startup()
        reader = WebpageReader(transport=httpx.MockTransport(http_handler))
        try:
            static_res = await reader.fetch_with_fallback("https://93.184.216.35/static", browser_reader=br)
            self.assertEqual(static_res["fetch_method"], "http")
            self.assertFalse(static_res["browser_rendered"])

            js_res = await reader.fetch_with_fallback("https://93.184.216.35/js-page", browser_reader=br)
            self.assertEqual(js_res["fetch_method"], "playwright")
            self.assertTrue(js_res["browser_rendered"])
            self.assertIn("isolated Chromium", js_res["content"])

            with self.assertRaises(Exception):
                await br.fetch_and_extract("https://93.184.216.35/redir-local")
            self.assertEqual(len(br._browser.contexts), 0)
        finally:
            await br.shutdown()

    async def test_agent_cancellation_and_max_iterations_and_db_interrupted(self) -> None:
        class LoopingOllama:
            def resolve_model(self, m=None):
                return m or "qwen2.5:7b"

            async def chat_step(self, **kwargs):
                return {
                    "model": "qwen2.5:7b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "loop", "function": {"name": "calculate", "arguments": {"operation": "add", "a": 1, "b": 2}}}
                        ],
                    },
                }

        registry = create_default_tool_registry()
        executor = ToolExecutor(registry)
        orch_loop = AgentOrchestrator(
            ollama_service=LoopingOllama(),  # type: ignore[arg-type]
            tool_registry=registry,
            tool_executor=executor,
            session_manager=SessionContextManager(),
            max_iterations=2,
            settings_loader=lambda: _async_val(EffectiveResearchSettings(research_mode="local_only")),
        )
        evs = [ev async for ev in orch_loop.run_stream(AgentChatRequest(conversation_id="loop-s", message="Add forever"))]
        self.assertEqual(evs[-1]["type"], "error")
        self.assertIn("maximum tool-call iterations", evs[-1]["error"].lower())

        # Mid-stream client disconnect persists interrupted turn cleanly in SQLite
        class StreamReadyOllama:
            def resolve_model(self, m=None):
                return m or "qwen2.5:7b"

            async def chat_step(self, **kwargs):
                return {
                    "model": "qwen2.5:7b",
                    "message": {"role": "assistant", "content": "Word1 Word2 Word3 Word4 Word5 Word6", "tool_calls": []},
                }

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db = DatabaseManager(Path(tmpdir) / "cancel.db")
            await db.initialize()
            try:
                repo = ConversationRepository(db)
                conv_id = (await repo.create_conversation())["id"]
                orch = AgentOrchestrator(
                    ollama_service=StreamReadyOllama(),  # type: ignore[arg-type]
                    tool_registry=registry,
                    tool_executor=executor,
                    session_manager=SessionContextManager(repository=repo),
                    settings_loader=lambda: _async_val(EffectiveResearchSettings(research_mode="local_only")),
                )
                seen_tokens = 0
                gen = orch.run_stream(AgentChatRequest(conversation_id=conv_id, message="Say six words"))
                async for ev in gen:
                    if ev["type"] == "token":
                        seen_tokens += 1
                        if seen_tokens == 1:
                            await gen.aclose()
                            break
                detail = await repo.get_conversation_detail(conv_id)
                self.assertEqual(detail["messages"][-1]["status"], "interrupted")
            finally:
                await db.close()

    def test_rejects_relative_go_urls_in_search_store_and_free_search(self) -> None:
        self.assertFalse(_is_valid_http_url("/go/v1/opaque-redirect"))
        self.assertFalse(_is_valid_http_url("https://www.bing.com/aclick?u=abc"))
        self.assertTrue(_is_valid_http_url("https://fivebooks.com/category/economics/finance/"))

        store = ResearchStore()
        stored = store.register_search_results(
            [
                {"title": "Broken Relative", "url": "/go/v1/AcKvGDJ"},
                {"title": "Empty Scheme", "url": "example.com/no-scheme"},
                {"title": "Valid Source", "url": "https://fivebooks.com/category/economics/finance/"},
            ]
        )
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0].url, "https://fivebooks.com/category/economics/finance/")

        # Simulate ddgs returning /go/v1/ on yahoo and falling back cleanly to auto/yandex
        import ddgs as ddgs_pkg

        calls: list[str | None] = []

        class _StubDDGS:
            def __init__(self, timeout: int = 8) -> None:
                self.timeout = timeout

            def text(self, query: str, **kwargs):  # type: ignore[no-untyped-def]
                backend = kwargs.get("backend")
                calls.append(backend)
                if backend == "yahoo":
                    return [{"href": "/go/v1/broken", "title": "Bad", "body": "skip"}]
                return [{"href": "https://fivebooks.com/best-finance/", "title": "Five Books", "body": "ok"}]

        orig_ddgs = ddgs_pkg.DDGS
        ddgs_pkg.DDGS = _StubDDGS  # type: ignore[misc]
        try:
            provider = FreeSearchProvider()
            out = provider._run_ddgs_text_sync(
                query="best finance books", region="in-en", timelimit=None, max_results=3
            )
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0]["href"], "https://fivebooks.com/best-finance/")
            self.assertIn("yahoo", calls)
            self.assertIn(None, calls)
        finally:
            ddgs_pkg.DDGS = orig_ddgs  # type: ignore[misc]


async def _async_val(val):
    return val


if __name__ == "__main__":
    unittest.main()
