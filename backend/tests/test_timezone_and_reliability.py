"""Tests for timezone propagation, network retries, and Ollama stream failure handling."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import httpx

from app.agent.agent_models import AgentChatRequest
from app.agent.execution_context import ExecutionContext, SessionContextManager
from app.agent.orchestrator import AgentOrchestrator
from app.agent.tool_executor import ToolExecutor
from app.agent.tool_registry import create_default_tool_registry
from app.research.brave_search import BraveSearchProvider, SearchProviderError
from app.research.free_search import FreeSearchProvider
from app.research.open_sources import search_research_papers, search_wikipedia
from app.research.grounding import build_evidence_bundle, review_grounded_answer
from app.research.policy import ResearchPlan
from app.research.safety import UnsafeURLError
from app.research.store import ResearchStore
from app.research.webpage_reader import WebpageHTTPStatusError, WebpageReader
from app.schemas.chat import ChatMessage
from app.schemas.settings import EffectiveResearchSettings
from app.services.ollama_service import OllamaService
from app.tools.system_tools import GetCurrentDatetimeInput, get_current_datetime


class TimezoneAndReliabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_timezone_consistent_across_tools_bundle_and_orchestrator(self) -> None:
        ny_settings = EffectiveResearchSettings(timezone="America/New_York", research_mode="auto")
        ctx = ExecutionContext(
            session_id="tz-s",
            system_prompt="SYS",
            prior_messages=[],
            user_message="What is the news today?",
            research_store=ResearchStore(),
            research_settings=ny_settings,
        )
        dt = get_current_datetime(GetCurrentDatetimeInput(), context=ctx)
        self.assertEqual(dt["timezone_name"], "America/New_York")

        bundle = build_evidence_bundle(
            user_question="Latest update",
            research_plan=ResearchPlan(
                category="current_affairs_news",
                requires_research=True,
                preferred_search_tool="search_news",
                min_full_text_sources=1,
                rationale="Unit test timezone check",
            ),
            research_store=ctx.research_store,
            timezone_name=ny_settings.timezone,
        )
        self.assertIn("America/New_York", bundle)

        observed_bundle_tzs: list[str] = []
        called_steps = 0

        class StubOllama:
            def resolve_model(self, m=None):
                return m or "qwen2.5:7b"

            async def chat_step(self, messages, tools=None, **kwargs):
                nonlocal called_steps
                called_steps += 1
                last_user = messages[-1]["content"]
                if "Full webpage evidence has now been retrieved" in last_user:
                    observed_bundle_tzs.append(last_user)
                    return {
                        "model": "qwen2.5:7b",
                        "message": {"role": "assistant", "content": "Verified update [src_1].", "tool_calls": []},
                    }
                if called_steps == 1:
                    return {
                        "model": "qwen2.5:7b",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": "c1", "function": {"name": "search_news", "arguments": {"query": "solar"}}}
                            ],
                        },
                    }
                # Try answering without read_webpage to trigger Guard 2!
                return {
                    "model": "qwen2.5:7b",
                    "message": {"role": "assistant", "content": "Draft without read", "tool_calls": []},
                }

        def brave_handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"type": "news", "results": [{"title": "Solar", "url": "https://93.184.216.35/s1"}]},
            )

        def http_handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                text="<html><body><article><h1>Solar</h1><p>Rural solar microgrids expanded cleanly with 100 MW capacity added today across districts.</p></article></body></html>",
                headers={"content-type": "text/html"},
            )

        provider = BraveSearchProvider(api_key="mock", transport=httpx.MockTransport(brave_handler))
        reader = WebpageReader(transport=httpx.MockTransport(http_handler))
        registry = create_default_tool_registry(provider, reader)
        orch = AgentOrchestrator(
            ollama_service=StubOllama(),  # type: ignore[arg-type]
            tool_registry=registry,
            tool_executor=ToolExecutor(registry),
            session_manager=SessionContextManager(),
            default_timezone="Asia/Kolkata",
            enable_grounding_review=False,
            settings_loader=lambda: _async_val(EffectiveResearchSettings(timezone="Europe/London")),
        )
        events = [
            ev
            async for ev in orch.run_stream(
                AgentChatRequest(conversation_id="tz-guard2", message="What happened in UK solar news today?")
            )
        ]
        done_ev = next(e for e in events if e["type"] == "done")
        self.assertEqual(done_ev["sources_count"], 1)
        self.assertTrue(observed_bundle_tzs and "Europe/London" in observed_bundle_tzs[0])

    async def test_brave_retries_transient_503_but_never_401(self) -> None:
        attempts_503 = 0

        def handler_503(_req: httpx.Request) -> httpx.Response:
            nonlocal attempts_503
            attempts_503 += 1
            if attempts_503 < 3:
                return httpx.Response(503, text="Service Unavailable")
            return httpx.Response(200, json={"type": "news", "results": [{"title": "Recovered", "url": "https://93.184.216.35/ok"}]})

        with patch("app.core.resilience.asyncio.sleep", return_value=None):
            p1 = BraveSearchProvider(api_key="k", transport=httpx.MockTransport(handler_503))
            res = await p1.search_news("test")
        self.assertEqual(attempts_503, 3)
        self.assertEqual(res[0]["title"], "Recovered")

        attempts_401 = 0

        def handler_401(_req: httpx.Request) -> httpx.Response:
            nonlocal attempts_401
            attempts_401 += 1
            return httpx.Response(401, text="Unauthorized")

        with patch("app.core.resilience.asyncio.sleep", return_value=None):
            p2 = BraveSearchProvider(api_key="bad", transport=httpx.MockTransport(handler_401))
            with self.assertRaises(SearchProviderError) as ctx:
                await p2.search_news("test")
        self.assertEqual(attempts_401, 1)
        self.assertEqual(ctx.exception.status_code, "authentication_failed")

    async def test_webpage_reader_retries_503_but_never_404_or_ssrf(self) -> None:
        attempts_503 = 0

        def html_503(_req: httpx.Request) -> httpx.Response:
            nonlocal attempts_503
            attempts_503 += 1
            if attempts_503 == 1:
                return httpx.Response(503, text="Busy")
            return httpx.Response(
                200,
                text="<html><body><article><h1>OK</h1><p>This is a full test article body exceeding two hundred and forty characters so HTTP extraction finishes without falling back to Chromium rendering during retry verification.</p></article></body></html>",
                headers={"content-type": "text/html"},
            )

        with patch("app.core.resilience.asyncio.sleep", return_value=None):
            reader = WebpageReader(transport=httpx.MockTransport(html_503))
            out = await reader.fetch_and_extract("https://93.184.216.35/retry")
        self.assertEqual(attempts_503, 2)
        self.assertIn("retry verification", out["content"])

        attempts_404 = 0

        def html_404(_req: httpx.Request) -> httpx.Response:
            nonlocal attempts_404
            attempts_404 += 1
            return httpx.Response(404, text="Not found")

        reader_404 = WebpageReader(transport=httpx.MockTransport(html_404))
        with self.assertRaises(WebpageHTTPStatusError):
            await reader_404.fetch_and_extract("https://93.184.216.35/missing")
        self.assertEqual(attempts_404, 1)

        with self.assertRaises(UnsafeURLError):
            await reader_404.fetch_and_extract("http://127.0.0.1:8000/secret")

    async def test_ollama_midstream_eof_emits_error_not_completion(self) -> None:
        async def mock_stream_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/chat":
                lines = json.dumps({"message": {"content": "Partial"}, "done": False}) + "\n"
                return httpx.Response(200, text=lines)
            return httpx.Response(404)

        svc = OllamaService(base_url="http://localhost:11434", default_model="qwen2.5:7b")
        with patch("httpx.AsyncClient", return_value=httpx.AsyncClient(transport=httpx.MockTransport(mock_stream_handler))):
            events = [
                ev async for ev in svc.stream_chat([ChatMessage(role="user", content="Hi")])
            ]
        self.assertEqual([e["type"] for e in events], ["token", "error"])
        self.assertIn("ended unexpectedly", events[-1]["error"].lower())

    async def test_free_search_provider_normalization_and_rss_fallback(self) -> None:
        rss_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            "<rss><channel><item>"
            "<title>India Clean Grid Update</title>"
            "<link>https://93.184.216.35/grid</link>"
            "<pubDate>Wed, 16 Dec 2026 09:00:00 GMT</pubDate>"
            "<source>Energy Herald</source>"
            "</item></channel></rss>"
        )
        p = FreeSearchProvider(
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=rss_xml))
        )
        with patch.object(p, "_run_ddgs_news_sync", return_value=[]):
            news = await p.search_news("clean grid", freshness="pd", count=3)
        self.assertEqual(len(news), 1)
        self.assertEqual(news[0]["title"], "India Clean Grid Update")
        self.assertEqual(news[0]["publisher"], "Energy Herald")
        self.assertEqual(news[0]["source_type"], "news")

        with patch.object(
            p,
            "_run_ddgs_text_sync",
            return_value=[{"title": "Official Portal", "href": "https://93.184.216.35/doc", "body": "Policy info"}],
        ):
            web = await p.search_web("policy portal", freshness="pw", count=2)
        self.assertEqual(len(web), 1)
        self.assertEqual(web[0]["url"], "https://93.184.216.35/doc")
        self.assertEqual(web[0]["source_type"], "web")

        st = await p.check_status(verify_live=False)
        self.assertTrue(st.available)
        self.assertEqual(st.status, "available")

    async def test_wikipedia_arxiv_openalex_and_channel_routing(self) -> None:
        def multi_handler(req: httpx.Request) -> httpx.Response:
            u = str(req.url)
            if "wikipedia.org" in u:
                if "list=search" in u:
                    return httpx.Response(200, json={"query": {"search": [{"title": "Inflation", "pageid": 42, "snippet": "Rise in prices"}]}})
                return httpx.Response(200, json={"query": {"pages": {"42": {"fullurl": "https://en.wikipedia.org/wiki/Inflation", "extract": "Inflation is a sustained increase in the general price level."}}}})
            if "arxiv.org" in u:
                return httpx.Response(
                    200,
                    text='<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><entry><title>Macro Model</title><id>https://arxiv.org/abs/2612.0001</id><summary>Inflation study abstract.</summary><published>2026-12-10T00:00:00Z</published></entry></feed>',
                )
            if "openalex.org" in u:
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "title": "Global Health Policy Outcomes",
                                "doi": "https://doi.org/10.1000/test",
                                "publication_date": "2026-11-01",
                                "abstract_inverted_index": {"Public": [0], "health": [1], "improves": [2]},
                                "primary_location": {"source": {"display_name": "Lancet Open"}},
                            }
                        ]
                    },
                )
            return httpx.Response(404)

        tr = httpx.MockTransport(multi_handler)
        wiki = await search_wikipedia("Inflation", count=2, transport=tr)
        self.assertEqual(len(wiki), 1)
        self.assertEqual(wiki[0]["source_type"], "wikipedia")
        self.assertIn("sustained increase", wiki[0]["description"])

        papers = await search_research_papers("health policy", count=4, transport=tr)
        self.assertEqual(len(papers), 2)
        self.assertTrue(all(item["source_type"] == "research" for item in papers))
        self.assertIn("Public health improves", papers[1]["description"])

        p = FreeSearchProvider(transport=tr)
        routed_wiki = await p.search_web("Inflation", source="wikipedia")
        self.assertEqual(routed_wiki[0]["url"], "https://en.wikipedia.org/wiki/Inflation")
        routed_research = await p.search_web("Inflation", source="research")
        self.assertEqual(len(routed_research), 2)

    async def test_webpage_reader_gracefully_caps_oversized_html(self) -> None:
        from app.research.webpage_reader import WebpageReader

        article = "<html><head><title>Large Finance Report</title></head><body><article><p>Global bond yields eased on cooling inflation data across major markets.</p></article>"
        padded = article + ("<!-- padding -->" * 4000) + "</body></html>"

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text=padded,
            )

        reader = WebpageReader(
            max_response_bytes=12_000,
            transport=httpx.MockTransport(handler),
        )
        extracted = await reader.fetch_and_extract("https://93.184.216.35/large-report")
        self.assertEqual(extracted["fetch_method"], "http")
        self.assertIn("Global bond yields eased", extracted["content"])
        self.assertEqual(extracted["title"], "Large Finance Report")

    async def test_live_weather_provider_locality_and_forecast(self) -> None:
        from app.research.weather import fetch_live_weather

        def weather_handler(request: httpx.Request) -> httpx.Response:
            u = str(request.url)
            if "nominatim.openstreetmap.org" in u:
                return httpx.Response(
                    200,
                    json=[
                        {
                            "lat": "12.9092",
                            "lon": "77.6531",
                            "display_name": "Harlur, Bengaluru, Karnataka, India",
                        }
                    ],
                )
            if "api.open-meteo.com" in u:
                return httpx.Response(
                    200,
                    json={
                        "timezone": "Asia/Kolkata",
                        "current_units": {"temperature_2m": "°C", "wind_speed_10m": "km/h"},
                        "current": {
                            "time": "2026-12-16T17:45",
                            "temperature_2m": 25.4,
                            "apparent_temperature": 26.0,
                            "relative_humidity_2m": 58,
                            "precipitation": 0.0,
                            "cloud_cover": 25,
                            "weather_code": 2,
                            "wind_speed_10m": 11.2,
                            "wind_direction_10m": 85,
                        },
                        "daily": {
                            "time": ["2026-12-16", "2026-12-17"],
                            "weather_code": [2, 1],
                            "temperature_2m_max": [27.5, 28.0],
                            "temperature_2m_min": [17.2, 16.9],
                            "precipitation_probability_max": [10, 5],
                        },
                        "hourly": {
                            "time": ["2026-12-16T06:00", "2026-12-16T12:00", "2026-12-16T17:00"],
                            "temperature_2m": [18.1, 26.2, 25.4],
                            "relative_humidity_2m": [82, 52, 58],
                            "wind_speed_10m": [6.5, 10.1, 11.2],
                            "precipitation_probability": [0, 5, 10],
                            "weather_code": [1, 2, 2],
                        },
                    },
                )
            return httpx.Response(404)

        data = await fetch_live_weather(
            "banglore Harlur area",
            transport=httpx.MockTransport(weather_handler),
        )
        self.assertIn("Harlur, Bengaluru", data["resolved_location"])
        self.assertEqual(data["temperature_c"], 25.4)
        self.assertEqual(data["condition"], "Partly cloudy")
        self.assertEqual(len(data["forecast_3day"]), 2)
        self.assertEqual(len(data["hourly_today"]), 3)
        self.assertTrue(data["hourly_today"][2]["is_current"])


async def _async_val(val):
    return val


if __name__ == "__main__":
    unittest.main()
