"""Live end-to-end tests against local Ollama (qwen2.5:7b) and real uvicorn restart.

Separated from mocked unit tests. Run explicitly via:
    RUN_LIVE_TESTS=1 python -m unittest tests.test_live_qwen_e2e
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path

import httpx

BACKEND_DIR = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable


def _start_uvicorn(port: int, db_path: Path, log_dir: Path) -> subprocess.Popen:
    env = os.environ.copy()
    env["DATABASE_PATH"] = str(db_path)
    env["LOG_DIR"] = str(log_dir)
    env["BROWSER_ENABLED"] = "true"
    proc = subprocess.Popen(
        [PYTHON_EXE, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(BACKEND_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"Uvicorn exited early:\n{out}")
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/api/health", timeout=2.0)
            if r.status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(0.4)
    proc.terminate()
    raise RuntimeError("Timed out starting uvicorn")


def _stop_uvicorn(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


@unittest.skipUnless(os.getenv("RUN_LIVE_TESTS") == "1", "Set RUN_LIVE_TESTS=1 to run live Ollama E2E tests.")
class LiveQwenEndToEndTests(unittest.TestCase):
    def test_live_qwen_modes_restart_diagnostics_and_timezone(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_path = Path(tmpdir) / "live_e2e.db"
            log_dir = Path(tmpdir) / "logs"
            p1 = _start_uvicorn(8111, db_path, log_dir)
            p2 = None
            try:
                base1 = "http://127.0.0.1:8111"
                with httpx.Client(base_url=base1, timeout=120.0) as c:
                    diag = c.get("/api/diagnostics")
                    self.assertEqual(diag.status_code, 200)
                    dd = diag.json()
                    self.assertTrue(dd["ollama"]["connected"], dd)
                    self.assertTrue(dd["ollama"]["model_available"], dd)
                    self.assertTrue(dd["sqlite"]["accessible"], dd)
                    self.assertTrue(dd["browser"]["playwright_installed"], dd)
                    self.assertTrue(dd["browser"]["chromium_installed"], dd)
                    self.assertTrue(dd["browser"]["browser_available"], dd)

                    # Set Local Only + America/New_York timezone
                    upd = c.patch(
                        "/api/settings",
                        json={"research_mode": "local_only", "timezone": "America/New_York"},
                    )
                    self.assertEqual(upd.status_code, 200)

                    conv_id = c.post("/api/conversations", json={}).json()["id"]
                    # Turn 1: Local tool calculate + timezone datetime check
                    r1 = self._stream_agent(c, conv_id, "Remember the keyword TITAN-42 and calculate 12 multiplied by 9.")
                    self.assertIsNotNone(r1["done"])
                    self.assertIn("calculate", r1["tools"])
                    self.assertIn("108", r1["answer"])

                    # Turn 2: Local Only current affairs refusal/honesty check
                    r2 = self._stream_agent(c, conv_id, "What is today's breaking news in India?")
                    self.assertIsNotNone(r2["done"])
                    self.assertFalse(any(t in r2["tools"] for t in ("search_news", "search_web", "read_webpage")))
            finally:
                _stop_uvicorn(p1)

            # Restart Process 2 on same SQLite DB and verify persistence + history recovery
            p2 = _start_uvicorn(8112, db_path, log_dir)
            try:
                base2 = "http://127.0.0.1:8112"
                with httpx.Client(base_url=base2, timeout=120.0) as c:
                    s = c.get("/api/settings").json()
                    self.assertEqual(s["research_mode"], "local_only")
                    self.assertEqual(s["timezone"], "America/New_York")

                    convs = c.get("/api/conversations").json()
                    self.assertEqual(len(convs), 1)
                    cid = convs[0]["id"]
                    r3 = self._stream_agent(c, cid, "What keyword did I ask you to remember earlier?")
                    self.assertIn("TITAN-42", r3["answer"])

                    # Check rotating log exists
                    self.assertTrue((log_dir / "local_news_ai.log").exists())
            finally:
                _stop_uvicorn(p2)

    @staticmethod
    def _stream_agent(client: httpx.Client, conv_id: str, message: str) -> dict:
        tools, tokens = [], []
        done = None
        with client.stream(
            "POST",
            "/api/agent/chat",
            json={"conversation_id": conv_id, "message": message, "request_id": str(uuid.uuid4())},
        ) as r:
            assert r.status_code == 200, (r.status_code, r.read())
            for line in r.iter_lines():
                if line.startswith("data: "):
                    ev = json.loads(line[6:])
                    if ev["type"] == "tool_call":
                        tools.append(ev["tool_name"])
                    elif ev["type"] == "token":
                        tokens.append(ev["content"])
                    elif ev["type"] == "done":
                        done = ev
        return {"tools": tools, "answer": "".join(tokens).strip(), "done": done}


if __name__ == "__main__":
    unittest.main()
