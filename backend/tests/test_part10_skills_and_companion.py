"""Part 10 verification tests: Skill Registry, Permissions, Windows Companion, Audit Logs & Emergency Stop."""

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

from app.companion.service import CompanionActionError, CompanionAuthError, WindowsLocalCompanion  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db.database import DatabaseManager  # noqa: E402
from app.dependencies import (  # noqa: E402
    _cached_database_manager,
    _cached_learning_manager,
    _cached_pcm_engine,
    _cached_session_manager,
    _cached_skill_governance,
)
from app.main import create_app  # noqa: E402
from app.skills.governance import SkillGovernanceEngine, build_full_skill_registry  # noqa: E402


class Part10SkillsAndCompanionTests(unittest.TestCase):
    def test_companion_security_fs_sandbox_approvals_emergency_stop_and_audit(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
                root = Path(tmpdir)
                workspace = root / "workspace"
                workspace.mkdir()
                (workspace / ".env").write_text("SECRET_TOKEN=supersecret\n", encoding="utf-8")

                # Non-loopback host MUST be rejected
                with self.assertRaises(CompanionAuthError):
                    WindowsLocalCompanion(host="0.0.0.0")

                companion = WindowsLocalCompanion(
                    enabled=True,
                    host="127.0.0.1",
                    port=8765,
                    auth_token="local-secret-token",
                    screenshot_dir=root / "screens",
                )
                with self.assertRaises(CompanionAuthError):
                    await companion.get_status(token="wrong-token")
                st = await companion.get_status(token="local-secret-token")
                self.assertTrue(st["connected"])
                self.assertTrue(st["auth_protected"])
                with self.assertRaises(CompanionActionError):
                    await companion.launch_app(token="local-secret-token", app_name="powershell_evil")

                db = DatabaseManager(root / "part10.db")
                await db.initialize()
                try:
                    reg = build_full_skill_registry(workspace_root=workspace, companion=companion)
                    gov = SkillGovernanceEngine(db=db, registry=reg, companion=companion)

                    # 1. Path traversal & .env protection
                    trav = await gov.execute_skill(skill_id="fs_read_file", arguments={"path": "../outside.txt"})
                    self.assertEqual(trav["status"], "error")
                    env_read = await gov.execute_skill(skill_id="fs_read_file", arguments={"path": ".env"})
                    self.assertEqual(env_read["status"], "error")

                    # 2. Moderate write + edit + read + dev syntax check inside harmless workspace
                    wr = await gov.execute_skill(
                        skill_id="fs_write_file",
                        arguments={"path": "sample.py", "content": "x = 1\n", "overwrite": True},
                    )
                    self.assertEqual(wr["status"], "success")
                    self.assertEqual(wr["files_modified"], ["sample.py"])

                    ed = await gov.execute_skill(
                        skill_id="fs_edit_file",
                        arguments={"path": "sample.py", "target": "x = 1", "replacement": "x = 42"},
                    )
                    self.assertEqual(ed["status"], "success")

                    syn = await gov.execute_skill(
                        skill_id="dev_run_safe_command",
                        arguments={"command_key": "python_syntax_check", "target_path": "sample.py"},
                    )
                    self.assertEqual(syn["status"], "success")
                    self.assertTrue(syn["output"]["passed"])

                    # 3. Deterministic tabular analysis & productivity draft
                    tbl = await gov.execute_skill(
                        skill_id="data_analyze_table",
                        arguments={
                            "data_format": "csv",
                            "raw_data": "dept,spend\neng,100\neng,200\nsales,50\n",
                            "numeric_column": "spend",
                            "group_by": "dept",
                        },
                    )
                    self.assertEqual(tbl["status"], "success")
                    self.assertEqual(tbl["output"]["numeric_stats"]["mean"], 116.6667)

                    # 4. High-risk fs_delete_file WITHOUT approval -> blocked with approval_required
                    del_req = await gov.execute_skill(skill_id="fs_delete_file", arguments={"path": "sample.py"})
                    self.assertEqual(del_req["status"], "approval_required")
                    self.assertTrue((workspace / "sample.py").exists())
                    app_id = del_req["approval_id"]

                    # Approve explicitly, then execute -> succeeds!
                    await gov.decide_approval(app_id, decision="approved", note="Verified safe test cleanup")
                    del_ok = await gov.execute_skill(
                        skill_id="fs_delete_file",
                        arguments={"path": "sample.py"},
                        approval_id=app_id,
                    )
                    self.assertEqual(del_ok["status"], "success")
                    self.assertFalse((workspace / "sample.py").exists())

                    # 5. External message never simulates delivery even after approval
                    ext_req = await gov.request_approval(
                        skill_id="external_send_message",
                        action_summary="Test email",
                        arguments={"channel": "email", "recipient": "a@b.com", "body": "Hi"},
                    )
                    await gov.decide_approval(ext_req["id"], decision="approved")
                    ext_res = await gov.execute_skill(
                        skill_id="external_send_message",
                        arguments={"channel": "email", "recipient": "a@b.com", "body": "Hi"},
                        approval_id=ext_req["id"],
                    )
                    self.assertFalse(ext_res["output"]["sent_externally"])

                    # 6. Emergency stop blocks moderate/high skills until reset; cancellation works
                    gov.trigger_emergency_stop()
                    stopped = await gov.execute_skill(
                        skill_id="fs_write_file",
                        arguments={"path": "blocked.txt", "content": "nope"},
                    )
                    self.assertEqual(stopped["status"], "blocked")
                    gov.reset_emergency_stop()

                    cancel_ev = asyncio.Event()
                    cancel_ev.set()
                    canc = await gov.execute_skill(
                        skill_id="fs_list_directory",
                        arguments={"path": "."},
                        cancel_event=cancel_ev,
                    )
                    self.assertEqual(canc["status"], "cancelled")

                    logs = await gov.list_audit_logs(limit=20)
                    self.assertGreaterEqual(len(logs), 6)
                finally:
                    await db.close()

        asyncio.run(run())

    def test_skills_rest_endpoints(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_file = Path(tmpdir) / "api_part10.db"
            prev_db = os.environ.get("DATABASE_PATH")
            prev_browser = os.environ.get("BROWSER_ENABLED")
            os.environ["DATABASE_PATH"] = str(db_file)
            os.environ["BROWSER_ENABLED"] = "false"
            get_settings.cache_clear()
            _cached_database_manager.cache_clear()
            _cached_session_manager.cache_clear()
            _cached_learning_manager.cache_clear()
            _cached_pcm_engine.cache_clear()
            _cached_skill_governance.cache_clear()
            try:
                app = create_app()
                with TestClient(app) as client:
                    sk = client.get("/api/skills")
                    self.assertEqual(sk.status_code, 200)
                    names = {item["skill_id"] for item in sk.json()}
                    self.assertIn("fs_read_file", names)
                    self.assertIn("companion_status", names)

                    cst = client.get("/api/skills/companion/status")
                    self.assertEqual(cst.status_code, 200)
                    self.assertTrue(cst.json()["auth_protected"])

                    es = client.post("/api/skills/emergency-stop")
                    self.assertEqual(es.status_code, 200)
                    self.assertTrue(es.json()["emergency_stopped"])

                    er = client.post("/api/skills/emergency-reset")
                    self.assertEqual(er.status_code, 200)
                    self.assertFalse(er.json()["emergency_stopped"])

                    aud = client.get("/api/skills/audit")
                    self.assertEqual(aud.status_code, 200)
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
                _cached_skill_governance.cache_clear()


if __name__ == "__main__":
    unittest.main()
