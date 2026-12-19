"""Tests for configuration validation, error sanitization, rotating logging, and diagnostics."""

from __future__ import annotations

import logging
import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.core.errors import sanitize_error_message
from app.core.logging_config import (
    RedactingFilter,
    conversation_id_var,
    redact_sensitive_text,
    request_id_var,
)
from app.main import create_app


class ConfigErrorsLoggingTests(unittest.TestCase):
    def test_invalid_configuration_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            Settings(backend_port=70000)
        with self.assertRaises(ValidationError):
            Settings(ollama_request_timeout=-5)
        with self.assertRaises(ValidationError):
            Settings(agent_max_iterations=0)
        with self.assertRaises(ValidationError):
            Settings(default_timezone="Mars/Olympus")
        with self.assertRaises(ValidationError):
            Settings(brave_country="INDIA")
        with self.assertRaises(ValidationError):
            Settings(log_level="VERBOSE")
        with self.assertRaises(ValidationError):
            Settings(search_provider="paid_only")
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValidationError):
                Settings(database_path=tmpdir)

    def test_error_sanitization_strips_paths_and_tokens(self) -> None:
        raw = r"Failed reading C:\Users\alice\secret\file.db from https://ex.com/a?api_key=XYZ123&token=ABC"
        cleaned = sanitize_error_message(raw)
        self.assertNotIn(r"C:\Users\alice", cleaned)
        self.assertNotIn("XYZ123", cleaned)
        self.assertNotIn("ABC", cleaned)
        self.assertIn("[local-path]", cleaned)

    def test_log_redaction_filter_and_correlation_ids(self) -> None:
        secret = "BSA_SUPER_SECRET_TOKEN_987654"
        msg = redact_sensitive_text(
            f"GET https://api.search.brave.com?q=news&token=abc123 X-Subscription-Token={secret}",
            [secret],
        )
        self.assertNotIn("abc123", msg)
        self.assertNotIn(secret, msg)

        flt = RedactingFilter(extra_secrets=[secret])
        rec = logging.LogRecord("app.test", logging.INFO, __file__, 1, f"key={secret}", (), None)
        flt.filter(rec)
        self.assertNotIn(secret, rec.msg)

        t1 = conversation_id_var.set("conv-1234567890")
        t2 = request_id_var.set("req-abcdef12345")
        try:
            self.assertEqual(conversation_id_var.get(), "conv-1234567890")
            self.assertEqual(request_id_var.get(), "req-abcdef12345")
        finally:
            conversation_id_var.reset(t1)
            request_id_var.reset(t2)

    def test_health_diagnostics_and_global_validation_error_format(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            os.environ["DATABASE_PATH"] = str(Path(tmpdir) / "diag.db")
            os.environ["LOG_DIR"] = str(Path(tmpdir) / "logs")
            os.environ["BROWSER_ENABLED"] = "false"
            os.environ["SEARCH_PROVIDER"] = "free"
            os.environ["BRAVE_SEARCH_API_KEY"] = ""
            get_settings.cache_clear()
            try:
                app = create_app()
                with TestClient(app) as client:
                    h = client.get("/api/health")
                    self.assertEqual(h.status_code, 200)
                    hd = h.json()
                    self.assertEqual(hd["browser_enabled"], False)
                    self.assertEqual(hd["browser_available"], False)
                    self.assertEqual(hd["browser_status"], "disabled_by_backend")

                    diag = client.get("/api/diagnostics")
                    self.assertEqual(diag.status_code, 200)
                    dd = diag.json()
                    self.assertEqual(dd["backend"]["status"], "ok")
                    self.assertTrue(dd["sqlite"]["accessible"])
                    self.assertTrue(dd["sqlite"]["wal_enabled"])
                    self.assertTrue(dd["sqlite"]["foreign_keys_enabled"])
                    self.assertEqual(dd["sqlite"]["schema_version"], 11)
                    self.assertEqual(dd["brave"]["provider"], "free_open_search")
                    self.assertTrue(dd["brave"]["available"])
                    self.assertEqual(dd["brave"]["status"], "available")
                    self.assertNotIn("api_key", dd["brave"])
                    self.assertEqual(dd["browser"]["status"], "disabled_by_backend")
                    self.assertFalse(dd["browser"]["operational"])

                    bad_uuid = client.get("/api/conversations/not-a-uuid")
                    self.assertEqual(bad_uuid.status_code, 400)
                    err_body = bad_uuid.json()
                    self.assertIn("detail", err_body)
                    self.assertEqual(err_body["error"]["code"], "bad_request")
            finally:
                for key in ("DATABASE_PATH", "LOG_DIR", "BROWSER_ENABLED", "SEARCH_PROVIDER", "BRAVE_SEARCH_API_KEY"):
                    os.environ.pop(key, None)
                get_settings.cache_clear()


if __name__ == "__main__":
    unittest.main()
