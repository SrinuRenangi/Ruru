"""Authenticated loopback Windows Local Companion service & native adapter."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import platform
import secrets
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_ALLOWLISTED_APPS: dict[str, list[str]] = {
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "explorer": ["explorer.exe"],
    "vscode": ["code"],
}


class CompanionAuthError(PermissionError):
    """Raised when companion authentication fails or non-loopback host is requested."""


class CompanionActionError(RuntimeError):
    """Raised when a Windows companion action fails or is disallowed."""


class WindowsLocalCompanion:
    """Loopback-secured Windows OS interaction adapter with explicit allowlists & token auth."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        host: str = "127.0.0.1",
        port: int = 8765,
        auth_token: str = "",
        screenshot_dir: Path | None = None,
    ) -> None:
        cleaned_host = (host or "127.0.0.1").strip().lower()
        if cleaned_host not in ("127.0.0.1", "localhost", "::1"):
            raise CompanionAuthError(
                f"Companion host '{cleaned_host}' rejected: only loopback addresses are permitted."
            )
        self.enabled = enabled
        self.host = cleaned_host
        self.port = port
        self._auth_token = auth_token.strip() or secrets.token_hex(24)
        self.screenshot_dir = screenshot_dir or (Path.cwd() / "data" / "screenshots")
        self._launched_pids: dict[int, str] = {}

    @property
    def auth_token_configured(self) -> bool:
        return bool(self._auth_token)

    def verify_token(self, provided_token: str | None) -> None:
        """Constant-time token check protecting all companion operations."""
        if not provided_token or not hmac.compare_digest(provided_token.strip(), self._auth_token):
            raise CompanionAuthError("Invalid or missing companion authentication token.")

    def issue_internal_token(self) -> str:
        """Return active loopback token exclusively for trusted backend caller."""
        return self._auth_token

    async def get_status(self, *, token: str | None = None) -> dict[str, Any]:
        """Return Windows companion health, active window, and capabilities."""
        if token is not None:
            self.verify_token(token)
        active_title = await asyncio.to_thread(self._read_active_window_sync)
        return {
            "enabled": self.enabled,
            "connected": self.enabled,
            "platform": platform.system(),
            "host": self.host,
            "port": self.port,
            "auth_protected": True,
            "active_window": active_title,
            "allowlisted_apps": sorted(_ALLOWLISTED_APPS.keys()),
            "screenshot_dir": str(self.screenshot_dir),
        }

    @staticmethod
    def _read_active_window_sync() -> str:
        if os.name != "nt":
            return ""
        try:
            import ctypes

            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            hwnd = user32.GetForegroundWindow()
            if not hwnd:
                return ""
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return ""
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            return str(buf.value or "")
        except Exception:
            return ""

    async def list_windows(self, *, token: str, limit: int = 25) -> dict[str, Any]:
        """List running desktop windows (read-only UI observation)."""
        self.verify_token(token)
        if not self.enabled:
            raise CompanionActionError("Windows Local Companion is disabled by configuration.")

        def _scan() -> list[dict[str, Any]]:
            if os.name != "nt":
                return []
            ps_cmd = (
                "Get-Process | Where-Object { $_.MainWindowTitle } | "
                f"Select-Object -First {max(1, min(limit, 60))} Id, ProcessName, MainWindowTitle | "
                "ConvertTo-Json -Compress"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=8,
                shell=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return []
            raw = json.loads(proc.stdout)
            items = raw if isinstance(raw, list) else [raw]
            return [
                {
                    "pid": int(i.get("Id", 0)),
                    "process": str(i.get("ProcessName", "")),
                    "title": str(i.get("MainWindowTitle", ""))[:180],
                }
                for i in items
                if isinstance(i, dict)
            ]

        windows = await asyncio.to_thread(_scan)
        return {
            "active_window": await asyncio.to_thread(self._read_active_window_sync),
            "window_count": len(windows),
            "windows": windows,
        }

    async def capture_screenshot(self, *, token: str, label: str = "capture") -> dict[str, Any]:
        """Capture current desktop screen to a local PNG inside data/screenshots/."""
        self.verify_token(token)
        if not self.enabled:
            raise CompanionActionError("Windows Local Companion is disabled by configuration.")

        def _grab() -> dict[str, Any]:
            try:
                from PIL import ImageGrab  # type: ignore[import-not-found]
            except ImportError:
                return {
                    "captured": False,
                    "error": "Pillow (PIL.ImageGrab) is not installed; visual screenshot unavailable.",
                }
            self.screenshot_dir.mkdir(parents=True, exist_ok=True)
            safe_label = "".join(ch for ch in (label or "screen") if ch.isalnum() or ch in ("-", "_"))[:32] or "screen"
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            out_file = self.screenshot_dir / f"{safe_label}_{ts}_{uuid.uuid4().hex[:6]}.png"
            img = ImageGrab.grab()
            img.save(str(out_file), format="PNG")
            return {
                "captured": True,
                "path": str(out_file),
                "width": img.width,
                "height": img.height,
            }

        return await asyncio.to_thread(_grab)

    async def launch_app(self, *, token: str, app_name: str) -> dict[str, Any]:
        """Launch only explicitly allowlisted local desktop applications."""
        self.verify_token(token)
        if not self.enabled:
            raise CompanionActionError("Windows Local Companion is disabled by configuration.")
        key = (app_name or "").strip().lower()
        cmd = _ALLOWLISTED_APPS.get(key)
        if cmd is None:
            raise CompanionActionError(
                f"Application '{app_name}' is not in the safe allowlist ({', '.join(sorted(_ALLOWLISTED_APPS))})."
            )
        proc = subprocess.Popen(cmd, shell=False)
        self._launched_pids[proc.pid] = key
        return {
            "launched": True,
            "app": key,
            "pid": proc.pid,
        }
