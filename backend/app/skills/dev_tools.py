"""Allowlisted, non-shell development inspection and verification skills."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.skills.fs_tools import resolve_safe_workspace_path


class DevCommandInput(BaseModel):
    command_key: Literal["git_status", "python_unittest", "python_syntax_check"]
    target_path: str = Field(default="backend/tests", max_length=240)


def create_dev_skill_handlers(workspace_root: Path) -> dict[str, object]:
    """Create strictly allowlisted development verification handlers (never shell=True)."""

    async def dev_run_safe_command(args: DevCommandInput) -> dict[str, object]:
        root = workspace_root.resolve()
        if args.command_key == "git_status":
            cmd = ["git", "status", "--short"]
            cwd = root
        elif args.command_key == "python_syntax_check":
            target = resolve_safe_workspace_path(args.target_path, root)
            cmd = [sys.executable, "-m", "py_compile", str(target)]
            cwd = root
        elif args.command_key == "python_unittest":
            target = resolve_safe_workspace_path(args.target_path, root)
            # Supports single test file or module path strictly inside workspace
            if target.is_file():
                cmd = [sys.executable, "-m", "unittest", str(target), "-v"]
            else:
                cmd = [sys.executable, "-m", "unittest", "discover", "-s", str(target), "-v"]
            cwd = (root / "backend") if (root / "backend").is_dir() else root
        else:
            raise ValueError(f"Unsupported command_key '{args.command_key}'.")

        def _exec() -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                cmd,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=45,
                shell=False,
            )

        proc = await asyncio.to_thread(_exec)
        return {
            "command_key": args.command_key,
            "exit_code": proc.returncode,
            "passed": proc.returncode == 0,
            "stdout_tail": (proc.stdout or "")[-3000:],
            "stderr_tail": (proc.stderr or "")[-2000:],
        }

    return {"dev_run_safe_command": dev_run_safe_command}
