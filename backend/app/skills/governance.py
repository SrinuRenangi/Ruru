"""Central Skill Registry, permission governance, explicit approvals, and audit logging."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select

from app.agent.agent_models import ToolCallRequest
from app.agent.tool_executor import ToolExecutor
from app.agent.tool_registry import RegisteredTool, ToolRegistry, create_default_tool_registry
from app.companion.service import CompanionActionError, CompanionAuthError, WindowsLocalCompanion
from app.core.errors import sanitize_error_message
from app.db.database import DatabaseManager
from app.db.models import SkillApprovalRequestORM, SkillAuditLogORM, utc_now
from app.skills.data_tools import DataAnalyzeInput, data_analyze_table
from app.skills.dev_tools import DevCommandInput, create_dev_skill_handlers
from app.skills.fs_tools import (
    FsDeleteInput,
    FsEditInput,
    FsListInput,
    FsReadInput,
    FsSearchInput,
    FsWriteInput,
    create_fs_skill_handlers,
)
from app.skills.productivity_tools import (
    ExternalDispatchInput,
    ProductivityDraftInput,
    external_send_message,
    productivity_create_draft,
)


class CompanionStatusInput(BaseModel):
    pass


class CompanionListWindowsInput(BaseModel):
    limit: int = Field(default=20, ge=1, le=50)


class CompanionScreenshotInput(BaseModel):
    label: str = Field(default="capture", max_length=32)


class CompanionLaunchAppInput(BaseModel):
    app_name: str = Field(..., min_length=2, max_length=40)


def build_full_skill_registry(
    *,
    workspace_root: Path,
    companion: WindowsLocalCompanion,
    search_provider: Any = None,
    webpage_reader: Any = None,
    browser_reader: Any = None,
) -> ToolRegistry:
    """Extend the default tool registry with governed filesystem, dev, data, productivity & OS skills."""
    registry = create_default_tool_registry(
        search_provider=search_provider,
        webpage_reader=webpage_reader,
        browser_reader=browser_reader,
    )

    fs_handlers = create_fs_skill_handlers(workspace_root)
    dev_handlers = create_dev_skill_handlers(workspace_root)

    registry.register(
        RegisteredTool(
            name="fs_list_directory",
            skill_id="fs_list_directory",
            category="filesystem",
            risk_level="low",
            required_permissions=("fs:read",),
            description="List files and folders strictly inside the approved local workspace.",
            args_schema=FsListInput,
            handler=fs_handlers["fs_list_directory"],
            timeout_seconds=10.0,
        )
    )
    registry.register(
        RegisteredTool(
            name="fs_search_files",
            skill_id="fs_search_files",
            category="filesystem",
            risk_level="low",
            required_permissions=("fs:read",),
            description="Search filenames/paths strictly inside the approved local workspace.",
            args_schema=FsSearchInput,
            handler=fs_handlers["fs_search_files"],
            timeout_seconds=12.0,
        )
    )
    registry.register(
        RegisteredTool(
            name="fs_read_file",
            skill_id="fs_read_file",
            category="filesystem",
            risk_level="low",
            required_permissions=("fs:read",),
            description="Read a bounded UTF-8 file strictly inside the approved workspace (blocks secret files).",
            args_schema=FsReadInput,
            handler=fs_handlers["fs_read_file"],
            timeout_seconds=10.0,
        )
    )
    registry.register(
        RegisteredTool(
            name="fs_write_file",
            skill_id="fs_write_file",
            category="filesystem",
            risk_level="moderate",
            required_permissions=("fs:write",),
            description="Create or overwrite a file strictly inside the approved workspace.",
            args_schema=FsWriteInput,
            handler=fs_handlers["fs_write_file"],
            timeout_seconds=10.0,
        )
    )
    registry.register(
        RegisteredTool(
            name="fs_edit_file",
            skill_id="fs_edit_file",
            category="filesystem",
            risk_level="moderate",
            required_permissions=("fs:write",),
            description="Replace a target text snippet inside an existing approved workspace file.",
            args_schema=FsEditInput,
            handler=fs_handlers["fs_edit_file"],
            timeout_seconds=10.0,
        )
    )
    registry.register(
        RegisteredTool(
            name="fs_delete_file",
            skill_id="fs_delete_file",
            category="filesystem",
            risk_level="high",
            required_permissions=("fs:delete",),
            requires_approval=True,
            description="Delete a file inside the approved workspace (ALWAYS requires explicit user approval).",
            args_schema=FsDeleteInput,
            handler=fs_handlers["fs_delete_file"],
            timeout_seconds=10.0,
        )
    )
    registry.register(
        RegisteredTool(
            name="dev_run_safe_command",
            skill_id="dev_run_safe_command",
            category="development",
            risk_level="moderate",
            required_permissions=("dev:exec_allowlisted",),
            description="Run allowlisted workspace checks (git_status, python_syntax_check, python_unittest).",
            args_schema=DevCommandInput,
            handler=dev_handlers["dev_run_safe_command"],
            timeout_seconds=45.0,
        )
    )
    registry.register(
        RegisteredTool(
            name="data_analyze_table",
            skill_id="data_analyze_table",
            category="data",
            risk_level="low",
            required_permissions=("data:compute",),
            description="Compute deterministic row counts, statistics, and group totals over CSV or JSON tables.",
            args_schema=DataAnalyzeInput,
            handler=data_analyze_table,
            timeout_seconds=10.0,
        )
    )
    registry.register(
        RegisteredTool(
            name="productivity_create_draft",
            skill_id="productivity_create_draft",
            category="productivity",
            risk_level="low",
            required_permissions=("productivity:draft",),
            description="Prepare a structured local email, calendar, or report draft without sending externally.",
            args_schema=ProductivityDraftInput,
            handler=productivity_create_draft,
            timeout_seconds=10.0,
        )
    )
    registry.register(
        RegisteredTool(
            name="external_send_message",
            skill_id="external_send_message",
            category="communication",
            risk_level="high",
            required_permissions=("external:send",),
            requires_approval=True,
            description="Dispatch an external message (requires explicit user approval and live credentials).",
            args_schema=ExternalDispatchInput,
            handler=external_send_message,
            timeout_seconds=15.0,
        )
    )

    # Windows Local Companion skills
    async def _comp_status(_: CompanionStatusInput) -> dict[str, Any]:
        return await companion.get_status(token=companion.issue_internal_token())

    async def _comp_windows(args: CompanionListWindowsInput) -> dict[str, Any]:
        return await companion.list_windows(token=companion.issue_internal_token(), limit=args.limit)

    async def _comp_screenshot(args: CompanionScreenshotInput) -> dict[str, Any]:
        return await companion.capture_screenshot(
            token=companion.issue_internal_token(), label=args.label
        )

    async def _comp_launch(args: CompanionLaunchAppInput) -> dict[str, Any]:
        return await companion.launch_app(
            token=companion.issue_internal_token(), app_name=args.app_name
        )

    registry.register(
        RegisteredTool(
            name="companion_status",
            skill_id="companion_status",
            category="computer_control",
            risk_level="low",
            required_permissions=("companion:read",),
            description="Check Windows Local Companion health, active window, and allowed apps.",
            args_schema=CompanionStatusInput,
            handler=_comp_status,
            available=companion.enabled,
            timeout_seconds=8.0,
        )
    )
    registry.register(
        RegisteredTool(
            name="companion_list_windows",
            skill_id="companion_list_windows",
            category="computer_control",
            risk_level="low",
            required_permissions=("companion:read",),
            description="Observe visible desktop application window titles via the local companion.",
            args_schema=CompanionListWindowsInput,
            handler=_comp_windows,
            available=companion.enabled,
            timeout_seconds=12.0,
        )
    )
    registry.register(
        RegisteredTool(
            name="companion_screenshot",
            skill_id="companion_screenshot",
            category="computer_control",
            risk_level="low",
            required_permissions=("companion:screen_read",),
            description="Capture a local screenshot PNG via the Windows Local Companion.",
            args_schema=CompanionScreenshotInput,
            handler=_comp_screenshot,
            available=companion.enabled,
            timeout_seconds=12.0,
        )
    )
    registry.register(
        RegisteredTool(
            name="companion_launch_app",
            skill_id="companion_launch_app",
            category="computer_control",
            risk_level="moderate",
            required_permissions=("companion:app_launch",),
            description="Launch an allowlisted Windows application (notepad, calculator, explorer, vscode).",
            args_schema=CompanionLaunchAppInput,
            handler=_comp_launch,
            available=companion.enabled,
            timeout_seconds=10.0,
        )
    )

    return registry


class SkillGovernanceEngine:
    """Enforces permissions, emergency stop, explicit user approvals, and SQLite audit logs."""

    def __init__(
        self,
        db: DatabaseManager,
        registry: ToolRegistry,
        companion: WindowsLocalCompanion,
        *,
        tool_timeout_seconds: float = 30.0,
    ) -> None:
        self.db = db
        self.registry = registry
        self.companion = companion
        self.executor = ToolExecutor(registry=registry, tool_timeout_seconds=tool_timeout_seconds)
        self._emergency_stopped: bool = False

    @property
    def is_emergency_stopped(self) -> bool:
        return self._emergency_stopped

    def trigger_emergency_stop(self) -> bool:
        self._emergency_stopped = True
        return self._emergency_stopped

    def reset_emergency_stop(self) -> bool:
        self._emergency_stopped = False
        return self._emergency_stopped

    def list_skills(self) -> list[dict[str, Any]]:
        return [
            self.registry.get(name).to_skill_descriptor()  # type: ignore[union-attr]
            for name in self.registry.list_names()
        ]

    async def request_approval(
        self,
        *,
        skill_id: str,
        action_summary: str,
        arguments: dict[str, Any],
        plan_steps: list[str] | None = None,
    ) -> dict[str, Any]:
        tool = self.registry.get(skill_id)
        if tool is None:
            raise ValueError(f"Unknown skill '{skill_id}'.")
        now = utc_now()
        row = SkillApprovalRequestORM(
            id=str(uuid.uuid4()),
            skill_id=skill_id,
            risk_level=tool.risk_level,
            action_summary=action_summary.strip()[:500],
            arguments_json=json.dumps(arguments, ensure_ascii=False)[:4000],
            plan_steps_json=json.dumps(plan_steps or [], ensure_ascii=False)[:2000],
            status="pending",
            created_at=now,
        )
        async with self.db.session() as session:
            session.add(row)
        return self._approval_to_dict(row)

    async def decide_approval(
        self,
        approval_id: str,
        *,
        decision: str,
        note: str | None = None,
    ) -> dict[str, Any] | None:
        if decision not in ("approved", "denied"):
            raise ValueError("Decision must be 'approved' or 'denied'.")
        async with self.db.session() as session:
            row = await session.get(SkillApprovalRequestORM, approval_id)
            if row is None:
                return None
            row.status = decision
            row.decision_note = note.strip()[:400] if note else None
            row.decided_at = utc_now()
            return self._approval_to_dict(row)

    async def list_approvals(self, *, limit: int = 30) -> list[dict[str, Any]]:
        async with self.db.session() as session:
            rows = (
                await session.execute(
                    select(SkillApprovalRequestORM)
                    .order_by(SkillApprovalRequestORM.created_at.desc())
                    .limit(max(1, min(limit, 100)))
                )
            ).scalars().all()
        return [self._approval_to_dict(r) for r in rows]

    async def list_audit_logs(self, *, limit: int = 40) -> list[dict[str, Any]]:
        async with self.db.session() as session:
            rows = (
                await session.execute(
                    select(SkillAuditLogORM)
                    .order_by(SkillAuditLogORM.created_at.desc())
                    .limit(max(1, min(limit, 100)))
                )
            ).scalars().all()
        return [
            {
                "id": r.id,
                "skill_id": r.skill_id,
                "category": r.category,
                "risk_level": r.risk_level,
                "approval_id": r.approval_id,
                "arguments_preview": r.arguments_preview,
                "status": r.status,
                "error_message": r.error_message,
                "files_modified": json.loads(r.files_modified_json or "[]"),
                "result_preview": r.result_preview,
                "duration_ms": r.duration_ms,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]

    async def execute_skill(
        self,
        *,
        skill_id: str,
        arguments: dict[str, Any],
        approval_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Execute a governed skill after enforcing emergency stop, approval gates, and audit logging."""
        t0 = time.monotonic()
        tool = self.registry.get(skill_id)
        if tool is None:
            return await self._log_and_return(
                skill_id=skill_id,
                category="unknown",
                risk_level="unknown",
                approval_id=approval_id,
                arguments=arguments,
                status="rejected",
                error=f"Unknown or unregistered skill '{skill_id}'.",
                duration_ms=int((time.monotonic() - t0) * 1000),
            )

        if cancel_event is not None and cancel_event.is_set():
            return await self._log_and_return(
                skill_id=skill_id,
                category=tool.category,
                risk_level=tool.risk_level,
                approval_id=approval_id,
                arguments=arguments,
                status="cancelled",
                error="Execution cancelled before running.",
                duration_ms=int((time.monotonic() - t0) * 1000),
            )

        if self._emergency_stopped and tool.risk_level != "low":
            return await self._log_and_return(
                skill_id=skill_id,
                category=tool.category,
                risk_level=tool.risk_level,
                approval_id=approval_id,
                arguments=arguments,
                status="blocked",
                error="Emergency Stop is active: moderate and high-risk skills are halted.",
                duration_ms=int((time.monotonic() - t0) * 1000),
            )

        if tool.requires_approval or tool.risk_level == "high":
            if not approval_id:
                pending = await self.request_approval(
                    skill_id=skill_id,
                    action_summary=f"Execute high-risk skill '{skill_id}'",
                    arguments=arguments,
                    plan_steps=[f"Validate arguments for {skill_id}", "Await user approval", "Execute and verify"],
                )
                return await self._log_and_return(
                    skill_id=skill_id,
                    category=tool.category,
                    risk_level=tool.risk_level,
                    approval_id=pending["id"],
                    arguments=arguments,
                    status="approval_required",
                    error=f"Explicit user approval required for '{skill_id}' (approval_id={pending['id']}).",
                    extra={"approval_request": pending},
                    duration_ms=int((time.monotonic() - t0) * 1000),
                )

            async with self.db.session() as session:
                app_row = await session.get(SkillApprovalRequestORM, approval_id)
                if app_row is None or app_row.skill_id != skill_id or app_row.status != "approved":
                    return await self._log_and_return(
                        skill_id=skill_id,
                        category=tool.category,
                        risk_level=tool.risk_level,
                        approval_id=approval_id,
                        arguments=arguments,
                        status="blocked",
                        error=f"Approval '{approval_id}' is missing, mismatched, or not approved.",
                        duration_ms=int((time.monotonic() - t0) * 1000),
                    )

        res = await self.executor.execute(
            ToolCallRequest(
                call_id=f"skill_{uuid.uuid4().hex[:8]}",
                name=skill_id,
                raw_arguments=arguments,
            )
        )
        files_mod: list[str] = []
        if isinstance(res.output, dict) and isinstance(res.output.get("files_modified"), list):
            files_mod = [str(f) for f in res.output["files_modified"]]

        return await self._log_and_return(
            skill_id=skill_id,
            category=tool.category,
            risk_level=tool.risk_level,
            approval_id=approval_id,
            arguments=arguments,
            status="success" if res.success else "error",
            error=res.error,
            files_modified=files_mod,
            output=res.output,
            duration_ms=res.duration_ms,
        )

    async def _log_and_return(
        self,
        *,
        skill_id: str,
        category: str,
        risk_level: str,
        approval_id: str | None,
        arguments: dict[str, Any],
        status: str,
        error: str | None = None,
        files_modified: list[str] | None = None,
        output: Any = None,
        extra: dict[str, Any] | None = None,
        duration_ms: int = 0,
    ) -> dict[str, Any]:
        safe_args = sanitize_error_message(json.dumps(arguments, ensure_ascii=False))[:800]
        safe_err = sanitize_error_message(error) if error else None
        res_prev = sanitize_error_message(json.dumps(output, ensure_ascii=False))[:800] if output is not None else ""
        audit_id = str(uuid.uuid4())
        row = SkillAuditLogORM(
            id=audit_id,
            skill_id=skill_id[:64],
            category=category[:32],
            risk_level=risk_level[:24],
            approval_id=approval_id,
            arguments_preview=safe_args,
            status=status[:24],
            error_message=safe_err,
            files_modified_json=json.dumps(files_modified or []),
            result_preview=res_prev,
            duration_ms=duration_ms,
            created_at=utc_now(),
        )
        async with self.db.session() as session:
            session.add(row)
        payload: dict[str, Any] = {
            "audit_id": audit_id,
            "skill_id": skill_id,
            "status": status,
            "risk_level": risk_level,
            "approval_id": approval_id,
            "output": output,
            "error": safe_err,
            "files_modified": files_modified or [],
            "duration_ms": duration_ms,
        }
        if extra:
            payload.update(extra)
        return payload

    @staticmethod
    def _approval_to_dict(row: SkillApprovalRequestORM) -> dict[str, Any]:
        return {
            "id": row.id,
            "skill_id": row.skill_id,
            "risk_level": row.risk_level,
            "action_summary": row.action_summary,
            "arguments": json.loads(row.arguments_json or "{}"),
            "plan_steps": json.loads(row.plan_steps_json or "[]"),
            "status": row.status,
            "decision_note": row.decision_note,
            "decided_at": row.decided_at.isoformat() if row.decided_at else None,
            "created_at": row.created_at.isoformat(),
        }
