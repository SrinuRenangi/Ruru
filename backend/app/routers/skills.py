"""REST endpoints for Ruru Skill Registry, Windows Local Companion, Approvals & Audit Logs."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from app.dependencies import get_skill_governance, get_windows_companion
from app.companion.service import WindowsLocalCompanion
from app.skills.governance import SkillGovernanceEngine

router = APIRouter(prefix="/api/skills", tags=["skills"])


class SkillApprovalCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    skill_id: str = Field(..., min_length=2, max_length=64)
    action_summary: str = Field(..., min_length=3, max_length=500)
    arguments: dict[str, Any] = Field(default_factory=dict)
    plan_steps: list[str] = Field(default_factory=list, max_length=12)


class SkillApprovalDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approved", "denied"]
    note: str | None = Field(default=None, max_length=400)


class SkillExecuteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    skill_id: str = Field(..., min_length=2, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)
    approval_id: str | None = Field(default=None, max_length=64)


@router.get("")
async def list_registered_skills(
    gov: SkillGovernanceEngine = Depends(get_skill_governance),
) -> list[dict[str, Any]]:
    """List all registered tools & skills with risk levels, permissions, and availability."""
    return gov.list_skills()


@router.get("/companion/status")
async def get_companion_status(
    companion: WindowsLocalCompanion = Depends(get_windows_companion),
    gov: SkillGovernanceEngine = Depends(get_skill_governance),
) -> dict[str, Any]:
    """Check Windows Local Companion health, loopback configuration, and emergency stop state."""
    st = await companion.get_status(token=companion.issue_internal_token())
    st["emergency_stopped"] = gov.is_emergency_stopped
    return st


@router.get("/audit")
async def list_skill_audit_logs(
    limit: int = Query(default=40, ge=1, le=100),
    gov: SkillGovernanceEngine = Depends(get_skill_governance),
) -> list[dict[str, Any]]:
    """Return skill & computer-control execution audit logs."""
    return await gov.list_audit_logs(limit=limit)


@router.get("/approvals")
async def list_skill_approvals(
    limit: int = Query(default=30, ge=1, le=100),
    gov: SkillGovernanceEngine = Depends(get_skill_governance),
) -> list[dict[str, Any]]:
    """List pending and decided skill execution approval requests."""
    return await gov.list_approvals(limit=limit)


@router.post("/approvals", status_code=201)
async def create_skill_approval(
    payload: SkillApprovalCreateRequest,
    gov: SkillGovernanceEngine = Depends(get_skill_governance),
) -> dict[str, Any]:
    """Create an explicit approval request with visible execution plan."""
    try:
        return await gov.request_approval(
            skill_id=payload.skill_id,
            action_summary=payload.action_summary,
            arguments=payload.arguments,
            plan_steps=payload.plan_steps,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/approvals/{approval_id}/decision")
async def decide_skill_approval(
    approval_id: str,
    payload: SkillApprovalDecisionRequest,
    gov: SkillGovernanceEngine = Depends(get_skill_governance),
) -> dict[str, Any]:
    """Approve or deny a pending skill approval request."""
    updated = await gov.decide_approval(
        approval_id,
        decision=payload.decision,
        note=payload.note,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Approval request not found.")
    return updated


@router.post("/execute")
async def execute_governed_skill(
    payload: SkillExecuteRequest,
    gov: SkillGovernanceEngine = Depends(get_skill_governance),
) -> dict[str, Any]:
    """Execute a registered skill through permission checks, approvals, and audit logging."""
    return await gov.execute_skill(
        skill_id=payload.skill_id,
        arguments=payload.arguments,
        approval_id=payload.approval_id,
    )


@router.post("/emergency-stop")
async def trigger_emergency_stop(
    gov: SkillGovernanceEngine = Depends(get_skill_governance),
) -> dict[str, bool]:
    """Immediately halt all moderate and high-risk skill / computer operations."""
    stopped = gov.trigger_emergency_stop()
    return {"emergency_stopped": stopped}


@router.post("/emergency-reset")
async def reset_emergency_stop(
    gov: SkillGovernanceEngine = Depends(get_skill_governance),
) -> dict[str, bool]:
    """Clear the emergency stop state and re-enable governed skills."""
    stopped = gov.reset_emergency_stop()
    return {"emergency_stopped": stopped}
