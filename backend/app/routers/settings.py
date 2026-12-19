"""REST endpoints for persistent non-secret application settings."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from app.db.settings_repository import SettingsRepository
from app.dependencies import get_settings_repository
from app.schemas.settings import AppSettingsResponse, AppSettingsUpdateRequest

router = APIRouter(prefix="/api/settings", tags=["settings"])


@router.get("", response_model=AppSettingsResponse)
async def get_app_settings(
    repository: SettingsRepository = Depends(get_settings_repository),
) -> dict:
    """Return current persistent non-secret application preferences."""
    return await repository.get_settings()


@router.patch("", response_model=AppSettingsResponse)
async def update_app_settings(
    payload: AppSettingsUpdateRequest,
    repository: SettingsRepository = Depends(get_settings_repository),
) -> dict:
    """Validate and update permitted application preferences."""
    try:
        return await repository.update_settings(payload)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.post("/reset", response_model=AppSettingsResponse)
async def reset_app_settings(
    repository: SettingsRepository = Depends(get_settings_repository),
) -> dict:
    """Restore application preferences to server defaults."""
    return await repository.reset_settings()
