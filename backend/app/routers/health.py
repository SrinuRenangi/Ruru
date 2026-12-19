"""Health-check and non-secret system diagnostics endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select, text

from app.config import Settings, get_settings
from app.core.errors import sanitize_error_message
from app.core.logging_config import get_active_log_file
from app.db.database import DatabaseManager
from app.db.models import SchemaMigrationORM
from app.db.settings_repository import SettingsRepository
from app.dependencies import (
    get_browser_reader,
    get_database_manager,
    get_ollama_service,
    get_search_provider,
    get_settings_repository,
)
from app.research.brave_search import BraveSearchProvider
from app.research.browser_reader import BrowserReader
from app.research.free_search import FreeSearchProvider
from app.services.ollama_service import OllamaService

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
async def health_check(
    settings: Settings = Depends(get_settings),
    browser_reader: BrowserReader = Depends(get_browser_reader),
    settings_repository: SettingsRepository = Depends(get_settings_repository),
) -> dict[str, Any]:
    """Return backend service health status and accurate browser capability state."""
    try:
        effective = await settings_repository.get_effective_settings()
        user_fallback_enabled: bool | None = effective.enable_browser_fallback
    except Exception:
        user_fallback_enabled = None

    b_status = browser_reader.get_status(user_fallback_enabled=user_fallback_enabled)
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "browser_enabled": b_status["browser_enabled"],
        "browser_available": b_status["browser_available"],
        "playwright_installed": b_status["playwright_installed"],
        "chromium_installed": b_status["chromium_installed"],
        "user_fallback_enabled": b_status["user_fallback_enabled"],
        "browser_status": b_status["status"],
    }


@router.get("/diagnostics")
async def system_diagnostics(
    verify_search_live: bool = Query(
        default=False,
        description="Optionally verify Brave Search connectivity live when an API key is configured.",
    ),
    settings: Settings = Depends(get_settings),
    ollama_service: OllamaService = Depends(get_ollama_service),
    db_manager: DatabaseManager = Depends(get_database_manager),
    search_provider: FreeSearchProvider | BraveSearchProvider = Depends(get_search_provider),
    browser_reader: BrowserReader = Depends(get_browser_reader),
    settings_repository: SettingsRepository = Depends(get_settings_repository),
) -> dict[str, Any]:
    """Return sanitized non-secret diagnostics across backend, Ollama, SQLite, Brave, and Browser."""
    # 1. SQLite diagnostics
    sqlite_info: dict[str, Any] = {
        "initialized": db_manager.is_initialized,
        "accessible": False,
        "wal_enabled": False,
        "foreign_keys_enabled": False,
        "schema_version": None,
        "error": None,
    }
    try:
        async with db_manager.session() as session:
            await session.execute(text("SELECT 1"))
            fk = (await session.execute(text("PRAGMA foreign_keys"))).scalar_one_or_none()
            jm = (await session.execute(text("PRAGMA journal_mode"))).scalar_one_or_none()
            ver = (await session.execute(select(func.max(SchemaMigrationORM.version)))).scalar_one_or_none()
            sqlite_info["accessible"] = True
            sqlite_info["foreign_keys_enabled"] = fk == 1
            sqlite_info["wal_enabled"] = str(jm or "").lower() == "wal"
            sqlite_info["schema_version"] = ver
    except Exception as exc:
        sqlite_info["error"] = sanitize_error_message(
            f"SQLite health check failed: {exc}",
            fallback="SQLite database check failed.",
        )

    # 2. User preferences (safe subset)
    effective_tz = settings.default_timezone
    effective_mode = "auto"
    user_fallback_enabled: bool | None = None
    try:
        eff = await settings_repository.get_effective_settings()
        effective_tz = eff.timezone
        effective_mode = eff.research_mode
        user_fallback_enabled = eff.enable_browser_fallback
    except Exception:
        pass

    # 3. Ollama diagnostics
    ollama_status = await ollama_service.check_status()

    # 4. Brave Search diagnostics (never returns key)
    search_status = await search_provider.check_status(verify_live=verify_search_live)

    # 5. Browser diagnostics
    browser_status = browser_reader.get_status(user_fallback_enabled=user_fallback_enabled)

    return {
        "backend": {
            "status": "ok",
            "app": settings.app_name,
            "version": settings.app_version,
            "default_timezone": settings.default_timezone,
            "active_timezone": effective_tz,
            "active_research_mode": effective_mode,
            "log_file_configured": get_active_log_file() is not None,
        },
        "ollama": {
            "connected": ollama_status.connected,
            "configured_model": ollama_status.configured_model,
            "model_available": ollama_status.model_available,
            "error": ollama_status.error,
        },
        "sqlite": sqlite_info,
        "brave": {
            "provider": search_status.provider,
            "api_key_configured": search_status.api_key_configured,
            "available": search_status.available,
            "status": search_status.status,
            "message": search_status.message,
        },
        "browser": browser_status,
    }
