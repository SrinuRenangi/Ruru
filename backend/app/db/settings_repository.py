"""Repository for persistent non-secret application settings in SQLite."""

from __future__ import annotations

from typing import Any

from app.db.database import DatabaseManager
from app.db.models import AppSettingsORM, utc_now
from app.schemas.settings import AppSettingsUpdateRequest, EffectiveResearchSettings

SINGLETON_SETTINGS_ID = 1


def _orm_to_dict(row: AppSettingsORM) -> dict[str, Any]:
    return {
        "research_mode": row.research_mode,
        "default_country": row.default_country,
        "search_language": row.search_language,
        "ui_language": row.ui_language,
        "timezone": row.timezone,
        "default_news_freshness": row.default_news_freshness,
        "default_search_results": row.default_search_results,
        "enable_browser_fallback": row.enable_browser_fallback,
        "updated_at": row.updated_at.isoformat(),
    }


class SettingsRepository:
    """Async repository for reading, updating, and resetting app_settings."""

    def __init__(
        self,
        db: DatabaseManager,
        defaults: EffectiveResearchSettings | None = None,
        max_search_results_cap: int = 10,
    ) -> None:
        self.db = db
        self.defaults = defaults or EffectiveResearchSettings()
        self.max_search_results_cap = max(1, min(max_search_results_cap, 20))

    def _build_default_row(self) -> AppSettingsORM:
        safe_count = max(1, min(self.defaults.default_search_results, self.max_search_results_cap))
        return AppSettingsORM(
            id=SINGLETON_SETTINGS_ID,
            research_mode=self.defaults.research_mode,
            default_country=self.defaults.default_country,
            search_language=self.defaults.search_language,
            ui_language=self.defaults.ui_language,
            timezone=self.defaults.timezone,
            default_news_freshness=self.defaults.default_news_freshness,
            default_search_results=safe_count,
            enable_browser_fallback=self.defaults.enable_browser_fallback,
            updated_at=utc_now(),
        )

    async def get_settings(self) -> dict[str, Any]:
        """Return stored application settings, seeding defaults on first read."""
        async with self.db.session() as session:
            row = await session.get(AppSettingsORM, SINGLETON_SETTINGS_ID)
            if row is None:
                row = self._build_default_row()
                session.add(row)
                await session.flush()
            return _orm_to_dict(row)

    async def get_effective_settings(self) -> EffectiveResearchSettings:
        """Return an immutable EffectiveResearchSettings snapshot for an agent execution."""
        data = await self.get_settings()
        safe_count = max(1, min(int(data["default_search_results"]), self.max_search_results_cap))
        data["default_search_results"] = safe_count
        return EffectiveResearchSettings.model_validate(data)

    async def update_settings(self, patch: AppSettingsUpdateRequest) -> dict[str, Any]:
        """Validate and persist partial settings updates transactionally."""
        updates = patch.model_dump(exclude_none=True)
        if "default_search_results" in updates:
            if updates["default_search_results"] > self.max_search_results_cap:
                raise ValueError(
                    f"default_search_results cannot exceed server maximum of {self.max_search_results_cap}."
                )

        async with self.db.session() as session:
            row = await session.get(AppSettingsORM, SINGLETON_SETTINGS_ID)
            if row is None:
                row = self._build_default_row()
                session.add(row)

            for field_name, value in updates.items():
                setattr(row, field_name, value)
            if updates:
                row.updated_at = utc_now()
            await session.flush()
            return _orm_to_dict(row)

    async def reset_settings(self) -> dict[str, Any]:
        """Restore all user settings to server-configured defaults."""
        async with self.db.session() as session:
            row = await session.get(AppSettingsORM, SINGLETON_SETTINGS_ID)
            default_row = self._build_default_row()
            if row is None:
                session.add(default_row)
                await session.flush()
                return _orm_to_dict(default_row)

            row.research_mode = default_row.research_mode
            row.default_country = default_row.default_country
            row.search_language = default_row.search_language
            row.ui_language = default_row.ui_language
            row.timezone = default_row.timezone
            row.default_news_freshness = default_row.default_news_freshness
            row.default_search_results = default_row.default_search_results
            row.enable_browser_fallback = default_row.enable_browser_fallback
            row.updated_at = utc_now()
            await session.flush()
            return _orm_to_dict(row)
