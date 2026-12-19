"""Async SQLite database engine, PRAGMA configuration, and session lifecycle."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from sqlalchemy import event
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages SQLAlchemy async SQLite connections, PRAGMAs, and transactions."""

    def __init__(
        self,
        database_path: Path,
        *,
        busy_timeout_ms: int = 5000,
        enable_wal: bool = True,
    ) -> None:
        self.database_path = Path(database_path)
        self.busy_timeout_ms = max(500, busy_timeout_ms)
        self.enable_wal = enable_wal
        self._engine: AsyncEngine | None = None
        self._session_factory: async_sessionmaker[AsyncSession] | None = None

    @property
    def engine(self) -> AsyncEngine:
        """Return active SQLAlchemy AsyncEngine or raise if uninitialized."""
        if self._engine is None:
            raise RuntimeError("DatabaseManager has not been initialized.")
        return self._engine

    @property
    def is_initialized(self) -> bool:
        """Return True when the SQLite engine and session factory are ready."""
        return self._engine is not None and self._session_factory is not None

    def _build_sqlite_url(self) -> str:
        # Ensure Windows paths convert cleanly to forward-slash SQLite URIs
        posix_path = self.database_path.resolve().as_posix()
        return f"sqlite+aiosqlite:///{posix_path}"

    async def initialize(self) -> None:
        """Ensure parent directory exists, build engine with PRAGMAs, and apply migrations."""
        from app.db.migrations import apply_migrations

        if self._engine is not None:
            return

        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        timeout_seconds = max(1.0, self.busy_timeout_ms / 1000.0)

        engine = create_async_engine(
            self._build_sqlite_url(),
            echo=False,
            pool_pre_ping=True,
            connect_args={"timeout": timeout_seconds},
        )

        busy_ms = self.busy_timeout_ms
        enable_wal = self.enable_wal

        @event.listens_for(engine.sync_engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:  # type: ignore[no-untyped-def]
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA foreign_keys = ON")
                cursor.execute(f"PRAGMA busy_timeout = {busy_ms}")
                if enable_wal:
                    cursor.execute("PRAGMA journal_mode = WAL")
                    cursor.execute("PRAGMA synchronous = NORMAL")
            finally:
                cursor.close()

        self._engine = engine
        self._session_factory = async_sessionmaker(
            bind=engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )

        await apply_migrations(engine)
        logger.info("SQLite database initialized at %s", self.database_path)

    async def close(self) -> None:
        """Dispose engine connections cleanly on shutdown."""
        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None
            self._session_factory = None

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        """Provide a transactional AsyncSession that commits on success and rolls back on error."""
        if self._session_factory is None:
            await self.initialize()
        assert self._session_factory is not None

        async with self._session_factory() as db_session:
            try:
                yield db_session
                await db_session.commit()
            except Exception:
                await db_session.rollback()
                raise
