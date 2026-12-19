"""Lightweight versioned schema migration runner for SQLite."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncSession

from app.db.models import (
    AppSettingsORM,
    Base,
    CognitiveDiscoverySessionORM,
    CognitiveDiscoveryTurnORM,
    ConversationIngestionCheckpointORM,
    ConversationInsightORM,
    DecisionEpisodeORM,
    DecisionPredictionORM,
    DomainProfileORM,
    HistoricalIngestionRunORM,
    LearningMetricsORM,
    PersonalCognitiveModelVersionORM,
    PersonalKnowledgeORM,
    ProfileEvidenceORM,
    ProfileObservationORM,
    ProfileUpdateJobORM,
    ProfileVersionORM,
    SchemaMigrationORM,
    SkillApprovalRequestORM,
    SkillAuditLogORM,
    UserFeedbackORM,
    UserProfileORM,
    utc_now,
)

MigrationFn = Callable[[AsyncConnection], Awaitable[None]]


async def _v1_initial_schema(conn: AsyncConnection) -> None:
    """Create initial conversations, messages, message_sources, and indexes."""
    await conn.run_sync(Base.metadata.create_all)


async def _v2_app_settings(conn: AsyncConnection) -> None:
    """Create app_settings table for non-secret user preferences."""
    await conn.run_sync(
        lambda sync_conn: AppSettingsORM.__table__.create(  # type: ignore[attr-defined]
            sync_conn, checkfirst=True
        )
    )


async def _v3_pci_tables(conn: AsyncConnection) -> None:
    """Create Personal Cognitive Intelligence (PCI) tables safely without altering existing data."""
    pci_tables = [
        UserProfileORM.__table__,  # type: ignore[attr-defined]
        PersonalKnowledgeORM.__table__,  # type: ignore[attr-defined]
        ProfileObservationORM.__table__,  # type: ignore[attr-defined]
        ProfileEvidenceORM.__table__,  # type: ignore[attr-defined]
        ProfileVersionORM.__table__,  # type: ignore[attr-defined]
        UserFeedbackORM.__table__,  # type: ignore[attr-defined]
        ProfileUpdateJobORM.__table__,  # type: ignore[attr-defined]
    ]

    def _create(sync_conn) -> None:  # type: ignore[no-untyped-def]
        for table in pci_tables:
            table.create(sync_conn, checkfirst=True)

    await conn.run_sync(_create)


async def _v4_personal_knowledge_structure(conn: AsyncConnection) -> None:
    """Add category, value, and scope columns to personal_knowledge for explicit & domain memory."""
    rows = (await conn.execute(text("PRAGMA table_info(personal_knowledge)"))).fetchall()
    existing_cols = {str(row[1]) for row in rows}
    if "category" not in existing_cols:
        await conn.execute(
            text(
                "ALTER TABLE personal_knowledge ADD COLUMN category VARCHAR(48) NOT NULL DEFAULT 'domain_preference'"
            )
        )
    if "value" not in existing_cols:
        await conn.execute(
            text("ALTER TABLE personal_knowledge ADD COLUMN value TEXT NOT NULL DEFAULT ''")
        )
    if "scope" not in existing_cols:
        await conn.execute(
            text(
                "ALTER TABLE personal_knowledge ADD COLUMN scope VARCHAR(24) NOT NULL DEFAULT 'domain'"
            )
        )
    await conn.execute(
        text(
            "CREATE INDEX IF NOT EXISTS ix_personal_knowledge_scope_cat "
            "ON personal_knowledge (scope, category)"
        )
    )


async def _add_col_if_missing(
    conn: AsyncConnection,
    table_name: str,
    col_name: str,
    ddl_type: str,
) -> None:
    rows = (await conn.execute(text(f"PRAGMA table_info({table_name})"))).fetchall()
    existing = {str(r[1]) for r in rows}
    if col_name not in existing:
        await conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {ddl_type}"))


async def _v5_provenance_and_historical_intelligence(conn: AsyncConnection) -> None:
    """Add provenance, reversible archival metadata, historical ingestion tables, and FTS5 index."""
    await _add_col_if_missing(conn, "personal_knowledge", "review_reason", "TEXT")
    await _add_col_if_missing(conn, "personal_knowledge", "previous_status", "VARCHAR(24)")

    await _add_col_if_missing(conn, "profile_observations", "review_reason", "TEXT")
    await _add_col_if_missing(conn, "profile_observations", "previous_status", "VARCHAR(24)")
    await _add_col_if_missing(
        conn,
        "profile_observations",
        "extraction_method",
        "VARCHAR(48) NOT NULL DEFAULT 'pci_v1'",
    )

    await _add_col_if_missing(
        conn,
        "profile_evidence",
        "source_role",
        "VARCHAR(24) NOT NULL DEFAULT 'user'",
    )
    await _add_col_if_missing(
        conn,
        "profile_evidence",
        "source_hash",
        "VARCHAR(64) NOT NULL DEFAULT ''",
    )
    await conn.execute(
        text(
            "CREATE INDEX IF NOT EXISTS ix_profile_evidence_source_hash "
            "ON profile_evidence (observation_id, source_hash)"
        )
    )

    new_tables = [
        ConversationInsightORM.__table__,  # type: ignore[attr-defined]
        ConversationIngestionCheckpointORM.__table__,  # type: ignore[attr-defined]
        HistoricalIngestionRunORM.__table__,  # type: ignore[attr-defined]
    ]

    def _create_new(sync_conn) -> None:  # type: ignore[no-untyped-def]
        for table in new_tables:
            table.create(sync_conn, checkfirst=True)

    await conn.run_sync(_create_new)

    # Create FTS5 virtual table + sync triggers for fast historical message retrieval
    try:
        await conn.execute(
            text(
                "CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5("
                "message_id UNINDEXED, conversation_id UNINDEXED, role UNINDEXED, "
                "created_at UNINDEXED, content)"
            )
        )
        await conn.execute(
            text(
                "INSERT INTO messages_fts (message_id, conversation_id, role, created_at, content) "
                "SELECT id, conversation_id, role, created_at, content FROM messages "
                "WHERE id NOT IN (SELECT message_id FROM messages_fts)"
            )
        )
        await conn.execute(
            text(
                "CREATE TRIGGER IF NOT EXISTS messages_fts_ai AFTER INSERT ON messages BEGIN "
                "INSERT INTO messages_fts (message_id, conversation_id, role, created_at, content) "
                "VALUES (new.id, new.conversation_id, new.role, new.created_at, new.content); "
                "END"
            )
        )
        await conn.execute(
            text(
                "CREATE TRIGGER IF NOT EXISTS messages_fts_ad AFTER DELETE ON messages BEGIN "
                "DELETE FROM messages_fts WHERE message_id = old.id; "
                "END"
            )
        )
    except Exception:
        # Fallback cleanly if SQLite FTS5 extension is unavailable in an exotic environment
        pass


async def _v6_domain_intelligence_profiles(conn: AsyncConnection) -> None:
    """Add proficiency tiers, validation tracking on personal_knowledge, and domain_profiles table."""
    await _add_col_if_missing(
        conn,
        "personal_knowledge",
        "proficiency_tier",
        "VARCHAR(32) NOT NULL DEFAULT 'unknown'",
    )
    await _add_col_if_missing(
        conn,
        "personal_knowledge",
        "validation_status",
        "VARCHAR(24) NOT NULL DEFAULT 'unverified'",
    )
    await _add_col_if_missing(
        conn,
        "personal_knowledge",
        "evidence_count",
        "INTEGER NOT NULL DEFAULT 1",
    )
    await _add_col_if_missing(
        conn,
        "personal_knowledge",
        "contradiction_count",
        "INTEGER NOT NULL DEFAULT 0",
    )
    await _add_col_if_missing(
        conn,
        "personal_knowledge",
        "last_reviewed_at",
        "DATETIME",
    )

    await conn.execute(
        text(
            "UPDATE personal_knowledge SET validation_status = CASE "
            "WHEN status = 'user_confirmed' THEN 'user_confirmed' "
            "WHEN status = 'needs_review' THEN 'needs_review' "
            "WHEN status = 'archived' THEN 'archived' "
            "ELSE 'unverified' END"
        )
    )
    await conn.execute(
        text(
            "UPDATE personal_knowledge SET proficiency_tier = CASE "
            "WHEN category = 'domain_experience' THEN 'practical_experience' "
            "WHEN category = 'domain_expertise' THEN 'practical_experience' "
            "WHEN category IN ('domain_preference', 'communication_preference', 'learning_preference') THEN 'preference' "
            "WHEN category = 'domain_knowledge' THEN 'theoretical_knowledge' "
            "ELSE 'unknown' END "
            "WHERE proficiency_tier = 'unknown'"
        )
    )

    await conn.run_sync(
        lambda sync_conn: DomainProfileORM.__table__.create(sync_conn, checkfirst=True)  # type: ignore[attr-defined]
    )


async def _v7_guided_cognitive_discovery(conn: AsyncConnection) -> None:
    """Add discovery session/turn persistence and link columns on existing PCI observations/evidence."""
    await _add_col_if_missing(
        conn,
        "profile_observations",
        "discovery_session_id",
        "VARCHAR(36)",
    )
    await _add_col_if_missing(
        conn,
        "profile_evidence",
        "discovery_session_id",
        "VARCHAR(36)",
    )

    discovery_tables = [
        CognitiveDiscoverySessionORM.__table__,  # type: ignore[attr-defined]
        CognitiveDiscoveryTurnORM.__table__,  # type: ignore[attr-defined]
    ]

    def _create_discovery(sync_conn) -> None:  # type: ignore[no-untyped-def]
        for table in discovery_tables:
            table.create(sync_conn, checkfirst=True)

    await conn.run_sync(_create_discovery)


async def _v8_personal_cognitive_model(conn: AsyncConnection) -> None:
    """Add versioned Personal Cognitive Model snapshot table (pcm_versions)."""
    await conn.run_sync(
        lambda sync_conn: PersonalCognitiveModelVersionORM.__table__.create(  # type: ignore[attr-defined]
            sync_conn, checkfirst=True
        )
    )


async def _v9_continuous_learning_evolution(conn: AsyncConnection) -> None:
    """Add job priorities, temporal observation state, learning pause toggle, and learning telemetry."""
    await _add_col_if_missing(
        conn,
        "user_profile",
        "learning_paused",
        "BOOLEAN NOT NULL DEFAULT 0",
    )
    await _add_col_if_missing(
        conn,
        "profile_observations",
        "last_confirmed_at",
        "DATETIME",
    )
    await _add_col_if_missing(
        conn,
        "profile_observations",
        "temporal_state",
        "VARCHAR(24) NOT NULL DEFAULT 'current'",
    )
    await _add_col_if_missing(
        conn,
        "profile_observations",
        "temporal_note",
        "TEXT",
    )
    await _add_col_if_missing(
        conn,
        "profile_update_jobs",
        "priority",
        "INTEGER NOT NULL DEFAULT 2",
    )
    await _add_col_if_missing(
        conn,
        "profile_update_jobs",
        "job_type",
        "VARCHAR(32) NOT NULL DEFAULT 'turn_learning'",
    )
    await _add_col_if_missing(
        conn,
        "profile_update_jobs",
        "result_summary_json",
        "TEXT NOT NULL DEFAULT '{}'",
    )
    await conn.execute(
        text(
            "UPDATE profile_observations "
            "SET last_confirmed_at = updated_at "
            "WHERE status = 'user_confirmed' AND last_confirmed_at IS NULL"
        )
    )
    await conn.run_sync(
        lambda sync_conn: LearningMetricsORM.__table__.create(  # type: ignore[attr-defined]
            sync_conn, checkfirst=True
        )
    )


async def _v10_cognitive_twin_decisions(conn: AsyncConnection) -> None:
    """Add structured decision_episodes and decision_predictions tables for Cognitive Twin."""

    def _create_twin_tables(sync_conn) -> None:
        DecisionEpisodeORM.__table__.create(sync_conn, checkfirst=True)  # type: ignore[attr-defined]
        DecisionPredictionORM.__table__.create(sync_conn, checkfirst=True)  # type: ignore[attr-defined]

    await conn.run_sync(_create_twin_tables)


async def _v11_skills_and_computer_control(conn: AsyncConnection) -> None:
    """Add skill_approval_requests and skill_audit_logs tables for Part 10 governance."""

    def _create_skill_tables(sync_conn) -> None:
        SkillApprovalRequestORM.__table__.create(sync_conn, checkfirst=True)  # type: ignore[attr-defined]
        SkillAuditLogORM.__table__.create(sync_conn, checkfirst=True)  # type: ignore[attr-defined]

    await conn.run_sync(_create_skill_tables)


MIGRATIONS: list[tuple[int, str, MigrationFn]] = [
    (1, "initial_schema", _v1_initial_schema),
    (2, "app_settings", _v2_app_settings),
    (3, "personal_cognitive_intelligence", _v3_pci_tables),
    (4, "personal_knowledge_structure", _v4_personal_knowledge_structure),
    (5, "provenance_and_historical_intelligence", _v5_provenance_and_historical_intelligence),
    (6, "domain_intelligence_profiles", _v6_domain_intelligence_profiles),
    (7, "guided_cognitive_discovery", _v7_guided_cognitive_discovery),
    (8, "personal_cognitive_model", _v8_personal_cognitive_model),
    (9, "continuous_learning_evolution", _v9_continuous_learning_evolution),
    (10, "cognitive_twin_decisions", _v10_cognitive_twin_decisions),
    (11, "skills_and_computer_control", _v11_skills_and_computer_control),
]


async def apply_migrations(engine: AsyncEngine) -> list[int]:
    """Create schema_migrations table if absent and apply pending migrations in order."""
    async with engine.begin() as conn:
        await conn.run_sync(
            lambda sync_conn: SchemaMigrationORM.__table__.create(  # type: ignore[attr-defined]
                sync_conn, checkfirst=True
            )
        )

    applied_versions: set[int] = set()
    async with AsyncSession(bind=engine, expire_on_commit=False) as session:
        rows = (await session.execute(select(SchemaMigrationORM.version))).scalars().all()
        applied_versions.update(rows)

    newly_applied: list[int] = []
    for version, name, migration_fn in MIGRATIONS:
        if version in applied_versions:
            continue

        async with engine.begin() as conn:
            await migration_fn(conn)

        async with AsyncSession(bind=engine, expire_on_commit=False) as session:
            session.add(
                SchemaMigrationORM(
                    version=version,
                    name=name,
                    applied_at=utc_now(),
                )
            )
            await session.commit()

        newly_applied.append(version)

    return newly_applied
