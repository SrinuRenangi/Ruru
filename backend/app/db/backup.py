"""Verified SQLite online backup and independent read-only verification utilities."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class BackupVerificationReport:
    """Result of an online SQLite backup and independent integrity/query check."""

    backup_path: Path
    source_path: Path
    integrity_ok: bool
    schema_version: int | None
    table_counts: dict[str, int]
    size_bytes: int


def verify_sqlite_backup(backup_path: Path) -> tuple[bool, int | None, dict[str, int]]:
    """Open a SQLite backup independently in read-only mode and verify integrity + counts."""
    uri = f"file:{backup_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.cursor()
        integrity_row = cur.execute("PRAGMA integrity_check").fetchone()
        integrity_ok = bool(integrity_row and str(integrity_row[0]).lower() == "ok")

        tables = [
            str(r[0])
            for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' AND name NOT LIKE '%_fts%' ORDER BY name"
            ).fetchall()
        ]
        counts: dict[str, int] = {}
        for t in tables:
            counts[t] = int(cur.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0])

        schema_version: int | None = None
        if "schema_migrations" in counts:
            row = cur.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
            schema_version = int(row[0]) if row and row[0] is not None else None

        return integrity_ok, schema_version, counts
    finally:
        conn.close()


def create_verified_sqlite_backup(
    source_db_path: Path,
    *,
    backup_dir: Path | None = None,
    label: str = "pre_part03",
) -> BackupVerificationReport:
    """Create a WAL-safe SQLite online backup and verify it independently."""
    src = Path(source_db_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Source SQLite database does not exist: {src}")

    target_dir = (backup_dir or (src.parent / "backups")).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dst = target_dir / f"{src.stem}_{label}_{ts}.db"

    src_conn = sqlite3.connect(str(src), timeout=10.0)
    dst_conn = sqlite3.connect(str(dst))
    try:
        src_conn.backup(dst_conn)
        dst_conn.commit()
    finally:
        dst_conn.close()
        src_conn.close()

    integrity_ok, schema_version, counts = verify_sqlite_backup(dst)
    if not integrity_ok:
        raise RuntimeError(f"Backup failed SQLite integrity_check: {dst}")

    return BackupVerificationReport(
        backup_path=dst,
        source_path=src,
        integrity_ok=integrity_ok,
        schema_version=schema_version,
        table_counts=counts,
        size_bytes=dst.stat().st_size,
    )
