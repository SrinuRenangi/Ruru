"""Workspace-sandboxed filesystem skills with strict traversal & secret-file protections."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_SENSITIVE_NAMES: frozenset[str] = frozenset({".env", ".env.local", ".env.production", "id_rsa", "id_ed25519"})
_BLOCKED_SEGMENTS: frozenset[str] = frozenset({".git", ".venv", "node_modules", "__pycache__"})


def resolve_safe_workspace_path(raw_path: str, workspace_root: Path) -> Path:
    """Resolve a path strictly inside workspace_root; block traversal and secret files."""
    root = workspace_root.resolve()
    candidate = Path(raw_path.strip() or ".")
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    try:
        rel = resolved.relative_to(root)
    except ValueError as exc:
        raise PermissionError(
            f"Path '{raw_path}' escapes the allowed workspace boundary."
        ) from exc

    name_lower = resolved.name.lower()
    if name_lower in _SENSITIVE_NAMES or (name_lower.startswith(".env.") and name_lower != ".env.example"):
        raise PermissionError(f"Access to protected credential file '{resolved.name}' is blocked.")
    if any(part.lower() in _BLOCKED_SEGMENTS for part in rel.parts):
        raise PermissionError("Access to internal environment/VCS directories is restricted.")
    return resolved


class FsListInput(BaseModel):
    path: str = Field(default=".", max_length=400)
    max_entries: int = Field(default=60, ge=1, le=200)


class FsSearchInput(BaseModel):
    pattern: str = Field(..., min_length=1, max_length=120)
    path: str = Field(default=".", max_length=400)
    max_results: int = Field(default=40, ge=1, le=100)


class FsReadInput(BaseModel):
    path: str = Field(..., min_length=1, max_length=400)
    max_chars: int = Field(default=8000, ge=100, le=50000)


class FsWriteInput(BaseModel):
    path: str = Field(..., min_length=1, max_length=400)
    content: str = Field(..., max_length=200_000)
    overwrite: bool = False


class FsEditInput(BaseModel):
    path: str = Field(..., min_length=1, max_length=400)
    target: str = Field(..., min_length=1, max_length=20000)
    replacement: str = Field(..., max_length=20000)


class FsDeleteInput(BaseModel):
    path: str = Field(..., min_length=1, max_length=400)


def create_fs_skill_handlers(workspace_root: Path) -> dict[str, Any]:
    """Build workspace-sandboxed filesystem handlers."""

    def fs_list_directory(args: FsListInput) -> dict[str, Any]:
        target = resolve_safe_workspace_path(args.path, workspace_root)
        if not target.exists() or not target.is_dir():
            raise FileNotFoundError(f"Directory not found: '{args.path}'.")
        entries: list[dict[str, Any]] = []
        for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if item.name.lower() in _BLOCKED_SEGMENTS or item.name.lower() in _SENSITIVE_NAMES:
                continue
            entries.append(
                {
                    "name": item.name,
                    "type": "dir" if item.is_dir() else "file",
                    "size_bytes": item.stat().st_size if item.is_file() else None,
                }
            )
            if len(entries) >= args.max_entries:
                break
        return {
            "directory": str(target.relative_to(workspace_root.resolve()) or "."),
            "count": len(entries),
            "entries": entries,
        }

    def fs_search_files(args: FsSearchInput) -> dict[str, Any]:
        base = resolve_safe_workspace_path(args.path, workspace_root)
        if not base.exists() or not base.is_dir():
            raise FileNotFoundError(f"Search base not found: '{args.path}'.")
        needle = args.pattern.strip().lower()
        root_resolved = workspace_root.resolve()
        matches: list[str] = []
        for item in base.rglob("*"):
            if len(matches) >= args.max_results:
                break
            try:
                rel = item.relative_to(root_resolved)
            except ValueError:
                continue
            if any(part.lower() in _BLOCKED_SEGMENTS for part in rel.parts):
                continue
            if item.name.lower() in _SENSITIVE_NAMES:
                continue
            if needle in item.name.lower() or needle in str(rel).lower():
                matches.append(str(rel).replace("\\", "/"))
        return {"pattern": args.pattern, "count": len(matches), "matches": matches}

    def fs_read_file(args: FsReadInput) -> dict[str, Any]:
        target = resolve_safe_workspace_path(args.path, workspace_root)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File not found: '{args.path}'.")
        raw = target.read_text(encoding="utf-8", errors="replace")
        truncated = len(raw) > args.max_chars
        return {
            "path": str(target.relative_to(workspace_root.resolve())).replace("\\", "/"),
            "chars": len(raw),
            "truncated": truncated,
            "content": raw[: args.max_chars],
        }

    def fs_write_file(args: FsWriteInput) -> dict[str, Any]:
        target = resolve_safe_workspace_path(args.path, workspace_root)
        if target.exists() and not args.overwrite:
            raise FileExistsError(f"File '{args.path}' already exists and overwrite=False.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(args.content, encoding="utf-8")
        rel = str(target.relative_to(workspace_root.resolve())).replace("\\", "/")
        return {
            "written": True,
            "path": rel,
            "bytes": len(args.content.encode("utf-8")),
            "files_modified": [rel],
        }

    def fs_edit_file(args: FsEditInput) -> dict[str, Any]:
        target = resolve_safe_workspace_path(args.path, workspace_root)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File not found: '{args.path}'.")
        existing = target.read_text(encoding="utf-8")
        if args.target not in existing:
            raise ValueError("Target snippet was not found in the file.")
        updated = existing.replace(args.target, args.replacement, 1)
        target.write_text(updated, encoding="utf-8")
        rel = str(target.relative_to(workspace_root.resolve())).replace("\\", "/")
        return {"edited": True, "path": rel, "files_modified": [rel]}

    def fs_delete_file(args: FsDeleteInput) -> dict[str, Any]:
        target = resolve_safe_workspace_path(args.path, workspace_root)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File not found: '{args.path}'.")
        rel = str(target.relative_to(workspace_root.resolve())).replace("\\", "/")
        target.unlink()
        return {"deleted": True, "path": rel, "files_modified": [rel]}

    return {
        "fs_list_directory": fs_list_directory,
        "fs_search_files": fs_search_files,
        "fs_read_file": fs_read_file,
        "fs_write_file": fs_write_file,
        "fs_edit_file": fs_edit_file,
        "fs_delete_file": fs_delete_file,
    }
