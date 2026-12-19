"""Centralized, sanitized error taxonomy and FastAPI global exception handlers."""

from __future__ import annotations

import logging
import re
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from app.core.logging_config import redact_sensitive_text

logger = logging.getLogger(__name__)

_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\(?:[^\s'\"<>|]+\\)*[^\s'\"<>|]*")
_POSIX_HOME_RE = re.compile(r"/(?:Users|home|var|etc|opt|srv|root)/[^\s'\"<>|]+")
_SQL_STATE_RE = re.compile(r"\(sqlite3\.[^\)]+\)\s*", re.IGNORECASE)


def sanitize_error_message(message: str | None, fallback: str = "An unexpected error occurred.") -> str:
    """Strip filesystem paths, SQLite driver internals, and credential tokens from errors."""
    if not message:
        return fallback
    cleaned = redact_sensitive_text(str(message).strip())
    cleaned = _WIN_PATH_RE.sub("[local-path]", cleaned)
    cleaned = _POSIX_HOME_RE.sub("[local-path]", cleaned)
    cleaned = _SQL_STATE_RE.sub("", cleaned).strip()
    if len(cleaned) > 400:
        cleaned = f"{cleaned[:397]}..."
    return cleaned or fallback


class AppError(Exception):
    """Base structured application error safe to surface to clients."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        http_status: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        recoverable: bool = True,
        hint: str | None = None,
    ) -> None:
        safe_msg = sanitize_error_message(message)
        super().__init__(safe_msg)
        self.code = code
        self.message = safe_msg
        self.http_status = http_status
        self.recoverable = recoverable
        self.hint = hint


def build_error_payload(
    *,
    code: str,
    message: str,
    recoverable: bool = True,
    hint: str | None = None,
) -> dict[str, Any]:
    """Build consistent JSON and SSE error payload without exposing internal details."""
    safe_msg = sanitize_error_message(message)
    payload: dict[str, Any] = {
        "detail": safe_msg,
        "error": {
            "code": code,
            "message": safe_msg,
            "recoverable": recoverable,
        },
    }
    if hint:
        payload["error"]["hint"] = hint
    return payload


def build_sse_error_event(
    *,
    code: str,
    message: str,
    recoverable: bool = True,
    hint: str | None = None,
) -> dict[str, Any]:
    """Build backwards-compatible SSE error frame containing structured metadata."""
    safe_msg = sanitize_error_message(message)
    ev: dict[str, Any] = {
        "type": "error",
        "error": safe_msg,
        "error_code": code,
        "recoverable": recoverable,
    }
    if hint:
        ev["hint"] = hint
    return ev


def register_exception_handlers(app: FastAPI) -> None:
    """Register global FastAPI exception handlers returning structured sanitized JSON."""

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        logger.warning("Application error [%s]: %s", exc.code, exc.message)
        return JSONResponse(
            status_code=exc.http_status,
            content=build_error_payload(
                code=exc.code,
                message=exc.message,
                recoverable=exc.recoverable,
                hint=exc.hint,
            ),
        )

    @app.exception_handler(HTTPException)
    async def handle_http_exception(_request: Request, exc: HTTPException) -> JSONResponse:
        safe_detail = sanitize_error_message(str(exc.detail or "Request error."))
        code = "http_error"
        if exc.status_code == 400:
            code = "bad_request"
        elif exc.status_code == 404:
            code = "not_found"
        elif exc.status_code == 422:
            code = "validation_error"
        elif exc.status_code == 503:
            code = "service_unavailable"
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_payload(
                code=code,
                message=safe_detail,
                recoverable=exc.status_code >= 500 or exc.status_code in (408, 429),
            ),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        parts: list[str] = []
        for err in exc.errors()[:5]:
            loc = ".".join(str(x) for x in err.get("loc", []) if x != "body") or "request"
            parts.append(f"{loc}: {err.get('msg', 'invalid value')}")
        summary = "; ".join(parts) or "Invalid request parameters."
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=build_error_payload(
                code="validation_error",
                message=summary,
                recoverable=True,
                hint="Check your request fields and allowed value ranges.",
            ),
        )

    @app.exception_handler(SQLAlchemyError)
    async def handle_sqlite_error(_request: Request, exc: SQLAlchemyError) -> JSONResponse:
        logger.error("SQLite database error (%s): %s", type(exc).__name__, sanitize_error_message(str(exc)))
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=build_error_payload(
                code="database_error",
                message="Local SQLite database operation failed. Please retry shortly.",
                recoverable=True,
                hint="Ensure no external tool has locked the local SQLite database file.",
            ),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception (%s)", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=build_error_payload(
                code="internal_error",
                message="An unexpected internal server error occurred.",
                recoverable=True,
                hint="Check local application logs under data/logs/ for details.",
            ),
        )
