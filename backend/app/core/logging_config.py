"""Centralized rotating local logging with correlation IDs and secret redaction."""

from __future__ import annotations

import logging
import re
from contextvars import ContextVar
from logging.handlers import RotatingFileHandler
from pathlib import Path

conversation_id_var: ContextVar[str] = ContextVar("conversation_id", default="-")
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

_QUERY_SECRET_RE = re.compile(
    r"([?&](?:api_key|apikey|token|access_token|subscription_token|secret|password|key)=)([^&\s]+)",
    re.IGNORECASE,
)
_HEADER_SECRET_RE = re.compile(
    r"(X-Subscription-Token\s*[:=]\s*)([^\s,;'\"]+)",
    re.IGNORECASE,
)


def redact_sensitive_text(text: str, extra_secrets: list[str] | None = None) -> str:
    """Mask query credentials, tokens, and configured API keys in log output."""
    if not text:
        return text
    masked = _QUERY_SECRET_RE.sub(r"\1***", text)
    masked = _HEADER_SECRET_RE.sub(r"\1***", masked)
    if extra_secrets:
        for secret in extra_secrets:
            if secret and len(secret) >= 6 and secret in masked:
                masked = masked.replace(secret, "***")
    return masked


class CorrelationFilter(logging.Filter):
    """Attach correlation IDs (conversation_id and request_id) to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        conv = conversation_id_var.get("-")
        req = request_id_var.get("-")
        record.conv_id = conv[:12] if conv != "-" else "-"
        record.req_id = req[:12] if req != "-" else "-"
        return True


class RedactingFilter(logging.Filter):
    """Redact credentials and sensitive URL tokens before log formatting."""

    def __init__(self, extra_secrets: list[str] | None = None) -> None:
        super().__init__()
        self.extra_secrets = [s for s in (extra_secrets or []) if s and len(s) >= 6]

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_sensitive_text(record.msg, self.extra_secrets)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_sensitive_text(a, self.extra_secrets) if isinstance(a, str) else a
                    for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_sensitive_text(v, self.extra_secrets) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


_LOGGING_CONFIGURED = False
_ACTIVE_LOG_FILE: Path | None = None


def get_active_log_file() -> Path | None:
    """Return the path of the active rotating log file, if configured."""
    return _ACTIVE_LOG_FILE


def configure_logging(
    *,
    log_dir: Path,
    level: int = logging.INFO,
    extra_secrets: list[str] | None = None,
) -> Path | None:
    """Configure root console and rotating file logging safely (idempotent across reloads)."""
    global _LOGGING_CONFIGURED, _ACTIVE_LOG_FILE

    root = logging.getLogger()
    app_logger = logging.getLogger("app")
    app_logger.setLevel(level)

    # Update secret redaction filter if already configured
    if _LOGGING_CONFIGURED:
        for h in root.handlers:
            for flt in h.filters:
                if isinstance(flt, RedactingFilter) and extra_secrets:
                    for secret in extra_secrets:
                        if secret and len(secret) >= 6 and secret not in flt.extra_secrets:
                            flt.extra_secrets.append(secret)
        return _ACTIVE_LOG_FILE

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | [conv=%(conv_id)s req=%(req_id)s] | %(name)s | %(message)s"
    )
    corr_filter = CorrelationFilter()
    redact_filter = RedactingFilter(extra_secrets=extra_secrets)

    if not root.handlers:
        console = logging.StreamHandler()
        console.setLevel(level)
        console.setFormatter(formatter)
        console.addFilter(corr_filter)
        console.addFilter(redact_filter)
        root.addHandler(console)
        root.setLevel(level)
    else:
        for existing in root.handlers:
            if not any(isinstance(f, CorrelationFilter) for f in existing.filters):
                existing.addFilter(corr_filter)
            if not any(isinstance(f, RedactingFilter) for f in existing.filters):
                existing.addFilter(redact_filter)

    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "local_news_ai.log"
        rotating = RotatingFileHandler(
            log_file,
            maxBytes=5_000_000,
            backupCount=5,
            encoding="utf-8",
        )
        rotating.setLevel(level)
        rotating.setFormatter(formatter)
        rotating.addFilter(corr_filter)
        rotating.addFilter(redact_filter)
        root.addHandler(rotating)
        _ACTIVE_LOG_FILE = log_file
    except OSError:
        _ACTIVE_LOG_FILE = None

    _LOGGING_CONFIGURED = True
    return _ACTIVE_LOG_FILE
