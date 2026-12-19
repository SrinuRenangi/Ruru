"""Controlled retry helper with exponential backoff and jitter for transient failures."""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")
logger = logging.getLogger(__name__)


async def retry_with_backoff(
    operation: Callable[[], Awaitable[T]],
    *,
    is_retryable: Callable[[Exception], bool],
    max_retries: int = 2,
    base_delay: float = 0.35,
    max_delay: float = 3.0,
    operation_name: str = "network_request",
) -> T:
    """Execute an async operation with bounded exponential backoff + jitter on transient errors."""
    attempt = 0
    while True:
        try:
            return await operation()
        except Exception as exc:
            if attempt >= max_retries or not is_retryable(exc):
                raise
            attempt += 1
            delay = min(max_delay, base_delay * (2 ** (attempt - 1))) + random.uniform(0.0, 0.25)
            logger.warning(
                "Transient failure in %s (%s); retrying attempt %d/%d in %.2fs",
                operation_name,
                type(exc).__name__,
                attempt,
                max_retries,
                delay,
            )
            await asyncio.sleep(delay)
