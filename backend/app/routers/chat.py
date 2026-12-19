"""Chat completion endpoint with streaming support."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app.core.errors import build_sse_error_event
from app.core.identity import get_configured_identity
from app.dependencies import get_memory_manager, get_ollama_service
from app.personalization.memory_manager import MemoryManager
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.ollama_service import (
    OllamaConnectionError,
    OllamaGenerationError,
    OllamaModelNotFoundError,
    OllamaService,
)

router = APIRouter(prefix="/api", tags=["chat"])
logger = logging.getLogger(__name__)


def _format_sse(payload: dict[str, Any]) -> str:
    """Serialize a dictionary as a Server-Sent Events data frame."""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/chat", response_model=None)
async def chat(
    payload: ChatRequest,
    request: Request,
    ollama_service: OllamaService = Depends(get_ollama_service),
    memory_manager: MemoryManager = Depends(get_memory_manager),
) -> StreamingResponse | ChatResponse:
    """Stream or return a chat response from the local Ollama model."""
    try:
        target_model = await ollama_service.verify_model_available(payload.model)
    except OllamaConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except OllamaModelNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    try:
        confirmed_user_name = await memory_manager.get_confirmed_user_name()
    except Exception:
        confirmed_user_name = get_configured_identity().user_name

    if not payload.stream:
        try:
            return await ollama_service.chat_once(
                messages=payload.messages,
                model=target_model,
                temperature=payload.temperature,
                confirmed_user_name=confirmed_user_name,
            )
        except OllamaConnectionError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except OllamaModelNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except OllamaGenerationError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

    async def event_stream() -> AsyncIterator[str]:
        try:
            yield _format_sse({"type": "start", "model": target_model})
            async for event in ollama_service.stream_chat(
                messages=payload.messages,
                model=target_model,
                temperature=payload.temperature,
                is_disconnected=request.is_disconnected,
                confirmed_user_name=confirmed_user_name,
            ):
                if await request.is_disconnected():
                    logger.info("Client disconnected during /api/chat SSE stream")
                    break
                yield _format_sse(event)
        except asyncio.CancelledError:
            logger.info("/api/chat SSE stream cancelled")
            return
        except Exception as exc:
            logger.exception("Unexpected error during /api/chat stream (%s)", type(exc).__name__)
            yield _format_sse(
                build_sse_error_event(
                    code="chat_stream_error",
                    message=f"Unexpected streaming error: {exc}",
                    recoverable=True,
                )
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
