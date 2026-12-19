"""Agentic chat and tool inspection API endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app.agent.agent_models import AgentChatRequest
from app.agent.orchestrator import AgentOrchestrator
from app.agent.tool_registry import ToolRegistry
from app.core.errors import build_sse_error_event
from app.dependencies import (
    get_agent_orchestrator,
    get_ollama_service,
    get_tool_registry,
)
from app.services.ollama_service import (
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaService,
)

router = APIRouter(prefix="/api/agent", tags=["agent"])
logger = logging.getLogger(__name__)


def _format_sse(payload: dict[str, Any]) -> str:
    """Serialize an event dictionary as a Server-Sent Events data frame."""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.get("/tools")
async def list_agent_tools(
    registry: ToolRegistry = Depends(get_tool_registry),
) -> dict[str, Any]:
    """Return registered tool definitions available to the agent."""
    return {
        "tools": registry.to_ollama_tools(),
    }


@router.post("/chat")
async def agent_chat(
    payload: AgentChatRequest,
    request: Request,
    ollama_service: OllamaService = Depends(get_ollama_service),
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
) -> StreamingResponse:
    """Execute the agentic tool-calling loop and stream SSE progress and response events."""
    try:
        await ollama_service.verify_model_available(payload.model)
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

    async def event_stream() -> AsyncIterator[str]:
        try:
            async for event in orchestrator.run_stream(
                request_data=payload,
                is_disconnected=request.is_disconnected,
            ):
                if await request.is_disconnected():
                    logger.info("Client disconnected during agent SSE stream")
                    break
                yield _format_sse(event)
        except asyncio.CancelledError:
            logger.info("Agent SSE stream task cancelled")
            return
        except Exception as exc:
            logger.exception("Unhandled error during agent SSE streaming (%s)", type(exc).__name__)
            yield _format_sse(
                build_sse_error_event(
                    code="agent_stream_error",
                    message=f"Unexpected agent execution error: {exc}",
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
