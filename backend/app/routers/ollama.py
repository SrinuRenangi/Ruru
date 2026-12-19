"""Ollama status and model verification endpoints."""

from fastapi import APIRouter, Depends, Query

from app.dependencies import get_ollama_service
from app.schemas.ollama import OllamaModelsResponse, OllamaStatusResponse
from app.services.ollama_service import OllamaService

router = APIRouter(prefix="/api/ollama", tags=["ollama"])


@router.get("/status", response_model=OllamaStatusResponse)
async def ollama_status(
    model: str | None = Query(default=None, description="Optional model name to verify."),
    ollama_service: OllamaService = Depends(get_ollama_service),
) -> OllamaStatusResponse:
    """Check whether the local Ollama daemon is running and the model is available."""
    return await ollama_service.check_status(model=model)


@router.get("/models", response_model=OllamaModelsResponse)
async def ollama_models(
    model: str | None = Query(default=None, description="Optional model name to verify."),
    ollama_service: OllamaService = Depends(get_ollama_service),
) -> OllamaModelsResponse:
    """List locally available Ollama models and verify the configured model."""
    return await ollama_service.get_models_status(model=model)
