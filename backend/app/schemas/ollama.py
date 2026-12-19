"""Pydantic schemas for Ollama status and model inspection."""

from pydantic import BaseModel, Field


class OllamaModelInfo(BaseModel):
    """Metadata for a locally available Ollama model."""

    name: str
    model: str | None = None
    size: int | None = None
    digest: str | None = None
    modified_at: str | None = None
    parameter_size: str | None = None
    quantization_level: str | None = None
    family: str | None = None


class OllamaStatusResponse(BaseModel):
    """Connection and configured model status for Ollama."""

    connected: bool
    ollama_base_url: str
    configured_model: str
    model_available: bool
    fallback_model: str | None = None
    fallback_available: bool = False
    available_models: list[str] = Field(default_factory=list)
    error: str | None = None


class OllamaModelsResponse(BaseModel):
    """List of models reported by the local Ollama daemon."""

    connected: bool
    configured_model: str
    model_available: bool
    models: list[OllamaModelInfo] = Field(default_factory=list)
    error: str | None = None
