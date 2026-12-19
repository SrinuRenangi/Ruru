"""Pydantic schemas for chat requests and responses."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChatMessage(BaseModel):
    """Single message in a chat conversation."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1, max_length=100_000)

    @field_validator("content")
    @classmethod
    def validate_non_empty_content(cls, value: str) -> str:
        """Reject whitespace-only message content."""
        if not value.strip():
            raise ValueError("Message content cannot be empty or whitespace only.")
        return value


class ChatRequest(BaseModel):
    """Request payload for chat generation."""

    messages: list[ChatMessage] = Field(..., min_length=1)
    model: str | None = None
    stream: bool = True
    temperature: float | None = Field(default=0.7, ge=0.0, le=2.0)

    @field_validator("model")
    @classmethod
    def validate_model_name(cls, value: str | None) -> str | None:
        """Normalize optional model name and reject blank strings."""
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Model name cannot be blank.")
        return cleaned


class ChatResponse(BaseModel):
    """Non-streaming chat completion response."""

    model: str
    message: ChatMessage
    done: bool = True
