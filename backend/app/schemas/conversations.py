"""Pydantic request and response schemas for conversation management APIs."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class ConversationCreateRequest(BaseModel):
    """Request payload for creating a new conversation."""

    id: str | None = Field(default=None, min_length=1, max_length=64)
    title: str | None = Field(default=None, max_length=200)
    metadata: dict[str, Any] | None = None

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ConversationUpdateRequest(BaseModel):
    """Request payload for updating conversation title or archive flag."""

    title: str | None = Field(default=None, min_length=1, max_length=200)
    is_archived: bool | None = None

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Conversation title cannot be blank.")
        return cleaned


class ConversationSummaryResponse(BaseModel):
    """Summary metadata for a stored conversation."""

    id: str
    title: str
    created_at: str
    updated_at: str
    last_message_at: str | None = None
    is_archived: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    message_count: int = 0


class PersistedSourceResponse(BaseModel):
    """Persisted research source metadata returned with an assistant message."""

    id: str
    source_id: str
    citation_number: int | None = None
    title: str
    url: str
    publisher: str | None = None
    description: str | None = None
    published_at: str | None = None
    updated_at: str | None = None
    event_date: str | None = None
    retrieved_at: str
    fetch_status: str
    fetch_method: str | None = None
    browser_rendered: bool = False
    classification: str | None = None
    classification_reason: str | None = None
    syndicated_from: str | None = None
    is_breaking: bool | None = None
    source_type: str = "web"
    fetch_error: str | None = None


class PersistedMessageResponse(BaseModel):
    """Persisted user or assistant message with restored tool activities and citations."""

    id: str
    conversation_id: str
    role: str
    content: str
    created_at: str
    status: str
    sequence_number: int
    tool_activities: list[dict[str, Any]] = Field(default_factory=list)
    verification_status: str | None = None
    counts: dict[str, Any] | None = None
    model: str | None = None
    error: str | None = None
    weather_widget: dict[str, Any] | None = None
    citations: list[PersistedSourceResponse] = Field(default_factory=list)
    failed_sources: list[PersistedSourceResponse] = Field(default_factory=list)


class ConversationDetailResponse(BaseModel):
    """Full conversation payload with ordered messages and restored sources."""

    id: str
    title: str
    created_at: str
    updated_at: str
    last_message_at: str | None = None
    is_archived: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    messages: list[PersistedMessageResponse] = Field(default_factory=list)
