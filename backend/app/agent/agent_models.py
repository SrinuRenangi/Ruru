"""Pydantic models for agent requests, tool calls, execution results, and streaming events."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas.chat import ChatMessage


class AgentChatRequest(BaseModel):
    """Request payload for the agentic chat endpoint."""

    conversation_id: str | None = Field(default=None, min_length=1, max_length=128)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=100_000)
    request_id: str | None = Field(default=None, min_length=1, max_length=128)
    messages: list[ChatMessage] = Field(
        default_factory=list,
        description="Optional fallback context when no persistent store is attached.",
    )
    model: str | None = None
    temperature: float | None = Field(default=0.2, ge=0.0, le=2.0)

    @field_validator("conversation_id", "session_id", "request_id")
    @classmethod
    def validate_optional_id(cls, value: str | None) -> str | None:
        """Trim optional ID strings and reject blank strings."""
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifier cannot be blank.")
        return cleaned

    @model_validator(mode="after")
    def validate_conversation_identifier(self) -> AgentChatRequest:
        """Require either conversation_id or session_id and keep both synchronized."""
        resolved = self.conversation_id or self.session_id
        if not resolved:
            raise ValueError("Either 'conversation_id' or 'session_id' is required.")
        self.conversation_id = resolved
        if not self.session_id:
            self.session_id = resolved
        return self

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        """Reject whitespace-only user messages."""
        if not value.strip():
            raise ValueError("Message cannot be empty or whitespace only.")
        return value

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str | None) -> str | None:
        """Normalize optional model name and reject blank strings."""
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Model name cannot be blank.")
        return cleaned


class ToolCallRequest(BaseModel):
    """Normalized representation of a model-requested tool call."""

    call_id: str
    name: str
    raw_arguments: Any = Field(default_factory=dict)


class ToolExecutionResult(BaseModel):
    """Structured result returned by the tool executor."""

    call_id: str
    tool_name: str
    success: bool
    output: Any = None
    error: str | None = None
    truncated: bool = False
    duration_ms: int = 0

    def to_tool_message_content(self) -> str:
        """Serialize tool execution result as JSON for the model's tool message."""
        import json

        payload: dict[str, Any] = {
            "tool": self.tool_name,
            "success": self.success,
        }
        if self.success:
            payload["result"] = self.output
            if self.truncated:
                payload["truncated"] = True
        else:
            payload["error"] = self.error or "Tool execution failed."
        return json.dumps(payload, ensure_ascii=False)
