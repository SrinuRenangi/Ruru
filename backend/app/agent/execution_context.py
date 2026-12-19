"""Isolated session and persistent per-conversation execution context management."""

from __future__ import annotations

import asyncio
import copy
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from app.agent.agent_models import ToolExecutionResult
from app.db.repository import ConversationRepository, normalize_session_to_uuid
from app.research.store import ResearchStore
from app.schemas.chat import ChatMessage
from app.schemas.settings import EffectiveResearchSettings


class ExecutionContext:
    """Isolated conversation and tool-execution state for a single agent run."""

    def __init__(
        self,
        session_id: str,
        system_prompt: str,
        prior_messages: list[ChatMessage],
        user_message: str,
        research_store: ResearchStore | None = None,
        research_settings: EffectiveResearchSettings | None = None,
        on_progress: Callable[[str, str], Awaitable[None]] | None = None,
    ) -> None:
        self.session_id = session_id
        self.user_message = user_message
        self.research_store = research_store or ResearchStore()
        self.research_settings = research_settings or EffectiveResearchSettings()
        self.on_progress = on_progress
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt}
        ]
        for msg in prior_messages:
            if msg.role in ("user", "assistant") and msg.content.strip():
                self.messages.append({"role": msg.role, "content": msg.content})
        self.messages.append({"role": "user", "content": user_message})
        self.tool_executions: list[ToolExecutionResult] = []
        self.iterations: int = 0

    async def emit_progress(self, stage: str, message: str) -> None:
        """Emit an intermediate activity status update if a listener is attached."""
        if self.on_progress is not None:
            await self.on_progress(stage, message)

    def append_assistant_tool_calls(
        self,
        content: str,
        tool_calls: list[dict[str, Any]],
    ) -> None:
        """Record the assistant's tool-call turn inside this run's context."""
        self.messages.append(
            {
                "role": "assistant",
                "content": content or "",
                "tool_calls": copy.deepcopy(tool_calls),
            }
        )

    def append_tool_result(self, result: ToolExecutionResult) -> None:
        """Record a tool execution outcome inside this run's context."""
        self.tool_executions.append(result)
        self.messages.append(
            {
                "role": "tool",
                "tool_name": result.tool_name,
                "content": result.to_tool_message_content(),
            }
        )

    def snapshot_messages(self) -> list[dict[str, Any]]:
        """Return a deep copy of messages for safe model invocation."""
        return copy.deepcopy(self.messages)


class SessionContextManager:
    """Manages isolated conversation history via SQLite (with in-memory fallback for unit tests)."""

    def __init__(
        self,
        repository: ConversationRepository | None = None,
        max_history_messages: int = 40,
    ) -> None:
        self.repository = repository
        self.max_history_messages = max_history_messages
        self._sessions: dict[str, list[ChatMessage]] = {}
        self._global_lock = asyncio.Lock()
        self._conv_locks: dict[str, asyncio.Lock] = {}
        self._latest_user_message_ids: dict[str, str] = {}

    def resolve_conversation_id(self, raw_session_or_conv_id: str) -> str:
        """Normalize incoming session/conversation ID into a deterministic UUID when backed by DB."""
        if self.repository is None:
            return raw_session_or_conv_id.strip()
        return normalize_session_to_uuid(raw_session_or_conv_id)

    @asynccontextmanager
    async def conversation_lock(self, conversation_id: str) -> AsyncIterator[None]:
        """Serialize concurrent executions targeting the same conversation_id."""
        conv_key = self.resolve_conversation_id(conversation_id)
        async with self._global_lock:
            lock = self._conv_locks.get(conv_key)
            if lock is None:
                lock = asyncio.Lock()
                self._conv_locks[conv_key] = lock
        async with lock:
            yield

    async def begin_user_turn(
        self,
        *,
        conversation_id: str,
        user_message: str,
        request_id: str | None = None,
    ) -> tuple[str, bool, dict[str, Any] | None]:
        """Persist user message at execution start when repository is active."""
        conv_id = self.resolve_conversation_id(conversation_id)
        if self.repository is None:
            return conv_id, False, None

        user_msg, is_duplicate, replay_assistant = await self.repository.append_user_message(
            conv_id,
            user_message,
            request_id=request_id,
        )
        if user_msg and user_msg.get("id"):
            self._latest_user_message_ids[conv_id] = str(user_msg["id"])
        return conv_id, is_duplicate, replay_assistant

    def get_latest_user_message_id(self, conversation_id: str) -> str | None:
        """Return the DB message ID of the latest user turn in this conversation."""
        conv_id = self.resolve_conversation_id(conversation_id)
        return self._latest_user_message_ids.get(conv_id)

    async def prepare_execution_context(
        self,
        session_id: str,
        user_message: str,
        system_prompt: str,
        client_messages: list[ChatMessage] | None = None,
        research_store: ResearchStore | None = None,
        research_settings: EffectiveResearchSettings | None = None,
        exclude_latest_user_turn: bool = False,
    ) -> ExecutionContext:
        """Build an isolated ExecutionContext from authoritative SQLite history (or memory fallback)."""
        conv_id = self.resolve_conversation_id(session_id)

        if self.repository is not None:
            # Database is the source of truth; do not trust client-supplied history
            db_history = await self.repository.get_completed_history_messages(
                conv_id, limit=self.max_history_messages
            )
            if exclude_latest_user_turn and db_history and db_history[-1].role == "user":
                prior = db_history[:-1]
            else:
                prior = db_history
        else:
            async with self._global_lock:
                if client_messages:
                    sanitized = [
                        ChatMessage(role=m.role, content=m.content)
                        for m in client_messages
                        if m.role in ("user", "assistant") and m.content.strip()
                    ]
                    self._sessions[conv_id] = sanitized[-self.max_history_messages :]
                prior = copy.deepcopy(self._sessions.get(conv_id, []))

        return ExecutionContext(
            session_id=conv_id,
            system_prompt=system_prompt,
            prior_messages=prior,
            user_message=user_message,
            research_store=research_store,
            research_settings=research_settings,
        )

    async def commit_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        *,
        status: str = "completed",
        metadata: dict[str, Any] | None = None,
        sources: list[dict[str, Any]] | None = None,
    ) -> str | None:
        """Persist assistant response and source metadata in SQLite (or memory fallback)."""
        conv_id = self.resolve_conversation_id(session_id)

        if self.repository is not None:
            saved = await self.repository.append_assistant_message(
                conv_id,
                content=assistant_message,
                status=status,
                metadata=metadata,
                sources=sources,
            )
            return str(saved["id"]) if saved and saved.get("id") else None

        if status != "completed" or not assistant_message.strip():
            return None
        async with self._global_lock:
            history = self._sessions.setdefault(conv_id, [])
            history.append(ChatMessage(role="user", content=user_message))
            history.append(ChatMessage(role="assistant", content=assistant_message))
            if len(history) > self.max_history_messages:
                self._sessions[conv_id] = history[-self.max_history_messages :]
        return None

    async def get_session_messages(self, session_id: str) -> list[ChatMessage]:
        """Return chronological turns for a given conversation/session."""
        conv_id = self.resolve_conversation_id(session_id)
        if self.repository is not None:
            return await self.repository.get_completed_history_messages(
                conv_id, limit=self.max_history_messages
            )
        async with self._global_lock:
            return copy.deepcopy(self._sessions.get(conv_id, []))

    async def clear_session(self, session_id: str) -> None:
        """Delete a conversation/session from storage."""
        conv_id = self.resolve_conversation_id(session_id)
        if self.repository is not None:
            await self.repository.delete_conversation(conv_id)
            return
        async with self._global_lock:
            self._sessions.pop(conv_id, None)
