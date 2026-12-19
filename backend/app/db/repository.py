"""Repository layer for persistent SQLite conversations, messages, and source metadata."""

from __future__ import annotations

import json
import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import selectinload

from app.db.database import DatabaseManager
from app.db.models import ConversationORM, MessageORM, MessageSourceORM, utc_now
from app.schemas.chat import ChatMessage

MAX_PERSISTED_DESCRIPTION_CHARS = 500


class InvalidConversationIdError(ValueError):
    """Raised when a conversation ID is not a valid UUID."""


class ConversationNotFoundError(LookupError):
    """Raised when a requested conversation does not exist."""


def validate_conversation_uuid(raw_id: str) -> str:
    """Validate and normalize a strict UUID string for REST endpoints."""
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise InvalidConversationIdError("Conversation ID must not be empty.")
    try:
        parsed = uuid.UUID(raw_id.strip())
    except ValueError as exc:
        raise InvalidConversationIdError(
            f"Invalid conversation ID '{raw_id}'. Expected a valid UUID."
        ) from exc
    return str(parsed)


def normalize_session_to_uuid(raw_id: str) -> str:
    """Return a valid UUID string, mapping non-UUID legacy session IDs deterministically."""
    cleaned = raw_id.strip()
    if not cleaned:
        raise InvalidConversationIdError("Conversation/session ID must not be empty.")
    try:
        return str(uuid.UUID(cleaned))
    except ValueError:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"local-news-ai:{cleaned}"))


def summarize_conversation_title(text: str, max_len: int = 48) -> str:
    """Generate a clean short conversation title from the first user message."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return "New Chat"
    if len(cleaned) <= max_len:
        return cleaned
    return f"{cleaned[:max_len].rstrip()}..."


def _dump_json(data: dict[str, Any] | None) -> str | None:
    if not data:
        return None
    return json.dumps(data, ensure_ascii=False)


def _load_json(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _source_orm_to_dict(src: MessageSourceORM) -> dict[str, Any]:
    return {
        "id": src.id,
        "source_id": src.source_id,
        "citation_number": src.citation_number,
        "title": src.title,
        "url": src.url,
        "publisher": src.publisher,
        "description": src.description,
        "published_at": src.published_at,
        "updated_at": src.updated_at,
        "event_date": src.event_date,
        "retrieved_at": src.retrieved_at,
        "fetch_status": src.fetch_status,
        "fetch_method": src.fetch_method,
        "browser_rendered": src.browser_rendered,
        "classification": src.classification,
        "classification_reason": src.classification_reason,
        "syndicated_from": src.syndicated_from,
        "is_breaking": src.is_breaking,
        "source_type": src.source_type,
        "fetch_error": src.fetch_error,
    }


def _message_orm_to_dict(
    msg: MessageORM,
    sources_override: list[MessageSourceORM] | None = None,
) -> dict[str, Any]:
    meta = _load_json(msg.metadata_json)
    source_rows = sources_override if sources_override is not None else msg.sources
    all_sources = [_source_orm_to_dict(src) for src in source_rows]
    citations = sorted(
        [s for s in all_sources if s["fetch_status"] != "failed" and s["citation_number"] is not None],
        key=lambda item: int(item["citation_number"]),
    )
    failed_sources = [s for s in all_sources if s["fetch_status"] == "failed"]

    return {
        "id": msg.id,
        "conversation_id": msg.conversation_id,
        "role": msg.role,
        "content": msg.content,
        "created_at": msg.created_at.isoformat(),
        "status": msg.status,
        "sequence_number": msg.sequence_number,
        "tool_activities": meta.get("tool_activities", []),
        "verification_status": meta.get("verification_status"),
        "counts": meta.get("counts"),
        "model": meta.get("model"),
        "error": meta.get("error"),
        "weather_widget": meta.get("weather_widget"),
        "citations": citations,
        "failed_sources": failed_sources,
    }


class ConversationRepository:
    """Async repository encapsulating all SQLite reads/writes for conversations."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    async def list_conversations(
        self,
        *,
        include_archived: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return conversations ordered by most recent message or update timestamp."""
        safe_limit = max(1, min(limit, 500))
        async with self.db.session() as session:
            msg_count_subq = (
                select(
                    MessageORM.conversation_id,
                    func.count(MessageORM.id).label("msg_count"),
                )
                .group_by(MessageORM.conversation_id)
                .subquery()
            )
            stmt = (
                select(
                    ConversationORM,
                    func.coalesce(msg_count_subq.c.msg_count, 0).label("message_count"),
                )
                .outerjoin(msg_count_subq, ConversationORM.id == msg_count_subq.c.conversation_id)
                .order_by(
                    func.coalesce(
                        ConversationORM.last_message_at, ConversationORM.updated_at
                    ).desc(),
                    ConversationORM.created_at.desc(),
                )
                .limit(safe_limit)
            )
            if not include_archived:
                stmt = stmt.where(ConversationORM.is_archived.is_(False))

            rows = (await session.execute(stmt)).all()
            return [
                {
                    "id": conv.id,
                    "title": conv.title,
                    "created_at": conv.created_at.isoformat(),
                    "updated_at": conv.updated_at.isoformat(),
                    "last_message_at": (
                        conv.last_message_at.isoformat() if conv.last_message_at else None
                    ),
                    "is_archived": conv.is_archived,
                    "metadata": _load_json(conv.metadata_json),
                    "message_count": int(msg_count),
                }
                for conv, msg_count in rows
            ]

    async def create_conversation(
        self,
        *,
        conversation_id: str | None = None,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create and persist a new conversation record."""
        conv_id = (
            validate_conversation_uuid(conversation_id)
            if conversation_id is not None
            else str(uuid.uuid4())
        )
        cleaned_title = (title or "").strip()[:200] or "New Chat"
        now = utc_now()

        async with self.db.session() as session:
            existing = await session.get(ConversationORM, conv_id)
            if existing is not None:
                return {
                    "id": existing.id,
                    "title": existing.title,
                    "created_at": existing.created_at.isoformat(),
                    "updated_at": existing.updated_at.isoformat(),
                    "last_message_at": (
                        existing.last_message_at.isoformat()
                        if existing.last_message_at
                        else None
                    ),
                    "is_archived": existing.is_archived,
                    "metadata": _load_json(existing.metadata_json),
                    "message_count": 0,
                }

            conv = ConversationORM(
                id=conv_id,
                title=cleaned_title,
                created_at=now,
                updated_at=now,
                last_message_at=None,
                is_archived=False,
                metadata_json=_dump_json(metadata),
            )
            session.add(conv)
            await session.flush()
            return {
                "id": conv.id,
                "title": conv.title,
                "created_at": conv.created_at.isoformat(),
                "updated_at": conv.updated_at.isoformat(),
                "last_message_at": None,
                "is_archived": conv.is_archived,
                "metadata": metadata or {},
                "message_count": 0,
            }

    async def get_conversation_detail(self, conversation_id: str) -> dict[str, Any]:
        """Retrieve a conversation with chronologically ordered messages and sources."""
        conv_id = validate_conversation_uuid(conversation_id)
        async with self.db.session() as session:
            stmt = (
                select(ConversationORM)
                .where(ConversationORM.id == conv_id)
                .options(
                    selectinload(ConversationORM.messages).selectinload(MessageORM.sources)
                )
            )
            conv = (await session.execute(stmt)).scalar_one_or_none()
            if conv is None:
                raise ConversationNotFoundError(
                    f"Conversation '{conv_id}' was not found."
                )

            ordered_messages = sorted(conv.messages, key=lambda m: m.sequence_number)
            return {
                "id": conv.id,
                "title": conv.title,
                "created_at": conv.created_at.isoformat(),
                "updated_at": conv.updated_at.isoformat(),
                "last_message_at": (
                    conv.last_message_at.isoformat() if conv.last_message_at else None
                ),
                "is_archived": conv.is_archived,
                "metadata": _load_json(conv.metadata_json),
                "messages": [_message_orm_to_dict(m) for m in ordered_messages],
            }

    async def update_conversation(
        self,
        conversation_id: str,
        *,
        title: str | None = None,
        is_archived: bool | None = None,
    ) -> dict[str, Any]:
        """Update a conversation's title or archive flag."""
        conv_id = validate_conversation_uuid(conversation_id)
        async with self.db.session() as session:
            conv = await session.get(ConversationORM, conv_id)
            if conv is None:
                raise ConversationNotFoundError(
                    f"Conversation '{conv_id}' was not found."
                )
            if title is not None:
                cleaned = title.strip()[:200]
                if not cleaned:
                    raise ValueError("Conversation title cannot be blank.")
                conv.title = cleaned
            if is_archived is not None:
                conv.is_archived = bool(is_archived)
            conv.updated_at = utc_now()
            await session.flush()

            msg_count = (
                await session.execute(
                    select(func.count(MessageORM.id)).where(
                        MessageORM.conversation_id == conv_id
                    )
                )
            ).scalar_one()

            return {
                "id": conv.id,
                "title": conv.title,
                "created_at": conv.created_at.isoformat(),
                "updated_at": conv.updated_at.isoformat(),
                "last_message_at": (
                    conv.last_message_at.isoformat() if conv.last_message_at else None
                ),
                "is_archived": conv.is_archived,
                "metadata": _load_json(conv.metadata_json),
                "message_count": int(msg_count),
            }

    async def delete_conversation(self, conversation_id: str) -> None:
        """Delete a conversation and cascade-delete its messages and sources."""
        conv_id = validate_conversation_uuid(conversation_id)
        async with self.db.session() as session:
            conv = await session.get(ConversationORM, conv_id)
            if conv is None:
                raise ConversationNotFoundError(
                    f"Conversation '{conv_id}' was not found."
                )
            await session.delete(conv)

    async def get_completed_history_messages(
        self,
        conversation_id: str,
        *,
        limit: int = 40,
    ) -> list[ChatMessage]:
        """Fetch completed chronological user/assistant turns strictly for this conversation."""
        conv_id = validate_conversation_uuid(conversation_id)
        async with self.db.session() as session:
            stmt = (
                select(MessageORM)
                .where(
                    MessageORM.conversation_id == conv_id,
                    MessageORM.status == "completed",
                    MessageORM.role.in_(("user", "assistant")),
                )
                .order_by(MessageORM.sequence_number.asc())
            )
            rows = (await session.execute(stmt)).scalars().all()
            valid = [
                ChatMessage(role=row.role, content=row.content)  # type: ignore[arg-type]
                for row in rows
                if row.content.strip()
            ]
            return valid[-limit:]

    async def append_user_message(
        self,
        conversation_id: str,
        content: str,
        *,
        request_id: str | None = None,
    ) -> tuple[dict[str, Any], bool, dict[str, Any] | None]:
        """Persist a user message at the start of execution with duplicate-request protection."""
        conv_id = validate_conversation_uuid(conversation_id)
        now = utc_now()

        async with self.db.session() as session:
            conv = await session.get(ConversationORM, conv_id)
            if conv is None:
                conv = ConversationORM(
                    id=conv_id,
                    title=summarize_conversation_title(content),
                    created_at=now,
                    updated_at=now,
                    last_message_at=now,
                    is_archived=False,
                )
                session.add(conv)
                await session.flush()

            existing_msgs = (
                await session.execute(
                    select(MessageORM)
                    .where(MessageORM.conversation_id == conv_id)
                    .options(selectinload(MessageORM.sources))
                    .order_by(MessageORM.sequence_number.asc())
                )
            ).scalars().all()

            if request_id:
                for idx, prev in enumerate(existing_msgs):
                    prev_meta = _load_json(prev.metadata_json)
                    if prev.role == "user" and prev_meta.get("request_id") == request_id:
                        following_completed = None
                        for nxt in existing_msgs[idx + 1 :]:
                            if nxt.role == "assistant" and nxt.status == "completed":
                                following_completed = _message_orm_to_dict(nxt)
                                break
                            if nxt.role == "user":
                                break
                        return _message_orm_to_dict(prev), True, following_completed

            max_seq = existing_msgs[-1].sequence_number if existing_msgs else 0
            next_seq = max_seq + 1

            msg = MessageORM(
                id=str(uuid.uuid4()),
                conversation_id=conv_id,
                role="user",
                content=content,
                created_at=now,
                status="completed",
                metadata_json=_dump_json({"request_id": request_id} if request_id else None),
                sequence_number=next_seq,
            )
            session.add(msg)

            if conv.title == "New Chat" and not any(m.role == "user" for m in existing_msgs):
                conv.title = summarize_conversation_title(content)
            conv.updated_at = now
            conv.last_message_at = now
            await session.flush()

            return _message_orm_to_dict(msg, sources_override=[]), False, None

    async def append_assistant_message(
        self,
        conversation_id: str,
        *,
        content: str,
        status: str,
        metadata: dict[str, Any] | None = None,
        sources: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Persist the final, interrupted, or failed assistant message and source metadata."""
        conv_id = validate_conversation_uuid(conversation_id)
        now = utc_now()

        async with self.db.session() as session:
            conv = await session.get(ConversationORM, conv_id)
            if conv is None:
                raise ConversationNotFoundError(
                    f"Conversation '{conv_id}' was not found."
                )

            max_seq = (
                await session.execute(
                    select(func.coalesce(func.max(MessageORM.sequence_number), 0)).where(
                        MessageORM.conversation_id == conv_id
                    )
                )
            ).scalar_one()
            next_seq = int(max_seq) + 1

            msg_id = str(uuid.uuid4())
            msg = MessageORM(
                id=msg_id,
                conversation_id=conv_id,
                role="assistant",
                content=content,
                created_at=now,
                status=status,
                metadata_json=_dump_json(metadata),
                sequence_number=next_seq,
            )
            session.add(msg)

            seen_source_ids: set[str] = set()
            for src in sources or []:
                sid = str(src.get("source_id") or "").strip()
                if not sid or sid in seen_source_ids:
                    continue
                seen_source_ids.add(sid)

                raw_desc = src.get("description")
                short_desc = (
                    str(raw_desc)[:MAX_PERSISTED_DESCRIPTION_CHARS]
                    if isinstance(raw_desc, str) and raw_desc.strip()
                    else None
                )
                session.add(
                    MessageSourceORM(
                        id=str(uuid.uuid4()),
                        message_id=msg_id,
                        source_id=sid,
                        citation_number=src.get("citation_number"),
                        title=str(src.get("title") or src.get("url") or sid)[:500],
                        url=str(src.get("url") or ""),
                        publisher=(
                            str(src["publisher"])[:255]
                            if src.get("publisher")
                            else None
                        ),
                        description=short_desc,
                        published_at=src.get("published_at"),
                        updated_at=src.get("updated_at"),
                        event_date=src.get("event_date"),
                        retrieved_at=str(src.get("retrieved_at") or now.isoformat()),
                        fetch_status=str(src.get("fetch_status") or "discovered"),
                        fetch_method=src.get("fetch_method"),
                        browser_rendered=bool(src.get("browser_rendered", False)),
                        classification=src.get("classification"),
                        classification_reason=src.get("classification_reason"),
                        syndicated_from=src.get("syndicated_from"),
                        is_breaking=src.get("is_breaking"),
                        source_type=str(src.get("source_type") or "web"),
                        fetch_error=src.get("fetch_error"),
                    )
                )

            conv.updated_at = now
            conv.last_message_at = now
            await session.flush()

            stmt = (
                select(MessageORM)
                .where(MessageORM.id == msg_id)
                .options(selectinload(MessageORM.sources))
            )
            saved_msg = (await session.execute(stmt)).scalar_one()
            return _message_orm_to_dict(saved_msg)
