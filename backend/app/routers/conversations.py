"""REST endpoints for persistent conversation management."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.db.repository import (
    ConversationNotFoundError,
    ConversationRepository,
    InvalidConversationIdError,
)
from app.dependencies import get_conversation_repository
from app.schemas.conversations import (
    ConversationCreateRequest,
    ConversationDetailResponse,
    ConversationSummaryResponse,
    ConversationUpdateRequest,
)

router = APIRouter(prefix="/api/conversations", tags=["conversations"])


@router.get("", response_model=list[ConversationSummaryResponse])
async def list_conversations(
    include_archived: bool = Query(default=False),
    limit: int = Query(default=100, ge=1, le=500),
    repository: ConversationRepository = Depends(get_conversation_repository),
) -> list[dict]:
    """Return stored conversations ordered by most recent activity."""
    return await repository.list_conversations(
        include_archived=include_archived,
        limit=limit,
    )


@router.post("", response_model=ConversationSummaryResponse, status_code=status.HTTP_201_CREATED)
async def create_conversation(
    payload: ConversationCreateRequest | None = None,
    repository: ConversationRepository = Depends(get_conversation_repository),
) -> dict:
    """Create a new persistent conversation."""
    body = payload or ConversationCreateRequest()
    try:
        return await repository.create_conversation(
            conversation_id=body.id,
            title=body.title,
            metadata=body.metadata,
        )
    except InvalidConversationIdError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get("/{conversation_id}", response_model=ConversationDetailResponse)
async def get_conversation(
    conversation_id: str,
    repository: ConversationRepository = Depends(get_conversation_repository),
) -> dict:
    """Retrieve a conversation, its ordered messages, and persisted citations."""
    try:
        return await repository.get_conversation_detail(conversation_id)
    except InvalidConversationIdError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.patch("/{conversation_id}", response_model=ConversationSummaryResponse)
async def update_conversation(
    conversation_id: str,
    payload: ConversationUpdateRequest,
    repository: ConversationRepository = Depends(get_conversation_repository),
) -> dict:
    """Update a conversation's title or archive status."""
    try:
        return await repository.update_conversation(
            conversation_id,
            title=payload.title,
            is_archived=payload.is_archived,
        )
    except InvalidConversationIdError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.delete("/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    repository: ConversationRepository = Depends(get_conversation_repository),
) -> dict[str, str]:
    """Delete a conversation and cascade-delete its messages and source metadata."""
    try:
        await repository.delete_conversation(conversation_id)
    except InvalidConversationIdError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return {"status": "deleted", "id": conversation_id}
