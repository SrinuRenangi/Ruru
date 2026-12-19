"""Communication & productivity preparation skills (never fake external delivery)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ProductivityDraftInput(BaseModel):
    artifact_type: Literal["email_draft", "calendar_event", "report_outline", "message_draft"]
    recipient_or_audience: str = Field(..., min_length=1, max_length=200)
    subject_or_title: str = Field(..., min_length=2, max_length=200)
    body: str = Field(..., min_length=2, max_length=10_000)


class ExternalDispatchInput(BaseModel):
    channel: Literal["email", "whatsapp", "calendar"]
    recipient: str = Field(..., min_length=2, max_length=200)
    subject: str = Field(default="", max_length=200)
    body: str = Field(..., min_length=1, max_length=5000)


def productivity_create_draft(args: ProductivityDraftInput) -> dict[str, object]:
    """Create a local structured communication or scheduling draft without external sending."""
    return {
        "status": "draft_created",
        "sent_externally": False,
        "artifact_type": args.artifact_type,
        "recipient_or_audience": args.recipient_or_audience.strip(),
        "subject_or_title": args.subject_or_title.strip(),
        "body": args.body.strip(),
    }


def external_send_message(args: ExternalDispatchInput) -> dict[str, object]:
    """High-risk external send placeholder: explicitly reports when no verified external transport is configured."""
    # Never fabricate or simulate sending an external message
    return {
        "sent_externally": False,
        "status": "provider_not_configured",
        "channel": args.channel,
        "recipient": args.recipient.strip(),
        "message": (
            f"External '{args.channel}' connector is not configured with live user credentials; "
            "no message was sent externally."
        ),
    }
