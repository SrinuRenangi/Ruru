"""SQLAlchemy 2.x ORM models for conversations, messages, message sources, and migrations."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    """Return timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for Local News AI SQLite ORM models."""


class SchemaMigrationORM(Base):
    """Tracks applied database schema versions."""

    __tablename__ = "schema_migrations"

    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    applied_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class ConversationORM(Base):
    """Persistent conversation header."""

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False, default="New Chat")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    last_message_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    is_archived: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    metadata_json: Mapped[str | None] = mapped_column("metadata", Text, nullable=True)

    messages: Mapped[list[MessageORM]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="MessageORM.sequence_number",
    )

    __table_args__ = (
        Index("ix_conversations_archived_updated", "is_archived", "updated_at"),
        Index("ix_conversations_last_message_at", "last_message_at"),
    )


class MessageORM(Base):
    """Persistent message inside a conversation."""

    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="completed")
    metadata_json: Mapped[str | None] = mapped_column("metadata", Text, nullable=True)
    sequence_number: Mapped[int] = mapped_column(Integer, nullable=False)

    conversation: Mapped[ConversationORM] = relationship(back_populates="messages")
    sources: Mapped[list[MessageSourceORM]] = relationship(
        back_populates="message",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="MessageSourceORM.citation_number",
    )

    __table_args__ = (
        UniqueConstraint("conversation_id", "sequence_number", name="uq_messages_conversation_seq"),
        Index("ix_messages_conversation_seq", "conversation_id", "sequence_number"),
    )


class MessageSourceORM(Base):
    """Persistent research source metadata associated with an assistant message."""

    __tablename__ = "message_sources"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    message_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("messages.id", ondelete="CASCADE"),
        nullable=False,
    )
    source_id: Mapped[str] = mapped_column(String(64), nullable=False)
    citation_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    url: Mapped[str] = mapped_column(Text, nullable=False)
    publisher: Mapped[str | None] = mapped_column(String(255), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    published_at: Mapped[str | None] = mapped_column(String(64), nullable=True)
    updated_at: Mapped[str | None] = mapped_column(String(64), nullable=True)
    event_date: Mapped[str | None] = mapped_column(String(64), nullable=True)
    retrieved_at: Mapped[str] = mapped_column(String(64), nullable=False)
    fetch_status: Mapped[str] = mapped_column(String(24), nullable=False, default="discovered")
    fetch_method: Mapped[str | None] = mapped_column(String(24), nullable=True)
    browser_rendered: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    classification: Mapped[str | None] = mapped_column(String(48), nullable=True)
    classification_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    syndicated_from: Mapped[str | None] = mapped_column(String(64), nullable=True)
    is_breaking: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    source_type: Mapped[str] = mapped_column(String(16), nullable=False, default="web")
    fetch_error: Mapped[str | None] = mapped_column(Text, nullable=True)

    message: Mapped[MessageORM] = relationship(back_populates="sources")

    __table_args__ = (
        Index("ix_message_sources_message_citation", "message_id", "citation_number"),
    )


class AppSettingsORM(Base):
    """Persistent non-secret application preferences (singleton row id=1)."""

    __tablename__ = "app_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    research_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="auto")
    default_country: Mapped[str] = mapped_column(String(8), nullable=False, default="IN")
    search_language: Mapped[str] = mapped_column(String(16), nullable=False, default="en")
    ui_language: Mapped[str] = mapped_column(String(16), nullable=False, default="en-IN")
    timezone: Mapped[str] = mapped_column(String(64), nullable=False, default="Asia/Kolkata")
    default_news_freshness: Mapped[str] = mapped_column(String(16), nullable=False, default="auto")
    default_search_results: Mapped[int] = mapped_column(Integer, nullable=False, default=5)
    enable_browser_fallback: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class UserProfileORM(Base):
    """Persistent singleton profile header for Personal Cognitive Intelligence."""

    __tablename__ = "user_profile"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    initial_seeded: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    preferred_depth: Mapped[str] = mapped_column(String(24), nullable=False, default="balanced")
    technical_level: Mapped[str] = mapped_column(String(32), nullable=False, default="advanced")
    challenge_openness: Mapped[str] = mapped_column(String(24), nullable=False, default="high")
    learning_paused: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    communication_style_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class PersonalKnowledgeORM(Base):
    """Stable personal knowledge memory (identity, domain experience/expertise/preferences)."""

    __tablename__ = "personal_knowledge"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    key: Mapped[str] = mapped_column(String(120), nullable=False, unique=True)
    category: Mapped[str] = mapped_column(String(48), nullable=False, default="domain_preference")
    domain: Mapped[str] = mapped_column(String(48), nullable=False, default="general")
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    value: Mapped[str] = mapped_column(Text, nullable=False, default="")
    content: Mapped[str] = mapped_column(Text, nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, default="inferred")
    scope: Mapped[str] = mapped_column(String(24), nullable=False, default="domain")
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.6)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="active")
    proficiency_tier: Mapped[str] = mapped_column(String(32), nullable=False, default="unknown")
    validation_status: Mapped[str] = mapped_column(String(24), nullable=False, default="unverified")
    evidence_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    contradiction_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    review_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    previous_status: Mapped[str | None] = mapped_column(String(24), nullable=True)
    conversation_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="SET NULL"),
        nullable=True,
    )
    message_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    __table_args__ = (
        Index("ix_personal_knowledge_domain_status", "domain", "status"),
        Index("ix_personal_knowledge_scope_cat", "scope", "category"),
    )


class ProfileObservationORM(Base):
    """Derived cognitive, reasoning, learning, communication, and decision observations."""

    __tablename__ = "profile_observations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    slug: Mapped[str] = mapped_column(String(120), nullable=False, unique=True)
    category: Mapped[str] = mapped_column(String(48), nullable=False)
    label: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    domains_json: Mapped[str] = mapped_column("domains", Text, nullable=False, default='["general"]')
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.45)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="tentative")
    review_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    previous_status: Mapped[str | None] = mapped_column(String(24), nullable=True)
    extraction_method: Mapped[str] = mapped_column(String(48), nullable=False, default="pci_v1")
    discovery_session_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    evidence_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    contradiction_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    first_observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    last_observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    last_confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    temporal_state: Mapped[str] = mapped_column(String(24), nullable=False, default="current")
    temporal_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    evidence_items: Mapped[list[ProfileEvidenceORM]] = relationship(
        back_populates="observation",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="ProfileEvidenceORM.created_at.desc()",
    )

    __table_args__ = (
        Index("ix_profile_observations_cat_status", "category", "status"),
    )


class ProfileEvidenceORM(Base):
    """Supporting or contradicting evidence linking an observation to actual conversations/messages."""

    __tablename__ = "profile_evidence"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    observation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("profile_observations.id", ondelete="CASCADE"),
        nullable=False,
    )
    conversation_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="SET NULL"),
        nullable=True,
    )
    message_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    evidence_type: Mapped[str] = mapped_column(String(24), nullable=False, default="supporting")
    discovery_session_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    source_role: Mapped[str] = mapped_column(String(24), nullable=False, default="user")
    source_hash: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    domain: Mapped[str] = mapped_column(String(48), nullable=False, default="general")
    excerpt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    rationale: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    observation: Mapped[ProfileObservationORM] = relationship(back_populates="evidence_items")

    __table_args__ = (
        Index("ix_profile_evidence_obs_created", "observation_id", "created_at"),
        Index("ix_profile_evidence_conv_msg", "conversation_id", "message_id"),
        Index("ix_profile_evidence_source_hash", "observation_id", "source_hash"),
    )


class ProfileVersionORM(Base):
    """Historical snapshot of profile versions and why each update occurred."""

    __tablename__ = "profile_versions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    version_number: Mapped[int] = mapped_column(Integer, nullable=False, unique=True)
    change_summary: Mapped[str] = mapped_column(Text, nullable=False)
    changed_by: Mapped[str] = mapped_column(String(32), nullable=False, default="learning_manager")
    snapshot_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class UserFeedbackORM(Base):
    """Persistent user feedback on answers, depth, and cognitive profile observations."""

    __tablename__ = "user_feedback"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    conversation_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="SET NULL"),
        nullable=True,
    )
    message_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    observation_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("profile_observations.id", ondelete="SET NULL"),
        nullable=True,
    )
    feedback_type: Mapped[str] = mapped_column(String(36), nullable=False)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    target_preference: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    __table_args__ = (
        Index("ix_user_feedback_msg_type", "message_id", "feedback_type"),
    )


class ProfileUpdateJobORM(Base):
    """Persistent background job queue ensuring learning work survives restarts & Ollama outages."""

    __tablename__ = "profile_update_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    user_message_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    assistant_message_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("messages.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    domain: Mapped[str] = mapped_column(String(48), nullable=False, default="general")
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=2)
    job_type: Mapped[str] = mapped_column(String(32), nullable=False, default="turn_learning")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=5)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    result_summary_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    next_retry_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("ix_profile_jobs_status_retry", "status", "next_retry_at"),
    )


class ConversationInsightORM(Base):
    """Structured user-origin insights extracted from persisted conversations (preserving raw messages)."""

    __tablename__ = "conversation_insights"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    message_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    source_role: Mapped[str] = mapped_column(String(24), nullable=False, default="user")
    insight_type: Mapped[str] = mapped_column(String(36), nullable=False)
    domain: Mapped[str] = mapped_column(String(48), nullable=False, default="general")
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    keywords_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    source_hash: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.7)
    extraction_method: Mapped[str] = mapped_column(String(48), nullable=False, default="historical_v1")
    message_timestamp: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    __table_args__ = (
        Index("ix_conv_insights_domain_type", "domain", "insight_type"),
        Index("ix_conv_insights_conv_msg", "conversation_id", "message_id"),
        Index("ix_conv_insights_hash", "conversation_id", "source_hash"),
    )


class ConversationIngestionCheckpointORM(Base):
    """Per-conversation resumable checkpoint for idempotent historical conversation analysis."""

    __tablename__ = "conversation_ingestion_checkpoints"

    conversation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        primary_key=True,
    )
    last_analyzed_sequence: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_analyzed_message_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class HistoricalIngestionRunORM(Base):
    """Batch-level status tracking for historical conversation ingestion runs."""

    __tablename__ = "historical_ingestion_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending")
    total_conversations: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_conversations: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_batches: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completed_batches: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_conversation_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    last_message_seq: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    extracted_insights_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    skipped_duplicates_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class DomainProfileORM(Base):
    """Domain metadata, parent-child hierarchy, and consolidated validation state."""

    __tablename__ = "domain_profiles"

    domain: Mapped[str] = mapped_column(String(64), primary_key=True)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    parent_domain: Mapped[str | None] = mapped_column(String(64), nullable=True)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    related_subjects_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    validation_status: Mapped[str] = mapped_column(String(24), nullable=False, default="unknown")
    is_dynamic: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    first_observed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_observed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    __table_args__ = (
        Index("ix_domain_profiles_parent", "parent_domain"),
    )


class CognitiveDiscoverySessionORM(Base):
    """Persistent Guided Cognitive Discovery session linked to conversations and PCI observations."""

    __tablename__ = "cognitive_discovery_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    conversation_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="SET NULL"),
        nullable=True,
    )
    domain: Mapped[str] = mapped_column(String(64), nullable=False, default="general")
    focus_area: Mapped[str] = mapped_column(String(160), nullable=False, default="Cognitive & decision patterns")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="active")
    target_questions: Mapped[int] = mapped_column(Integer, nullable=False, default=4)
    asked_questions: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    hypotheses_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    summary_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    started_by: Mapped[str] = mapped_column(String(24), nullable=False, default="explicit_user")
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    turns: Mapped[list[CognitiveDiscoveryTurnORM]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="CognitiveDiscoveryTurnORM.turn_number",
    )

    __table_args__ = (
        Index("ix_discovery_sessions_conv_status", "conversation_id", "status"),
        Index("ix_discovery_sessions_domain_status", "domain", "status"),
    )


class CognitiveDiscoveryTurnORM(Base):
    """Individual adaptive scenario/counterprobe turn inside a Guided Cognitive Discovery session."""

    __tablename__ = "cognitive_discovery_turns"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("cognitive_discovery_sessions.id", ondelete="CASCADE"),
        nullable=False,
    )
    turn_number: Mapped[int] = mapped_column(Integer, nullable=False)
    question_type: Mapped[str] = mapped_column(String(32), nullable=False, default="scenario")
    target_hypothesis_slug: Mapped[str] = mapped_column(String(120), nullable=False, default="")
    question_text: Mapped[str] = mapped_column(Text, nullable=False)
    question_message_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    user_answer_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    answer_message_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    reasoning_analysis_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    answered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    session: Mapped[CognitiveDiscoverySessionORM] = relationship(back_populates="turns")

    __table_args__ = (
        UniqueConstraint("session_id", "turn_number", name="uq_discovery_turn_seq"),
        Index("ix_discovery_turns_session", "session_id", "turn_number"),
    )


class PersonalCognitiveModelVersionORM(Base):
    """Auditable versioned snapshot of Ruru's consolidated Personal Cognitive Model (PCM)."""

    __tablename__ = "pcm_versions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    version_number: Mapped[int] = mapped_column(Integer, nullable=False, unique=True)
    previous_version_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    model_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    structured_model_json: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_refs_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    change_description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    consolidation_method: Mapped[str] = mapped_column(String(48), nullable=False, default="pcm_v1")
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    validation_metadata_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    triggered_by: Mapped[str] = mapped_column(String(48), nullable=False, default="manual")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    __table_args__ = (
        Index("ix_pcm_versions_number", "version_number"),
        Index("ix_pcm_versions_hash", "model_hash"),
    )


class LearningMetricsORM(Base):
    """Cumulative observability telemetry for Ruru's continuous learning engine."""

    __tablename__ = "learning_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    messages_processed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    candidates_extracted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    candidates_rejected: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duplicate_candidates: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    valid_observations: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    provisional_observations: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    contradictions_detected: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    job_failures: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    pcm_updates: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    noop_consolidations: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_run_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class DecisionEpisodeORM(Base):
    """Structured real-world decision record grounded in user context and outcomes."""

    __tablename__ = "decision_episodes"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    conversation_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="SET NULL"),
        nullable=True,
    )
    domain: Mapped[str] = mapped_column(String(48), nullable=False, default="general")
    situation: Mapped[str] = mapped_column(Text, nullable=False)
    user_objective: Mapped[str] = mapped_column(Text, nullable=False, default="")
    constraints_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    alternatives_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    decision: Mapped[str] = mapped_column(Text, nullable=False)
    user_stated_reasons: Mapped[str] = mapped_column(Text, nullable=False, default="")
    risk_considered: Mapped[str] = mapped_column(Text, nullable=False, default="")
    expected_outcome: Mapped[str] = mapped_column(Text, nullable=False, default="")
    actual_outcome: Mapped[str | None] = mapped_column(Text, nullable=True)
    subsequent_reflection: Mapped[str | None] = mapped_column(Text, nullable=True)
    evidence_refs_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    __table_args__ = (
        Index("ix_decision_episodes_domain_ts", "domain", "created_at"),
    )


class DecisionPredictionORM(Base):
    """Cognitive Twin simulation & counterfactual prediction with calibration comparison."""

    __tablename__ = "decision_predictions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    domain: Mapped[str] = mapped_column(String(48), nullable=False, default="general")
    scenario: Mapped[str] = mapped_column(Text, nullable=False)
    predicted_approach: Mapped[str] = mapped_column(Text, nullable=False)
    supporting_examples_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    alternatives_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    uncertainties_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    missing_information_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.4)
    pcm_version: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    actual_decision: Mapped[str | None] = mapped_column(Text, nullable=True)
    actual_outcome: Mapped[str | None] = mapped_column(Text, nullable=True)
    user_explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    differences_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    prediction_error: Mapped[float | None] = mapped_column(Float, nullable=True)
    calibration_match: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    compared_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    __table_args__ = (
        Index("ix_decision_predictions_domain_ts", "domain", "created_at"),
    )


class SkillApprovalRequestORM(Base):
    """Explicit user approval gate for moderate/high-risk computer, filesystem, or external skills."""

    __tablename__ = "skill_approval_requests"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    skill_id: Mapped[str] = mapped_column(String(64), nullable=False)
    risk_level: Mapped[str] = mapped_column(String(24), nullable=False, default="high")
    action_summary: Mapped[str] = mapped_column(Text, nullable=False)
    arguments_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    plan_steps_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending")
    decision_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    __table_args__ = (
        Index("ix_skill_approvals_status_ts", "status", "created_at"),
    )


class SkillAuditLogORM(Base):
    """Tamper-evident execution audit log for skill & Windows companion operations."""

    __tablename__ = "skill_audit_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    skill_id: Mapped[str] = mapped_column(String(64), nullable=False)
    category: Mapped[str] = mapped_column(String(32), nullable=False, default="system")
    risk_level: Mapped[str] = mapped_column(String(24), nullable=False, default="low")
    approval_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    arguments_preview: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="success")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    files_modified_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    result_preview: Mapped[str] = mapped_column(Text, nullable=False, default="")
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    __table_args__ = (
        Index("ix_skill_audit_ts", "created_at"),
        Index("ix_skill_audit_skill_status", "skill_id", "status"),
    )
