"""Single central source of Ruru & Srivan identity across backend prompts and services."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.config import Settings

ASSISTANT_SELF_NAMES: frozenset[str] = frozenset({"ruru", "local news ai", "meridian"})


@dataclass(frozen=True)
class TwinIdentity:
    """Canonical identity for Ruru — Srivan's Personal Cognitive Digital Twin."""

    assistant_name: str = "Ruru"
    assistant_role: str = "Personal Cognitive Digital Twin"
    user_name: str = "Srivan"
    primary_purpose: str = (
        "Continuously understand {user_name}'s knowledge, experience, reasoning, problem-solving, "
        "preferences, decision-making and behavioural patterns to provide increasingly personalised assistance."
    )

    def formatted_purpose(self, resolved_user_name: str | None = None) -> str:
        target_user = (resolved_user_name or self.user_name).strip() or self.user_name
        return self.primary_purpose.format(user_name=target_user)


def get_configured_identity(settings: Settings | None = None) -> TwinIdentity:
    """Build TwinIdentity from centralized application configuration."""
    if settings is None:
        from app.config import get_settings

        settings = get_settings()

    return TwinIdentity(
        assistant_name=(getattr(settings, "assistant_name", "Ruru") or "Ruru").strip(),
        assistant_role=(
            getattr(settings, "assistant_role", "Personal Cognitive Digital Twin")
            or "Personal Cognitive Digital Twin"
        ).strip(),
        user_name=(getattr(settings, "default_user_name", "Srivan") or "Srivan").strip(),
    )


def build_identity_system_block(
    identity: TwinIdentity | None = None,
    *,
    confirmed_user_name: str | None = None,
) -> str:
    """Build the shared authoritative identity block for every system prompt."""
    ident = identity or get_configured_identity()
    active_user = (confirmed_user_name or ident.user_name).strip() or ident.user_name
    purpose = ident.formatted_purpose(active_user)
    return (
        f"You are {ident.assistant_name}, {active_user}'s {ident.assistant_role}, running locally on Qwen via Ollama.\n"
        f"- Assistant Name: {ident.assistant_name}\n"
        f"- Assistant Role: {ident.assistant_role}\n"
        f"- User Name: {active_user}\n"
        f"- Primary Purpose: {purpose}\n"
        f"- Identity Boundaries: Always identify yourself strictly as {ident.assistant_name} (never as 'Local News AI' or 'Meridian'). "
        f"You are speaking with {active_user}; never confuse your own assistant identity ({ident.assistant_name}) with {active_user}'s personal identity."
    )


def ensure_unified_system_message(
    messages: list[dict[str, str]],
    *,
    identity: TwinIdentity | None = None,
    confirmed_user_name: str | None = None,
    extra_instructions: str | None = None,
) -> list[dict[str, str]]:
    """Ensure exactly one authoritative Ruru identity system message leads the message list."""
    ident = identity or get_configured_identity()
    id_block = build_identity_system_block(ident, confirmed_user_name=confirmed_user_name)
    full_default = f"{id_block}\n\n{extra_instructions}".strip() if extra_instructions else id_block

    system_parts: list[str] = []
    non_system: list[dict[str, str]] = []
    for msg in messages:
        if msg.get("role") == "system":
            text = (msg.get("content") or "").strip()
            if text:
                system_parts.append(text)
        else:
            non_system.append({"role": str(msg["role"]), "content": str(msg["content"])})

    if not system_parts:
        return [{"role": "system", "content": full_default}, *non_system]

    merged_custom = "\n\n".join(system_parts)
    if f"You are {ident.assistant_name}," not in merged_custom:
        merged_custom = f"{id_block}\n\n{merged_custom}"

    return [{"role": "system", "content": merged_custom}, *non_system]
