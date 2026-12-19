"""Companion service package for authenticated local Windows OS automation."""

from app.companion.service import (
    CompanionActionError,
    CompanionAuthError,
    WindowsLocalCompanion,
)

__all__ = [
    "CompanionActionError",
    "CompanionAuthError",
    "WindowsLocalCompanion",
]
