"""Shared helpers for podcast tools: active settings, state access, guided errors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from latam_podcast.config import PodcastSettings, get_settings
from latam_podcast.schemas import ToolErrorResponse

_ACTIVE_SETTINGS: PodcastSettings | None = None


def set_active_settings(settings: PodcastSettings) -> None:
    """Register the PodcastSettings that every podcast tool must use for this process."""
    global _ACTIVE_SETTINGS
    _ACTIVE_SETTINGS = settings


def get_active_settings() -> PodcastSettings:
    """Return the registered settings, falling back to validated defaults."""
    global _ACTIVE_SETTINGS
    if _ACTIVE_SETTINGS is None:
        _ACTIVE_SETTINGS = get_settings()
    return _ACTIVE_SETTINGS


def guided_error(error_code: str, message: str, recovery_instructions: str) -> dict[str, Any]:
    """Build a ToolErrorResponse dict that tells the LLM exactly how to recover."""
    return ToolErrorResponse(
        error_code=error_code,
        message=message,
        recovery_instructions=recovery_instructions,
    ).model_dump()


def coerce_state_object(value: Any) -> Any:
    """Decode a session-state value that may be a dict, list, or JSON string."""
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("```"):
            text = text.strip("`")
            text = text[text.find("\n") + 1 :] if "\n" in text else text
        return json.loads(text)
    return value


def episode_stem(episode_number: int) -> str:
    """Return the zero-padded asset stem, e.g. ``episode_01``."""
    return f"episode_{episode_number:02d}"


def ensure_inside(base: Path, target: Path) -> Path:
    """Resolve ``target`` and make sure it stays inside ``base`` (path traversal guard)."""
    resolved_base = base.resolve()
    resolved = target.resolve()
    if resolved_base != resolved and resolved_base not in resolved.parents:
        raise ValueError(f"Refusing to write outside the output directory: {target}")
    return resolved
