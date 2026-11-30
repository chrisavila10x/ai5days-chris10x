"""Calendar and script persistence callbacks for the output-schema planning agents.

The Calendar and Script agents emit schema-validated JSON (``output_schema``) which ADK stores
in session state under ``podcast_calendar`` / ``episode_scripts``. These callbacks re-validate
that JSON with the strict Pydantic models and persist it for the publisher.
"""

from __future__ import annotations

import json
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.genai import types
from pydantic import ValidationError

from latam_podcast.schemas import EpisodeScriptsBundle, PodcastCalendar
from latam_podcast.tools.common import coerce_state_object, get_active_settings


def validate_podcast_calendar(raw: Any) -> PodcastCalendar:
    """Validate a raw calendar object (dict or JSON text) against the strict schema."""
    return PodcastCalendar.model_validate(coerce_state_object(raw))


def normalize_scripts(raw: Any, calendar: Any = None) -> dict[str, Any]:
    """Recompute derived fields the LLM tends to get wrong, before strict validation.

    word_count is derived from the spoken turns, and each title is copied from the calendar
    entry with the same episode number (when a calendar is available).
    """
    data = coerce_state_object(raw)
    titles: dict[int, str] = {}
    if calendar:
        try:
            cal = coerce_state_object(calendar)
            titles = {int(e["episode_number"]): e["title"] for e in cal["episodes"]}
        except Exception:  # noqa: BLE001
            titles = {}
    for episode in data.get("episodes", []):
        turns = episode.get("turns", [])
        episode["word_count"] = sum(len(str(t.get("text", "")).split()) for t in turns)
        if episode.get("episode_number") in titles:
            episode["title"] = titles[episode["episode_number"]]
    return data


def validate_episode_scripts(raw: Any, calendar: Any = None) -> EpisodeScriptsBundle:
    """Validate a raw scripts bundle (dict or JSON text) against the strict schema."""
    return EpisodeScriptsBundle.model_validate(normalize_scripts(raw, calendar))


def _failure_content(what: str, exc: Exception) -> types.Content:
    detail = str(exc)[:600] if isinstance(exc, ValidationError) else type(exc).__name__
    return types.Content(
        role="model",
        parts=[types.Part.from_text(text=f"{what} no superó la validación estricta: {detail}")],
    )


def persist_calendar_callback(callback_context: CallbackContext) -> types.Content | None:
    """After-agent hook: validate and write the 1-year calendar to ``data/calendar.json``."""
    state = callback_context.state
    try:
        calendar = validate_podcast_calendar(state.get("podcast_calendar"))
    except Exception as exc:  # noqa: BLE001
        return _failure_content("El calendario", exc)
    out = get_active_settings().output_dir / "data" / "calendar.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(calendar.model_dump(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    state["podcast_calendar"] = calendar.model_dump()
    return None


def persist_scripts_callback(callback_context: CallbackContext) -> types.Content | None:
    """After-agent hook: validate and write each episode script to ``data/scripts``."""
    state = callback_context.state
    try:
        bundle = validate_episode_scripts(
            state.get("episode_scripts"), state.get("podcast_calendar")
        )
    except Exception as exc:  # noqa: BLE001
        return _failure_content("Los guiones", exc)
    base = get_active_settings().output_dir / "data" / "scripts"
    base.mkdir(parents=True, exist_ok=True)
    for script in bundle.episodes:
        path = base / f"episode_{script.episode_number:02d}.json"
        path.write_text(
            json.dumps(script.model_dump(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    state["episode_scripts"] = bundle.model_dump()
    return None
