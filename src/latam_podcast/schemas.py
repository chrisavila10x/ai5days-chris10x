"""Strict Pydantic v2 JSON I/O schemas for podcast tools and web manifests (Rubric 1.3)."""

from __future__ import annotations

import copy
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _validate_safe_relative_path(
    value: str,
    *,
    field_name: str,
    disallow_docs_prefix: bool = False,
) -> str:
    """Reject absolute paths, Windows drive letters, backslashes, or parent traversal."""
    if not value or value.startswith("/") or "\\" in value:
        raise ValueError(f"{field_name} must be a relative POSIX path, got '{value}'.")
    if len(value) >= 2 and value[1] == ":":
        raise ValueError(f"{field_name} must not contain a drive prefix, got '{value}'.")
    posix_path = PurePosixPath(value)
    if posix_path.is_absolute() or ".." in posix_path.parts or Path(value).is_absolute():
        raise ValueError(f"{field_name} must not escape the docs directory, got '{value}'.")
    if disallow_docs_prefix and posix_path.parts and posix_path.parts[0] == "docs":
        raise ValueError(
            f"{field_name} must be relative to docs/ without a 'docs/' prefix, got '{value}'."
        )
    return value


def _validate_calendar_sequence_and_cadence(episodes: list[CalendarEntry]) -> None:
    expected_numbers = list(range(1, len(episodes) + 1))
    actual_numbers = [ep.episode_number for ep in episodes]
    if actual_numbers != expected_numbers:
        raise ValueError(
            f"episodes must be numbered sequentially 1..{len(episodes)}, got {actual_numbers}."
        )

    dates = [date.fromisoformat(ep.release_date) for ep in episodes]
    for idx in range(1, len(dates)):
        delta_days = (dates[idx] - dates[idx - 1]).days
        if not (13 <= delta_days <= 15):
            raise ValueError(
                f"Biweekly cadence violated between episode {idx} ({dates[idx - 1]}) "
                f"and episode {idx + 1} ({dates[idx]}): delta={delta_days} days "
                "(expected 13..15 days)."
            )


class CalendarEntry(BaseModel):
    """Single biweekly episode entry in the 1-year LATAM AI Transformation podcast calendar."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    episode_number: int = Field(
        ...,
        ge=1,
        le=27,
        description=(
            "1-based episode index in the 1-year biweekly calendar (1..26 typical, max 27)."
        ),
    )
    release_date: str = Field(
        ...,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Scheduled biweekly release date in ISO-8601 YYYY-MM-DD format.",
    )
    title: str = Field(
        ...,
        min_length=5,
        max_length=200,
        description="Compelling Spanish episode title focused on AI transformation in LATAM.",
    )
    latam_region_or_country: str = Field(
        ...,
        min_length=2,
        max_length=100,
        description=(
            "Primary LATAM country or subregion featured "
            "(e.g., 'México', 'Brasil', 'Cono Sur', 'Región Andina')."
        ),
    )
    topic_summary: str = Field(
        ...,
        min_length=20,
        max_length=1000,
        description="Concise Spanish summary of the AI transformation theme and key takeaways.",
    )
    guest_archetype: str = Field(
        ...,
        min_length=3,
        max_length=200,
        description="Synthetic guest persona/role archetype (e.g., 'Directora de IA en fintech').",
    )
    visual_theme: str = Field(
        ...,
        min_length=10,
        max_length=500,
        description="Visual motif in Spanish/English to guide episode cover artwork generation.",
    )

    @field_validator("release_date")
    @classmethod
    def _validate_iso_date(cls, value: str) -> str:
        date.fromisoformat(value)
        return value


class PodcastCalendar(BaseModel):
    """Complete 1-year biweekly Spanish podcast calendar (~26 episodes)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    podcast_title: str = Field(
        ...,
        min_length=3,
        max_length=200,
        description="Official Spanish podcast title.",
    )
    language: Literal["es", "es-419"] = Field(
        ...,
        description="Spanish language BCP-47 tag ('es-419' for Latin American Spanish or 'es').",
    )
    cadence: Literal["biweekly"] = Field(
        ...,
        description="Biweekly release cadence across 1 year.",
    )
    episodes: list[CalendarEntry] = Field(
        ...,
        min_length=24,
        max_length=27,
        description="Full 1-year biweekly list of episodes (target 26).",
    )

    @model_validator(mode="after")
    def _validate_sequence_and_cadence(self) -> PodcastCalendar:
        _validate_calendar_sequence_and_cadence(self.episodes)
        return self


class DialogueTurn(BaseModel):
    """Single spoken line in a multi-speaker Spanish podcast script."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    speaker: str = Field(
        ...,
        min_length=2,
        max_length=60,
        description="Host persona name (e.g., 'Sofía' or 'Mateo') matching TTS speaker config.",
    )
    style: str = Field(
        ...,
        min_length=2,
        max_length=200,
        description=(
            "Vocal delivery style direction for Gemini 3.8 TTS speech_metadata "
            "(e.g., 'warm, curious, upbeat')."
        ),
    )
    text: str = Field(
        ...,
        min_length=2,
        max_length=4000,
        description="Verbatim Spanish spoken dialogue line without speaker prefix.",
    )


class EpisodeScript(BaseModel):
    """Complete ~15-minute Spanish multi-speaker podcast script for one episode."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    episode_number: int = Field(
        ...,
        ge=1,
        le=27,
        description="Episode number matching the PodcastCalendar entry.",
    )
    title: str = Field(
        ...,
        min_length=5,
        max_length=200,
        description="Episode title in Spanish.",
    )
    estimated_duration_minutes: float = Field(
        ...,
        ge=10.0,
        le=22.0,
        description="Estimated spoken duration in minutes (target ~15.0 min).",
    )
    word_count: int = Field(
        ...,
        ge=1500,
        le=4500,
        description="Total Spanish word count across all turns (~2100-2400 words for 15 min).",
    )
    turns: list[DialogueTurn] = Field(
        ...,
        min_length=10,
        description="Ordered sequence of multi-speaker Spanish dialogue turns.",
    )

    @model_validator(mode="after")
    def _validate_turns_and_word_count(self) -> EpisodeScript:
        actual_words = sum(len(turn.text.split()) for turn in self.turns)
        if actual_words < 1500:
            raise ValueError(
                f"EpisodeScript actual spoken word count across turns is {actual_words}, "
                "which is below the 1500-word minimum for a ~15-minute episode."
            )
        tolerance = max(50, int(0.15 * actual_words))
        if abs(self.word_count - actual_words) > tolerance:
            raise ValueError(
                f"EpisodeScript declared word_count={self.word_count} disagrees with "
                f"actual spoken word count={actual_words} (max allowed delta={tolerance})."
            )
        speakers = {turn.speaker.casefold() for turn in self.turns}
        if len(speakers) < 2:
            raise ValueError(
                "EpisodeScript must include at least 2 distinct speakers for a multi-host podcast."
            )
        return self


class EpisodeScriptsBundle(BaseModel):
    """Bundle containing scripts for exactly two produced episodes."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    episodes: list[EpisodeScript] = Field(
        ...,
        min_length=2,
        max_length=2,
        description="Exactly two complete episode scripts.",
    )

    @model_validator(mode="after")
    def _validate_distinct_episodes(self) -> EpisodeScriptsBundle:
        numbers = {ep.episode_number for ep in self.episodes}
        if len(numbers) != 2:
            raise ValueError("EpisodeScriptsBundle must contain 2 distinct episode_number values.")
        return self


class EpisodeArtwork(BaseModel):
    """Generated cover artwork metadata and Spanish graphical description for one episode."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    episode_number: int = Field(
        ...,
        ge=1,
        le=27,
        description="Episode number corresponding to the produced episode.",
    )
    image_path: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description=(
            "Path to the generated episode artwork file (e.g., 'assets/images/episode_01.png')."
        ),
    )
    mime_type: Literal["image/png", "image/jpeg"] = Field(
        ...,
        description="Image MIME type returned by gemini-nano-banana-2.1.",
    )
    graphical_description: str = Field(
        ...,
        min_length=30,
        max_length=2000,
        description="Rich Spanish graphical description of the cover artwork for web display.",
    )
    prompt_used: str = Field(
        ...,
        min_length=10,
        max_length=2000,
        description="Sanitized prompt passed to gemini-nano-banana-2.1.",
    )


class EpisodeAudio(BaseModel):
    """Synthesized multi-speaker Spanish WAV audio metadata for one episode."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    episode_number: int = Field(
        ...,
        ge=1,
        le=27,
        description="Episode number corresponding to the synthesized audio.",
    )
    audio_path: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Path to the generated WAV audio file (e.g., 'assets/audio/episode_01.wav').",
    )
    mime_type: Literal["audio/wav"] = Field(
        ...,
        description="Audio MIME type (RIFF WAV).",
    )
    duration_seconds: float = Field(
        ...,
        gt=0.0,
        le=3600.0,
        description="Exact WAV duration in seconds computed from frames / sample_rate.",
    )
    sample_rate_hz: int = Field(
        ...,
        ge=8000,
        le=96000,
        description="WAV sample rate in Hz (typically 24000).",
    )


class ProducedEpisodeManifestItem(BaseModel):
    """Produced episode entry embedded in docs/data/podcast_data.json and episodes_manifest.js."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    episode_number: int = Field(..., ge=1, le=27, description="Episode number.")
    title: str = Field(..., min_length=5, max_length=200, description="Spanish episode title.")
    release_date: str = Field(
        ...,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Scheduled release date (YYYY-MM-DD).",
    )
    image_rel_path: str = Field(
        ...,
        min_length=1,
        max_length=300,
        description=(
            "Relative path from docs/ to cover image (e.g., 'assets/images/episode_01.png')."
        ),
    )
    audio_rel_path: str = Field(
        ...,
        min_length=1,
        max_length=300,
        description="Relative path from docs/ to WAV audio (e.g., 'assets/audio/episode_01.wav').",
    )
    graphical_description: str = Field(
        ...,
        min_length=30,
        max_length=2000,
        description="Spanish graphical description displayed on the static showcase.",
    )
    script_summary: str = Field(
        ...,
        min_length=20,
        max_length=1000,
        description="Spanish summary of the episode script.",
    )
    estimated_duration_minutes: float = Field(
        ...,
        ge=10.0,
        le=22.0,
        description="Estimated episode duration in minutes.",
    )
    duration_seconds: float = Field(
        ...,
        gt=0.0,
        le=3600.0,
        description="Actual audio duration in seconds.",
    )
    turns: list[DialogueTurn] = Field(
        ...,
        min_length=10,
        description="Full Spanish dialogue transcript turns for the episode.",
    )

    @field_validator("release_date")
    @classmethod
    def _validate_release_date(cls, value: str) -> str:
        date.fromisoformat(value)
        return value

    @field_validator("image_rel_path")
    @classmethod
    def _validate_image_rel_path(cls, value: str) -> str:
        return _validate_safe_relative_path(
            value, field_name="image_rel_path", disallow_docs_prefix=True
        )

    @field_validator("audio_rel_path")
    @classmethod
    def _validate_audio_rel_path(cls, value: str) -> str:
        return _validate_safe_relative_path(
            value, field_name="audio_rel_path", disallow_docs_prefix=True
        )


class PublishedManifest(BaseModel):
    """Complete published manifest backing the zero-backend static web showcase."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    podcast_title: str = Field(..., min_length=3, max_length=200, description="Podcast title.")
    language: Literal["es", "es-419"] = Field(..., description="Spanish language tag.")
    cadence: Literal["biweekly"] = Field(..., description="Podcast release cadence.")
    generated_at_utc: str = Field(
        ...,
        min_length=10,
        max_length=64,
        description="ISO-8601 UTC generation timestamp.",
    )
    calendar: list[CalendarEntry] = Field(
        ...,
        min_length=24,
        max_length=27,
        description="Complete 1-year biweekly calendar entries.",
    )
    produced_episodes: list[ProducedEpisodeManifestItem] = Field(
        ...,
        min_length=2,
        max_length=2,
        description="Exactly two fully produced episodes with scripts, images, and audio.",
    )
    site_entry_path: str = Field(
        ...,
        min_length=1,
        max_length=300,
        description="Path to static HTML entrypoint (e.g., 'docs/index.html').",
    )
    data_json_path: str = Field(
        ...,
        min_length=1,
        max_length=300,
        description="Path to JSON data file (e.g., 'docs/data/podcast_data.json').",
    )
    manifest_js_path: str = Field(
        ...,
        min_length=1,
        max_length=300,
        description=(
            "Path to file://-compatible JS manifest (e.g., 'docs/data/episodes_manifest.js')."
        ),
    )

    @field_validator("site_entry_path", "data_json_path", "manifest_js_path")
    @classmethod
    def _validate_manifest_paths(cls, value: str, info: Any) -> str:
        return _validate_safe_relative_path(value, field_name=info.field_name)

    @model_validator(mode="after")
    def _validate_produced_subset_of_calendar(self) -> PublishedManifest:
        _validate_calendar_sequence_and_cadence(self.calendar)

        calendar_by_number = {entry.episode_number: entry for entry in self.calendar}
        produced_numbers = [ep.episode_number for ep in self.produced_episodes]
        if len(set(produced_numbers)) != 2:
            raise ValueError("produced_episodes must contain 2 distinct episode_number values.")

        missing = [num for num in produced_numbers if num not in calendar_by_number]
        if missing:
            raise ValueError(
                f"produced_episodes reference episode numbers absent from calendar: {missing}."
            )

        for ep in self.produced_episodes:
            cal_entry = calendar_by_number[ep.episode_number]
            if ep.title != cal_entry.title:
                raise ValueError(
                    f"produced_episodes[{ep.episode_number}] title '{ep.title}' does not match "
                    f"calendar title '{cal_entry.title}'."
                )
            if ep.release_date != cal_entry.release_date:
                raise ValueError(
                    f"produced_episodes[{ep.episode_number}] release_date '{ep.release_date}' "
                    f"does not match calendar release_date '{cal_entry.release_date}'."
                )
        return self


class ToolErrorResponse(BaseModel):
    """Guided structured error response returned to ADK LLM agents for recovery (Rubric 1.4)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    status: Literal["error"] = Field(
        default="error",
        description="Fixed error status discriminator.",
    )
    error_code: str = Field(
        ...,
        min_length=2,
        max_length=80,
        pattern=r"^[A-Z0-9_]+$",
        description="Machine-readable uppercase snake_case error code.",
    )
    message: str = Field(
        ...,
        min_length=5,
        max_length=1000,
        description="Clear human-readable error message without secrets or PII.",
    )
    recovery_instructions: str = Field(
        ...,
        min_length=10,
        max_length=1500,
        description="Actionable recovery steps enabling the LLM agent to self-correct.",
    )


class ToolSuccessResponse(BaseModel):
    """Structured tool completion response returned to ADK LLM agents."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    status: Literal["success", "pending_confirmation"] = Field(
        default="success",
        description="Tool completion status.",
    )
    tool_name: str = Field(
        ...,
        min_length=2,
        max_length=100,
        description="Verb-noun name of the tool that produced this response.",
    )
    summary: str = Field(
        ...,
        min_length=5,
        max_length=1000,
        description="Concise summary of the completed action and outputs.",
    )
    artifact_paths: list[str] = Field(
        default_factory=list,
        description="Paths of artifacts written by the tool.",
    )
    state_key: str | None = Field(
        default=None,
        description="ADK session state key updated by this tool, if applicable.",
    )
    metadata_items: list[str] = Field(
        default_factory=list,
        description="Optional typed 'key=value' metadata strings (avoids untyped dict schemas).",
    )


ALL_SCHEMA_MODELS: tuple[type[BaseModel], ...] = (
    CalendarEntry,
    PodcastCalendar,
    DialogueTurn,
    EpisodeScript,
    EpisodeScriptsBundle,
    EpisodeArtwork,
    EpisodeAudio,
    ProducedEpisodeManifestItem,
    PublishedManifest,
    ToolErrorResponse,
    ToolSuccessResponse,
)


def _inline_refs(node: Any, defs: dict[str, Any]) -> Any:
    if isinstance(node, dict):
        if "$ref" in node:
            ref = node["$ref"]
            prefix = "#/$defs/"
            if isinstance(ref, str) and ref.startswith(prefix):
                target_name = ref[len(prefix) :]
                if target_name in defs:
                    resolved = copy.deepcopy(defs[target_name])
                    extra = {k: v for k, v in node.items() if k != "$ref"}
                    if isinstance(resolved, dict) and extra:
                        resolved.update(extra)
                    return _inline_refs(resolved, defs)
        return {k: _inline_refs(v, defs) for k, v in node.items()}
    if isinstance(node, list):
        return [_inline_refs(item, defs) for item in node]
    return node


def _strip_keys(node: Any, strip_keys: frozenset[str]) -> Any:
    if isinstance(node, dict):
        return {k: _strip_keys(v, strip_keys) for k, v in node.items() if k not in strip_keys}
    if isinstance(node, list):
        return [_strip_keys(item, strip_keys) for item in node]
    return node


def export_gemini_json_schema(
    model_cls: type[BaseModel],
    *,
    inline_defs: bool = False,
    strip_keys: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Export a Pydantic v2 JSON Schema compatible with Gemini response_json_schema."""
    schema = model_cls.model_json_schema()
    if inline_defs:
        defs = schema.pop("$defs", {})
        schema = _inline_refs(schema, defs)
    if strip_keys:
        schema = _strip_keys(schema, strip_keys)
    return schema


def export_json_schemas(
    *,
    inline_defs: bool = False,
    strip_keys: frozenset[str] = frozenset(),
) -> dict[str, dict[str, Any]]:
    """Export JSON Schemas for all M1 podcast I/O and manifest models."""
    return {
        cls.__name__: export_gemini_json_schema(
            cls,
            inline_defs=inline_defs,
            strip_keys=strip_keys,
        )
        for cls in ALL_SCHEMA_MODELS
    }


__all__ = [
    "CalendarEntry",
    "PodcastCalendar",
    "DialogueTurn",
    "EpisodeScript",
    "EpisodeScriptsBundle",
    "EpisodeArtwork",
    "EpisodeAudio",
    "ProducedEpisodeManifestItem",
    "PublishedManifest",
    "ToolErrorResponse",
    "ToolSuccessResponse",
    "ALL_SCHEMA_MODELS",
    "export_gemini_json_schema",
    "export_json_schemas",
]
