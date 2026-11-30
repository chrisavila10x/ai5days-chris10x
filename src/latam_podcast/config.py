"""Strategic Gemini model routing, parameter policy, and settings (Rubric 3.2)."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from google.genai import types
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TaskRole = Literal["planner", "fast", "image", "tts"]
ThinkingLevel = Literal["minimal", "low", "medium", "high"]

ALLOWED_TEXT_MODELS: frozenset[str] = frozenset(
    {
        "gemini-4-argon",
        "gemini-4-hydrogen",
        "gemini-4-carbon",
        "gemini-4-neon",
        "gemini-3.5-flash-lite",
    }
)
ALLOWED_IMAGE_MODELS: frozenset[str] = frozenset(
    {
        "gemini-nano-banana-2.1",
        "gemini-3-pro-image",
        "gemini-3.1-flash-lite-image",
    }
)
ALLOWED_TTS_MODELS: frozenset[str] = frozenset(
    {
        "gemini-3.8-flash-tts",
        "gemini-3.8-flash-lite-tts",
    }
)
GEMINI_4_MODELS: frozenset[str] = frozenset(
    {
        "gemini-4-argon",
        "gemini-4-hydrogen",
        "gemini-4-carbon",
        "gemini-4-neon",
    }
)

MODEL_ALLOWED_THINKING_LEVELS: dict[str, tuple[str, ...]] = {
    "gemini-4-argon": ("low", "medium", "high"),
    "gemini-4-carbon": ("low", "medium", "high"),
    "gemini-4-hydrogen": ("low", "medium", "high"),
    "gemini-4-neon": ("low", "medium", "high"),
    "gemini-3.5-flash-lite": ("minimal", "low", "medium", "high"),
    "gemini-nano-banana-2.1": ("minimal", "medium", "high"),
    "gemini-3-pro-image": ("minimal", "medium", "high"),
    "gemini-3.1-flash-lite-image": ("minimal", "low", "medium", "high"),
}

DEPRECATED_EXACT_MODELS: frozenset[str] = frozenset(
    {
        "gemini-3.5-flash",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-3-flash-preview",
        "gemini-3.1-pro-preview",
        "gemini-3-pro-preview",
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-image",
        "gemini-3.1-flash-image-preview",
        "gemini-3.1-flash-tts-preview",
        "gemini-omni-1.1-flash",
        "text-embedding-004",
        "embedding-001",
    }
)
DEPRECATED_MODEL_PREFIXES: tuple[str, ...] = (
    "gemini-1.",
    "gemini-2.0",
    "gemini-2.5",
    "imagen-",
    "veo-",
)
FORBIDDEN_SAMPLING_PARAMS: frozenset[str] = frozenset(
    {
        "temperature",
        "top_p",
        "topP",
        "top_k",
        "topK",
        "thinking_budget",
        "thinkingBudget",
        "cached_content",
        "cachedContent",
        "cached_contents",
        "cachedContents",
    }
)


def _normalize_param_key(key: str) -> str:
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key.strip()).replace("-", "_").lower()


_FORBIDDEN_PARAM_KEYS_NORMALIZED: frozenset[str] = frozenset(
    _normalize_param_key(key) for key in FORBIDDEN_SAMPLING_PARAMS
)

_ROLE_RECOMMENDATIONS: dict[TaskRole, str] = {
    "planner": "gemini-4-argon",
    "fast": "gemini-3.5-flash-lite",
    "image": "gemini-nano-banana-2.1",
    "tts": "gemini-3.8-flash-tts",
}
_TASK_ALIAS_MAP: dict[str, TaskRole] = {
    "planner": "planner",
    "calendar": "planner",
    "script": "planner",
    "fast": "fast",
    "summarizer": "fast",
    "compaction": "fast",
    "routing": "fast",
    "consolidation": "fast",
    "image": "image",
    "artwork": "image",
    "tts": "tts",
    "audio": "tts",
}
_ENV_PREFIX = "PODCAST_"


def is_deprecated_model(model_id: str) -> bool:
    """Return True if a model identifier is deprecated or retired under Gemini 4 policy."""
    normalized = model_id.strip().lower()
    if normalized in DEPRECATED_EXACT_MODELS:
        return True
    if any(normalized.startswith(prefix) for prefix in DEPRECATED_MODEL_PREFIXES):
        return True
    return "preview-tts" in normalized or "image-preview" in normalized


def validate_gemini_model(model_id: str, expected_role: TaskRole | None = None) -> str:
    """Validate that a Gemini model ID is current and compatible with its assigned role."""
    cleaned = model_id.strip()
    if not cleaned:
        raise ValueError("Model ID cannot be empty.")

    recommended = (
        _ROLE_RECOMMENDATIONS.get(expected_role, "gemini-4-argon")
        if expected_role
        else "gemini-4-argon"
    )
    if is_deprecated_model(cleaned):
        raise ValueError(f"Model '{cleaned}' is deprecated/shut down; use '{recommended}' instead.")

    if expected_role in {"planner", "fast"}:
        allowed = ALLOWED_TEXT_MODELS
    elif expected_role == "image":
        allowed = ALLOWED_IMAGE_MODELS
    elif expected_role == "tts":
        allowed = ALLOWED_TTS_MODELS
    else:
        allowed = ALLOWED_TEXT_MODELS | ALLOWED_IMAGE_MODELS | ALLOWED_TTS_MODELS

    if cleaned not in allowed:
        allowed_str = ", ".join(sorted(allowed))
        raise ValueError(
            f"Model '{cleaned}' is not permitted for role={expected_role or 'any'}. "
            f"Allowed models: {allowed_str}."
        )
    return cleaned


def _extract_param_mapping(obj: Any) -> dict[str, Any]:
    if isinstance(obj, BaseModel):
        return obj.model_dump(exclude_none=True)
    if isinstance(obj, Mapping):
        return dict(obj)
    raise TypeError(
        f"Expected a mapping or Pydantic BaseModel for generation params, got {type(obj).__name__}."
    )


def _collect_nested_param_keys(params: Mapping[str, Any] | BaseModel) -> dict[str, Any]:
    flattened: dict[str, Any] = {}

    def _walk(node: Any, depth: int = 0) -> None:
        if depth > 5:
            return
        mapping = _extract_param_mapping(node)
        for raw_key, value in mapping.items():
            if value is None:
                continue
            norm_key = _normalize_param_key(str(raw_key))
            flattened[norm_key] = value
            if norm_key in {"thinking_config", "generation_config"} and isinstance(
                value, (Mapping, BaseModel)
            ):
                _walk(value, depth + 1)

    _walk(params)
    return flattened


def validate_gemini_generation_params(
    model_id: str, params: Mapping[str, Any] | BaseModel
) -> dict[str, Any]:
    """Enforce Gemini 4 / 3.5-flash-lite parameter and caching rules."""
    validated_model = validate_gemini_model(model_id)
    flattened = _collect_nested_param_keys(params)

    forbidden_found = sorted(k for k in flattened if k in _FORBIDDEN_PARAM_KEYS_NORMALIZED)
    if forbidden_found:
        raise ValueError(
            "Gemini 4 / 3.5-flash-lite policy forbids sampling, thinking_budget, and explicit "
            f"context cache parameters: {', '.join(forbidden_found)}. Use thinking_level instead."
        )

    thinking_level = flattened.get("thinking_level")
    if thinking_level is not None:
        raw_level = getattr(thinking_level, "value", thinking_level)
        level_norm = str(raw_level).strip().lower()
        allowed_levels = MODEL_ALLOWED_THINKING_LEVELS.get(validated_model)
        if (
            allowed_levels is None
            or level_norm not in allowed_levels
            or not hasattr(types.ThinkingLevel, level_norm.upper())
            or level_norm == "thinking_level_unspecified"
        ):
            raise ValueError(
                f"thinking_level='{raw_level}' is unsupported for '{validated_model}'. "
                f"Allowed levels: {allowed_levels}."
            )

    max_output_tokens = flattened.get("max_output_tokens")
    if validated_model in GEMINI_4_MODELS and max_output_tokens is not None:
        tokens = int(max_output_tokens)
        if not (32768 <= tokens <= 1048576):
            raise ValueError(
                f"Gemini 4 model '{validated_model}' requires max_output_tokens in "
                f"[32768, 1048576], got {tokens}."
            )

    return _extract_param_mapping(params)


class ModelRoute(BaseModel):
    """Explicit routing entry mapping a task role to its Gemini model and API surface."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: TaskRole = Field(..., description="Strategic workload role.")
    model_id: str = Field(..., description="Validated Gemini model identifier.")
    api_surface: Literal["adk_llm", "interactions_api"] = Field(
        ...,
        description="Primary API surface used for this workload.",
    )
    thinking_level: ThinkingLevel | None = Field(
        default=None,
        description="Configured reasoning depth when applicable.",
    )
    max_output_tokens: int | None = Field(
        default=None,
        description="Maximum output token budget when applicable.",
    )
    rationale: str = Field(..., description="Engineering rationale for this routing decision.")


class PodcastSettings(BaseModel):
    """Runtime settings for the LATAM AI Podcast multi-agent ADK system."""

    model_config = ConfigDict(extra="forbid", validate_default=True)

    planner_model: str = Field(
        default="gemini-4-argon",
        description="Strong reasoning Gemini 4 model for 1-year calendar and 15-minute scripts.",
    )
    fast_model: str = Field(
        default="gemini-3.5-flash-lite",
        description="Fast low-cost Gemini model for event compaction, routing, and memory.",
    )
    image_model: str = Field(
        default="gemini-nano-banana-2.1",
        description="Current Gemini image generation model for episode cover artwork.",
    )
    tts_model: str = Field(
        default="gemini-3.8-flash-tts",
        description="Current Gemini multi-speaker TTS model for Spanish podcast audio.",
    )
    thinking_level: Literal["low", "medium", "high"] = Field(
        default="medium",
        description="Reasoning depth for Gemini 4 planner models.",
    )
    fast_thinking_level: Literal["minimal", "low", "medium", "high"] = Field(
        default="minimal",
        description="Reasoning depth for fast_model tasks.",
    )
    planner_max_output_tokens: int = Field(
        default=65536,
        ge=32768,
        le=1048576,
        description="Max output tokens for Gemini 4 planner calls (>=32768 per Gemini 4 policy).",
    )
    enable_explicit_context_cache: Literal[False] = Field(
        default=False,
        description="Must remain False on Gemini 4 models (explicit caching is unsupported).",
    )
    output_dir: Path = Field(
        default=Path("docs"),
        description="Root output directory for static showcase, manifests, and generated assets.",
    )
    db_path: Path = Field(
        default=Path(".local/podcast_studio.db"),
        description="SQLite database path for persistent ADK session state and memory.",
    )
    auto_approve_hitl: bool = Field(
        default=False,
        description="If True, programmatically approves HITL checkpoints for CI/automated runs.",
    )
    compaction_interval: int = Field(
        default=4,
        ge=1,
        le=50,
        description="Invocation count interval for ADK EventsCompactionConfig.",
    )
    compaction_overlap_size: int = Field(
        default=1,
        ge=0,
        le=10,
        description="Overlap size for ADK EventsCompactionConfig.",
    )
    podcast_title: str = Field(
        default="Transformación de IA en LATAM",
        min_length=3,
        max_length=200,
        description="Spanish podcast title.",
    )
    language: Literal["es", "es-419"] = Field(
        default="es-419",
        description="Target Spanish BCP-47 language tag.",
    )
    cadence: Literal["biweekly"] = Field(
        default="biweekly",
        description="Release cadence across the 1-year calendar.",
    )
    episode_count_target: int = Field(
        default=26,
        ge=24,
        le=27,
        description="Target number of biweekly episodes in the 1-year calendar.",
    )
    produced_episode_count: int = Field(
        default=2,
        ge=2,
        le=2,
        description="Exact number of episodes to script, illustrate, and synthesize.",
    )
    target_episode_duration_minutes: float = Field(
        default=15.0,
        ge=12.0,
        le=20.0,
        description="Target duration per produced episode in minutes.",
    )
    tts_chunk_max_tokens: int = Field(
        default=6000,
        ge=500,
        le=7500,
        description="Max input tokens per TTS request chunk (safely below 8192 limit).",
    )
    otel_service_name: str = Field(
        default="latam-ai-podcast-adk",
        min_length=1,
        max_length=100,
        description="OpenTelemetry service.name resource attribute.",
    )
    otel_exporter_otlp_endpoint: str | None = Field(
        default=None,
        description="Optional OTLP endpoint URL; local JSONL span export always runs offline.",
    )

    def __init__(self, **data: Any) -> None:
        merged: dict[str, Any] = {}
        for env_key, env_val in os.environ.items():
            if env_key.startswith(_ENV_PREFIX):
                field_name = env_key[len(_ENV_PREFIX) :].lower()
                if field_name:
                    merged[field_name] = env_val
        merged.update(data)
        super().__init__(**merged)

    @classmethod
    def from_env(
        cls,
        *,
        load_dotenv_file: bool = False,
        dotenv_path: Path | str | None = None,
        **overrides: Any,
    ) -> PodcastSettings:
        """Instantiate settings, optionally loading a .env file without overriding process env.

        ``load_dotenv_file`` defaults to ``False`` for deterministic unit tests; CLI
        entrypoints such as ``runner.py`` should explicitly pass ``load_dotenv_file=True``.
        """
        if load_dotenv_file or dotenv_path is not None:
            from dotenv import find_dotenv, load_dotenv

            if dotenv_path is not None:
                resolved = Path(dotenv_path)
                if resolved.is_file():
                    load_dotenv(dotenv_path=resolved, override=False)
            else:
                cwd_dotenv = Path.cwd() / ".env"
                if cwd_dotenv.is_file():
                    load_dotenv(dotenv_path=cwd_dotenv, override=False)
                else:
                    discovered = find_dotenv(usecwd=True)
                    if discovered:
                        load_dotenv(dotenv_path=discovered, override=False)
        return cls(**overrides)

    @field_validator("enable_explicit_context_cache", mode="before")
    @classmethod
    def _coerce_false_env_bool(cls, value: Any) -> Any:
        if isinstance(value, str) and value.strip().lower() in {"false", "0", "no"}:
            return False
        return value

    @field_validator("otel_exporter_otlp_endpoint", mode="before")
    @classmethod
    def _empty_otlp_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("planner_model")
    @classmethod
    def _validate_planner_model(cls, value: str) -> str:
        return validate_gemini_model(value, "planner")

    @field_validator("fast_model")
    @classmethod
    def _validate_fast_model(cls, value: str) -> str:
        return validate_gemini_model(value, "fast")

    @field_validator("image_model")
    @classmethod
    def _validate_image_model(cls, value: str) -> str:
        return validate_gemini_model(value, "image")

    @field_validator("tts_model")
    @classmethod
    def _validate_tts_model(cls, value: str) -> str:
        return validate_gemini_model(value, "tts")

    @model_validator(mode="after")
    def _validate_cross_field_policy(self) -> PodcastSettings:
        allowed_planner = MODEL_ALLOWED_THINKING_LEVELS.get(self.planner_model, ())
        if self.thinking_level not in allowed_planner or not hasattr(
            types.ThinkingLevel, self.thinking_level.upper()
        ):
            raise ValueError(
                f"thinking_level='{self.thinking_level}' is invalid for "
                f"planner_model='{self.planner_model}'. Allowed: {allowed_planner}."
            )

        allowed_fast = MODEL_ALLOWED_THINKING_LEVELS.get(self.fast_model, ())
        if self.fast_thinking_level not in allowed_fast or not hasattr(
            types.ThinkingLevel, self.fast_thinking_level.upper()
        ):
            raise ValueError(
                f"fast_thinking_level='{self.fast_thinking_level}' is invalid for "
                f"fast_model='{self.fast_model}'. Allowed: {allowed_fast}."
            )

        if (
            self.compaction_interval > 1
            and self.compaction_overlap_size >= self.compaction_interval
        ):
            raise ValueError(
                "compaction_overlap_size must be strictly less than compaction_interval "
                "when compaction_interval > 1."
            )
        return self

    def routing_table(self) -> dict[TaskRole, ModelRoute]:
        """Return the complete strategic Gemini model routing table."""
        return {
            "planner": ModelRoute(
                role="planner",
                model_id=self.planner_model,
                api_surface="adk_llm",
                thinking_level=self.thinking_level,
                max_output_tokens=self.planner_max_output_tokens,
                rationale=(
                    "High-reasoning Gemini 4 model for coherent 1-year Spanish calendar "
                    "planning and 15-minute dialogue scripting."
                ),
            ),
            "fast": ModelRoute(
                role="fast",
                model_id=self.fast_model,
                api_surface="adk_llm",
                thinking_level=self.fast_thinking_level,
                max_output_tokens=16384,
                rationale=(
                    "Low-latency, cost-efficient model for ADK event compaction, "
                    "lightweight orchestration, and background memory consolidation."
                ),
            ),
            "image": ModelRoute(
                role="image",
                model_id=self.image_model,
                api_surface="interactions_api",
                thinking_level="medium",
                rationale="Dedicated Gemini image model for episode cover artwork.",
            ),
            "tts": ModelRoute(
                role="tts",
                model_id=self.tts_model,
                api_surface="interactions_api",
                rationale=(
                    "Dedicated multi-speaker Gemini TTS model for expressive Spanish audio."
                ),
            ),
        }

    def get_model_route(self, task: str) -> ModelRoute:
        """Resolve a task or agent role alias to its strategic ModelRoute."""
        role = _TASK_ALIAS_MAP.get(task.strip().lower())
        if role is None:
            valid = ", ".join(sorted(_TASK_ALIAS_MAP))
            raise ValueError(f"Unknown task '{task}'. Valid task aliases: {valid}.")
        return self.routing_table()[role]

    def build_gemini_text_config(
        self,
        role: Literal["planner", "fast"] = "planner",
        *,
        extra_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build and validate a Gemini 4 / 3.5-flash-lite generation config dict."""
        if role == "planner":
            model_id = self.planner_model
            level = self.thinking_level
            max_tokens = self.planner_max_output_tokens
        elif role == "fast":
            model_id = self.fast_model
            level = self.fast_thinking_level
            max_tokens = 16384
        else:
            raise ValueError(f"Text config is only valid for 'planner' or 'fast', got '{role}'.")

        config: dict[str, Any] = {
            "thinking_config": {"thinking_level": level},
            "max_output_tokens": max_tokens,
        }
        if extra_config:
            for key, value in extra_config.items():
                if key == "thinking_config" and isinstance(value, Mapping):
                    merged_tc = dict(config["thinking_config"])
                    merged_tc.update(value)
                    config["thinking_config"] = merged_tc
                else:
                    config[key] = value

        return validate_gemini_generation_params(model_id, config)

    def build_adk_generate_content_config(
        self,
        role: Literal["planner", "fast"] = "planner",
        *,
        max_output_tokens: int | None = None,
        response_mime_type: str | None = None,
        response_json_schema: Any | None = None,
    ) -> types.GenerateContentConfig:
        """Construct a google.genai.types.GenerateContentConfig compliant with Gemini 4 policy."""
        extra: dict[str, Any] = {}
        if max_output_tokens is not None:
            extra["max_output_tokens"] = max_output_tokens
        if response_mime_type is not None:
            extra["response_mime_type"] = response_mime_type
        if response_json_schema is not None:
            extra["response_json_schema"] = response_json_schema

        validated = self.build_gemini_text_config(role, extra_config=extra or None)
        level_str = str(validated["thinking_config"]["thinking_level"]).strip().upper()
        if not hasattr(types.ThinkingLevel, level_str) or level_str == "THINKING_LEVEL_UNSPECIFIED":
            raise ValueError(
                f"thinking_level='{level_str}' is unsupported by google.genai.types.ThinkingLevel."
            )
        thinking_cfg = types.ThinkingConfig(
            thinking_level=types.ThinkingLevel(level_str),
            include_thoughts=False,
        )
        return types.GenerateContentConfig(
            thinking_config=thinking_cfg,
            max_output_tokens=validated["max_output_tokens"],
            response_mime_type=validated.get("response_mime_type"),
            response_json_schema=validated.get("response_json_schema"),
        )


def get_settings(
    *,
    load_dotenv_file: bool = False,
    use_env_file: bool | None = None,
    dotenv_path: Path | str | None = None,
    **overrides: Any,
) -> PodcastSettings:
    """Return validated PodcastSettings, optionally loading a local .env file.

    ``load_dotenv_file`` defaults to ``False`` for test isolation (``use_env_file`` is
    accepted as a backward-compatible alias). CLI entrypoints such as ``runner.py``
    should explicitly pass ``load_dotenv_file=True``.
    """
    effective_load = (
        load_dotenv_file if use_env_file is None else (load_dotenv_file or use_env_file)
    )
    return PodcastSettings.from_env(
        load_dotenv_file=effective_load,
        dotenv_path=dotenv_path,
        **overrides,
    )


__all__ = [
    "TaskRole",
    "ThinkingLevel",
    "ALLOWED_TEXT_MODELS",
    "ALLOWED_IMAGE_MODELS",
    "ALLOWED_TTS_MODELS",
    "GEMINI_4_MODELS",
    "MODEL_ALLOWED_THINKING_LEVELS",
    "DEPRECATED_EXACT_MODELS",
    "DEPRECATED_MODEL_PREFIXES",
    "FORBIDDEN_SAMPLING_PARAMS",
    "ModelRoute",
    "PodcastSettings",
    "is_deprecated_model",
    "validate_gemini_model",
    "validate_gemini_generation_params",
    "get_settings",
]
