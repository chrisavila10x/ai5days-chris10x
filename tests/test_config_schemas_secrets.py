"""Offline unit tests for M1 secrets, config/model routing, and strict Pydantic schemas."""

from __future__ import annotations

import builtins
import importlib
import sys
import types as py_types
from datetime import date, timedelta
from pathlib import Path

import jsonschema
import pytest
from google.genai import types as genai_types
from pydantic import ValidationError

from latam_podcast.config import (
    PodcastSettings,
    get_settings,
    is_deprecated_model,
    validate_gemini_generation_params,
    validate_gemini_model,
)
from latam_podcast.schemas import (
    ALL_SCHEMA_MODELS,
    CalendarEntry,
    DialogueTurn,
    EpisodeArtwork,
    EpisodeAudio,
    EpisodeScript,
    EpisodeScriptsBundle,
    PodcastCalendar,
    ProducedEpisodeManifestItem,
    PublishedManifest,
    ToolErrorResponse,
    ToolSuccessResponse,
    export_gemini_json_schema,
    export_json_schemas,
)
from latam_podcast.secrets import (
    SecretConfigurationError,
    enforce_gemini_developer_api_mode,
    get_gemini_api_key,
    get_secret_status,
    mask_secret,
    scrub_secret_from_text,
)


def _clear_podcast_and_secret_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(importlib.import_module("os").environ):
        if key.startswith("PODCAST_") or key in {
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "GOOGLE_GENAI_USE_VERTEXAI",
            "GCP_SECRET_RESOURCE",
        }:
            monkeypatch.delenv(key, raising=False)


def _build_calendar_entries(
    count: int = 26, start: date = date(2026, 1, 15)
) -> list[CalendarEntry]:
    entries: list[CalendarEntry] = []
    for idx in range(count):
        ep_num = idx + 1
        rel_date = (start + timedelta(days=14 * idx)).isoformat()
        entries.append(
            CalendarEntry(
                episode_number=ep_num,
                release_date=rel_date,
                title=f"Episodio {ep_num}: IA generativa y transformación digital en LATAM",
                latam_region_or_country="México" if ep_num % 2 == 1 else "Brasil",
                topic_summary=(
                    f"Análisis sintético sobre adopción responsable de IA en la región ({ep_num})."
                ),
                guest_archetype="Directora sintética de innovación tecnológica",
                visual_theme=(
                    "Ilustración editorial futurista con motivos geométricos latinoamericanos"
                ),
            )
        )
    return entries


def _build_turns(min_words: int = 1600) -> list[DialogueTurn]:
    sentence = (
        "En América Latina la transformación digital impulsada por inteligencia artificial "
        "avanza en sectores como agricultura sostenible, educación bilingüe, salud preventiva "
        "y servicios financieros inclusivos con enfoque ético regional."
    )
    words_per_turn = len(sentence.split())
    turns: list[DialogueTurn] = []
    total_words = 0
    speakers = [("Sofía", "warm, curious, upbeat"), ("Mateo", "analytical, clear, engaging")]
    idx = 0
    while total_words < min_words or len(turns) < 10:
        speaker, style = speakers[idx % 2]
        text = f"Turno {idx + 1}: {sentence}"
        turns.append(DialogueTurn(speaker=speaker, style=style, text=text))
        total_words += words_per_turn + 2
        idx += 1
    return turns


# ---------------------------------------------------------------------------
# Package import isolation
# ---------------------------------------------------------------------------


def test_package_import_is_side_effect_free(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_podcast_and_secret_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    mod = importlib.reload(importlib.import_module("latam_podcast"))
    assert mod.__version__ == "0.1.0"
    assert hasattr(mod, "PodcastSettings")
    assert hasattr(mod, "get_gemini_api_key")


# ---------------------------------------------------------------------------
# Secrets tests (Rubric 5.3)
# ---------------------------------------------------------------------------


def test_get_gemini_api_key_from_env_forces_developer_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_podcast_and_secret_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    synthetic_key = "synthetic-gemini-key-0123456789"
    monkeypatch.setenv("GEMINI_API_KEY", synthetic_key)

    resolved = get_gemini_api_key()
    assert resolved == synthetic_key
    assert importlib.import_module("os").environ["GOOGLE_GENAI_USE_VERTEXAI"] == "FALSE"


def test_get_gemini_api_key_ignores_google_api_key_and_cwd_dotenv_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_podcast_and_secret_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("GEMINI_API_KEY=dotenv-should-not-autoload\n", encoding="utf-8")
    monkeypatch.setenv("GOOGLE_API_KEY", "wrong-env-var-key")

    assert get_gemini_api_key(required=False) is None
    with pytest.raises(SecretConfigurationError) as exc_info:
        get_gemini_api_key(required=True)
    assert "GEMINI_API_KEY" in str(exc_info.value)
    assert "wrong-env-var-key" not in str(exc_info.value)


def test_get_gemini_api_key_loads_explicit_dotenv_with_override_false(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_podcast_and_secret_env(monkeypatch)
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text("GEMINI_API_KEY=synthetic-from-dotenv-file\n", encoding="utf-8")

    assert get_gemini_api_key(dotenv_path=dotenv_file) == "synthetic-from-dotenv-file"

    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-process-env-wins")
    assert get_gemini_api_key(dotenv_path=dotenv_file) == "synthetic-process-env-wins"


@pytest.mark.parametrize("vertex_val", ["TRUE", "true", "1", "YES", "invalid"])
def test_vertex_ai_mode_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, vertex_val: str
) -> None:
    _clear_podcast_and_secret_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", vertex_val)
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-gemini-key-0123456789")

    with pytest.raises(SecretConfigurationError):
        enforce_gemini_developer_api_mode()
    with pytest.raises(SecretConfigurationError):
        get_gemini_api_key()


@pytest.mark.parametrize(
    "bad_key",
    ["your-gemini-api-key-here", "your-api-key-here", "changeme", "replace-me", "placeholder"],
)
def test_placeholder_keys_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_key: str
) -> None:
    _clear_podcast_and_secret_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", bad_key)

    assert get_gemini_api_key(required=False) is None
    with pytest.raises(SecretConfigurationError):
        get_gemini_api_key(required=True)


@pytest.mark.parametrize("ws_key", ["key with space", "key\nnewline", " synthetic-padded "])
def test_whitespace_in_key_rejected_without_echoing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ws_key: str
) -> None:
    _clear_podcast_and_secret_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", ws_key)

    with pytest.raises(SecretConfigurationError) as exc_info:
        get_gemini_api_key(required=True)
    assert ws_key.strip() not in str(exc_info.value)


def test_gcp_secret_manager_lazy_fetch_and_error_scrubbing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_podcast_and_secret_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GCP_SECRET_RESOURCE", "projects/demo-proj/secrets/gemini-key")

    fake_secret = "synthetic-gcp-secret-987654321"

    class _FakePayload:
        def __init__(self, data: bytes) -> None:
            self.data = data

    class _FakeResponse:
        def __init__(self, data: bytes) -> None:
            self.payload = _FakePayload(data)

    class _FakeClient:
        def access_secret_version(self, *, request: dict[str, str]) -> _FakeResponse:
            assert request["name"] == "projects/demo-proj/secrets/gemini-key/versions/latest"
            return _FakeResponse(fake_secret.encode("utf-8"))

    fake_sm_mod = py_types.ModuleType("google.cloud.secretmanager")
    fake_sm_mod.SecretManagerServiceClient = _FakeClient  # type: ignore[attr-defined]
    fake_cloud_mod = py_types.ModuleType("google.cloud")
    fake_cloud_mod.secretmanager = fake_sm_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google.cloud", fake_cloud_mod)
    monkeypatch.setitem(sys.modules, "google.cloud.secretmanager", fake_sm_mod)

    resolved = get_gemini_api_key()
    assert resolved == fake_secret

    # Verify secret scrubbing when Secret Manager raises with an embedded Bearer/AIza-like token
    fake_aiza_token = "AIza" + "SyntheticTokenValue12345678"

    class _FailingClient:
        def access_secret_version(self, *, request: dict[str, str]) -> _FakeResponse:
            raise RuntimeError(f"Auth failure Bearer abcdefghij123456 token={fake_aiza_token}")

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    fake_sm_mod.SecretManagerServiceClient = _FailingClient  # type: ignore[attr-defined]
    with pytest.raises(SecretConfigurationError) as exc_info:
        get_gemini_api_key()
    msg = str(exc_info.value)
    assert fake_aiza_token not in msg
    assert "abcdefghij123456" not in msg
    assert "[REDACTED_API_KEY]" in msg


def test_gcp_secret_manager_missing_dependency_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_podcast_and_secret_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GCP_SECRET_RESOURCE", "projects/demo-proj/secrets/gemini-key")

    real_import = builtins.__import__

    def _block_gcp(name: str, *args: object, **kwargs: object) -> object:
        if name == "google.cloud" or name.startswith("google.cloud."):
            raise ImportError("No module named 'google.cloud'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_gcp)
    with pytest.raises(SecretConfigurationError) as exc_info:
        get_gemini_api_key()
    assert ".[gcp]" in str(exc_info.value)


def test_mask_and_secret_status(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_podcast_and_secret_env(monkeypatch)
    monkeypatch.chdir(tmp_path)

    status_unset = get_secret_status()
    assert status_unset.gemini_api_key_configured is False
    assert status_unset.masked_key == "[UNSET]"
    assert status_unset.source == "unset"
    assert status_unset.use_vertexai == "FALSE"

    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-status-key-123456")
    status_set = get_secret_status()
    assert status_set.gemini_api_key_configured is True
    assert status_set.masked_key == "[REDACTED_SECRET]"
    assert status_set.source == "env"
    assert "synthetic-status-key" not in status_set.model_dump_json()
    assert mask_secret(None) == "[UNSET]"
    assert scrub_secret_from_text("hello synthetic-secret-xyz", "synthetic-secret-xyz") == (
        "hello [REDACTED_API_KEY]"
    )


# ---------------------------------------------------------------------------
# Config & Gemini 4 policy tests (Rubric 3.2)
# ---------------------------------------------------------------------------


def test_podcast_settings_defaults_and_isolation_from_cwd_dotenv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_podcast_and_secret_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    # Even if .env contains GEMINI_API_KEY and unrelated keys, PodcastSettings() stays clean.
    (tmp_path / ".env").write_text(
        "GEMINI_API_KEY=synthetic-key\nUNRELATED_VAR=123\n",
        encoding="utf-8",
    )

    settings = PodcastSettings()
    assert settings.planner_model == "gemini-4-argon"
    assert settings.fast_model == "gemini-3.5-flash-lite"
    assert settings.image_model == "gemini-nano-banana-2.1"
    assert settings.tts_model == "gemini-3.8-flash-tts"
    assert settings.thinking_level == "medium"
    assert settings.fast_thinking_level == "minimal"
    assert settings.planner_max_output_tokens == 65536
    assert settings.enable_explicit_context_cache is False
    assert settings.output_dir == Path("docs")
    assert settings.db_path == Path(".local/podcast_studio.db")
    assert settings.auto_approve_hitl is False


def test_podcast_settings_reads_podcast_env_vars_and_from_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_podcast_and_secret_env(monkeypatch)
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "GEMINI_API_KEY=synthetic-key\nPODCAST_AUTO_APPROVE_HITL=true\nPODCAST_THINKING_LEVEL=high\n",
        encoding="utf-8",
    )

    settings = get_settings(use_env_file=True, dotenv_path=dotenv_file)
    assert settings.auto_approve_hitl is True
    assert settings.thinking_level == "high"

    overridden = PodcastSettings(thinking_level="low")
    assert overridden.thinking_level == "low"


def test_podcast_settings_rejects_forbidden_params_and_deprecated_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_podcast_and_secret_env(monkeypatch)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValidationError):
        PodcastSettings(temperature=0.7)  # type: ignore[call-arg]

    monkeypatch.setenv("PODCAST_TEMPERATURE", "0.7")
    with pytest.raises(ValidationError):
        PodcastSettings()
    monkeypatch.delenv("PODCAST_TEMPERATURE", raising=False)

    for bad_model in [
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-1.5-pro",
        "gemini-3.5-flash",
    ]:
        assert is_deprecated_model(bad_model) is True
        with pytest.raises(ValidationError):
            PodcastSettings(planner_model=bad_model)

    assert is_deprecated_model("gemini-3.5-flash-lite") is False
    assert validate_gemini_model("gemini-3.5-flash-lite", "fast") == "gemini-3.5-flash-lite"

    with pytest.raises(ValidationError):
        PodcastSettings(tts_model="gemini-3.1-flash-tts-preview")
    with pytest.raises(ValidationError):
        PodcastSettings(image_model="imagen-3.0-generate-002")


def test_thinking_level_and_generation_param_policy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_podcast_and_secret_env(monkeypatch)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValidationError):
        PodcastSettings(planner_model="gemini-4-argon", thinking_level="minimal")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        PodcastSettings(planner_max_output_tokens=4096)

    for forbidden in ("temperature", "top_p", "top_k", "thinking_budget", "cached_content"):
        with pytest.raises(ValueError):
            validate_gemini_generation_params("gemini-4-argon", {forbidden: 1})

    with pytest.raises(ValueError):
        validate_gemini_generation_params(
            "gemini-4-argon",
            {"thinking_config": {"thinking_level": "minimal"}},
        )

    with pytest.raises(ValueError):
        validate_gemini_generation_params("gemini-4-argon", {"max_output_tokens": 8192})

    settings = PodcastSettings()
    table = settings.routing_table()
    assert set(table.keys()) == {"planner", "fast", "image", "tts"}
    assert settings.get_model_route("calendar").model_id == "gemini-4-argon"
    assert settings.get_model_route("compaction").model_id == "gemini-3.5-flash-lite"
    assert settings.get_model_route("artwork").model_id == "gemini-nano-banana-2.1"
    assert settings.get_model_route("audio").model_id == "gemini-3.8-flash-tts"

    with pytest.raises(ValueError):
        settings.get_model_route("unknown_task")

    gen_cfg = settings.build_adk_generate_content_config("planner")
    assert isinstance(gen_cfg, genai_types.GenerateContentConfig)
    assert gen_cfg.thinking_config is not None
    assert gen_cfg.thinking_config.thinking_level == genai_types.ThinkingLevel.MEDIUM
    assert gen_cfg.max_output_tokens == 65536
    assert gen_cfg.temperature is None
    assert gen_cfg.top_p is None
    assert gen_cfg.top_k is None
    assert gen_cfg.cached_content is None


# ---------------------------------------------------------------------------
# Strict Pydantic v2 schema tests (Rubric 1.3)
# ---------------------------------------------------------------------------


def test_calendar_and_scripts_validation_and_edge_cases() -> None:
    entries = _build_calendar_entries(26)
    calendar = PodcastCalendar(
        podcast_title="Transformación de IA en LATAM",
        language="es-419",
        cadence="biweekly",
        episodes=entries,
    )
    assert len(calendar.episodes) == 26

    # Too few episodes (<24)
    with pytest.raises(ValidationError):
        PodcastCalendar(
            podcast_title="Transformación de IA en LATAM",
            language="es-419",
            cadence="biweekly",
            episodes=entries[:23],
        )

    # Invalid ISO calendar date
    with pytest.raises(ValidationError):
        CalendarEntry(
            episode_number=1,
            release_date="2026-02-30",
            title="Título de episodio válido en español",
            latam_region_or_country="Chile",
            topic_summary="Resumen suficientemente largo sobre inteligencia artificial en Chile.",
            guest_archetype="Investigadora sintética",
            visual_theme="Cordillera andina con nodos neuronales luminosos",
        )

    # Non-biweekly cadence (7-day gap)
    bad_gap = list(entries)
    bad_gap[1] = CalendarEntry(
        episode_number=2,
        release_date="2026-01-22",
        title=entries[1].title,
        latam_region_or_country=entries[1].latam_region_or_country,
        topic_summary=entries[1].topic_summary,
        guest_archetype=entries[1].guest_archetype,
        visual_theme=entries[1].visual_theme,
    )
    with pytest.raises(ValidationError):
        PodcastCalendar(
            podcast_title="Transformación de IA en LATAM",
            language="es-419",
            cadence="biweekly",
            episodes=bad_gap,
        )

    turns = _build_turns(min_words=1600)
    actual_words = sum(len(t.text.split()) for t in turns)
    ep1 = EpisodeScript(
        episode_number=1,
        title=entries[0].title,
        estimated_duration_minutes=15.0,
        word_count=actual_words,
        turns=turns,
    )
    ep2 = EpisodeScript(
        episode_number=2,
        title=entries[1].title,
        estimated_duration_minutes=15.2,
        word_count=actual_words,
        turns=turns,
    )
    bundle = EpisodeScriptsBundle(episodes=[ep1, ep2])
    assert len(bundle.episodes) == 2

    # Spoofed word_count with under-length turns rejected
    short_turns = [
        DialogueTurn(speaker="Sofía", style="warm", text="Hola a todos."),
        DialogueTurn(speaker="Mateo", style="clear", text="Bienvenidos al podcast."),
    ] * 5
    with pytest.raises(ValidationError):
        EpisodeScript(
            episode_number=1,
            title=entries[0].title,
            estimated_duration_minutes=15.0,
            word_count=2000,
            turns=short_turns,
        )

    # Duplicate episode_number in bundle rejected
    with pytest.raises(ValidationError):
        EpisodeScriptsBundle(episodes=[ep1, ep1])


def test_artwork_audio_manifest_and_tool_responses() -> None:
    entries = _build_calendar_entries(26)
    turns = _build_turns(1600)

    art = EpisodeArtwork(
        episode_number=1,
        image_path="assets/images/episode_01.png",
        mime_type="image/png",
        graphical_description=(
            "Portada minimalista en tonos azul cobalto y dorado que ilustra redes neuronales "
            "conectando ciudades latinoamericanas."
        ),
        prompt_used="Editorial podcast cover art for LATAM AI transformation episode 1",
    )
    audio = EpisodeAudio(
        episode_number=1,
        audio_path="assets/audio/episode_01.wav",
        mime_type="audio/wav",
        duration_seconds=900.5,
        sample_rate_hz=24000,
    )
    assert art.mime_type == "image/png"
    assert audio.sample_rate_hz == 24000

    items = [
        ProducedEpisodeManifestItem(
            episode_number=ep_num,
            title=entries[ep_num - 1].title,
            release_date=entries[ep_num - 1].release_date,
            image_rel_path=f"assets/images/episode_0{ep_num}.png",
            audio_rel_path=f"assets/audio/episode_0{ep_num}.wav",
            graphical_description=art.graphical_description,
            script_summary="Resumen detallado en español del episodio sobre IA en América Latina.",
            estimated_duration_minutes=15.0,
            duration_seconds=900.0,
            turns=turns,
        )
        for ep_num in (1, 2)
    ]
    manifest = PublishedManifest(
        podcast_title="Transformación de IA en LATAM",
        language="es-419",
        cadence="biweekly",
        generated_at_utc="2026-11-30T05:00:00Z",
        calendar=entries,
        produced_episodes=items,
        site_entry_path="docs/index.html",
        data_json_path="docs/data/podcast_data.json",
        manifest_js_path="docs/data/episodes_manifest.js",
    )
    assert len(manifest.produced_episodes) == 2

    # Reject path traversal and absolute paths
    with pytest.raises(ValidationError):
        ProducedEpisodeManifestItem(
            episode_number=1,
            title=entries[0].title,
            release_date=entries[0].release_date,
            image_rel_path="../secret.png",
            audio_rel_path="assets/audio/episode_01.wav",
            graphical_description=art.graphical_description,
            script_summary="Resumen detallado en español del episodio sobre IA en América Latina.",
            estimated_duration_minutes=15.0,
            duration_seconds=900.0,
            turns=turns,
        )

    # Extra forbidden rejected
    with pytest.raises(ValidationError):
        ToolErrorResponse(
            error_code="VALIDATION_FAILED",
            message="Invalid input schema.",
            recovery_instructions="Check field constraints and retry the tool call.",
            unexpected_field="nope",  # type: ignore[call-arg]
        )

    ok = ToolSuccessResponse(
        tool_name="save_podcast_calendar",
        summary="Saved 26 biweekly episodes to docs/data/calendar.json.",
        artifact_paths=["docs/data/calendar.json"],
        state_key="podcast_calendar",
    )
    assert ok.status == "success"


def test_export_json_schemas_valid_draft_2020_12() -> None:
    schemas = export_json_schemas()
    assert set(schemas.keys()) == {cls.__name__ for cls in ALL_SCHEMA_MODELS}
    for name, schema in schemas.items():
        jsonschema.Draft202012Validator.check_schema(schema)
        assert "properties" in schema, f"Schema {name} missing properties"

    inlined = export_gemini_json_schema(
        PodcastCalendar,
        inline_defs=True,
        strip_keys=frozenset({"default", "additionalProperties"}),
    )
    assert "$defs" not in inlined
    assert "additionalProperties" not in inlined


# ---------------------------------------------------------------------------
# Iteration 2 regression tests
# ---------------------------------------------------------------------------


def test_cwd_dotenv_resolution_and_parameter_alignment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_podcast_and_secret_env(monkeypatch)
    nested = tmp_path / "nested_workdir"
    nested.mkdir()
    (nested / ".env").write_text(
        "GEMINI_API_KEY=synthetic-cwd-dotenv-key-12345\n"
        "PODCAST_PLANNER_MODEL=gemini-4-hydrogen\n"
        "PODCAST_ENABLE_EXPLICIT_CONTEXT_CACHE=false\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(nested)

    # Defaults still stay isolated from cwd/.env
    assert get_gemini_api_key(required=False) is None
    assert PodcastSettings().planner_model == "gemini-4-argon"

    # Explicit load_dotenv_file=True resolves cwd/.env (not src/latam_podcast/)
    settings_from_env = PodcastSettings.from_env(load_dotenv_file=True)
    assert settings_from_env.planner_model == "gemini-4-hydrogen"
    assert settings_from_env.enable_explicit_context_cache is False

    settings_via_get = get_settings(load_dotenv_file=True)
    assert settings_via_get.planner_model == "gemini-4-hydrogen"

    # Backward-compatible use_env_file alias still works
    settings_via_alias = get_settings(use_env_file=True)
    assert settings_via_alias.planner_model == "gemini-4-hydrogen"

    assert get_gemini_api_key(load_dotenv_file=True) == "synthetic-cwd-dotenv-key-12345"


@pytest.mark.parametrize("false_val", ["false", "FALSE", "0", "no", " No "])
def test_enable_explicit_context_cache_env_false_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, false_val: str
) -> None:
    _clear_podcast_and_secret_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PODCAST_ENABLE_EXPLICIT_CONTEXT_CACHE", false_val)

    settings = PodcastSettings()
    assert settings.enable_explicit_context_cache is False


@pytest.mark.parametrize("true_val", ["true", "TRUE", "1", "yes", "invalid"])
def test_enable_explicit_context_cache_env_non_false_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, true_val: str
) -> None:
    _clear_podcast_and_secret_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PODCAST_ENABLE_EXPLICIT_CONTEXT_CACHE", true_val)

    with pytest.raises(ValidationError):
        PodcastSettings()


def test_validate_gemini_generation_params_closes_bypasses_and_xhigh() -> None:
    # Pydantic BaseModel objects (ThinkingConfig / GenerateContentConfig)
    with pytest.raises(ValueError):
        validate_gemini_generation_params(
            "gemini-4-argon",
            {"thinking_config": genai_types.ThinkingConfig(thinking_budget=0)},
        )
    with pytest.raises(ValueError):
        validate_gemini_generation_params(
            "gemini-4-argon",
            {"thinkingConfig": genai_types.ThinkingConfig(thinking_budget=128)},
        )
    with pytest.raises(ValueError):
        validate_gemini_generation_params(
            "gemini-4-argon",
            {"generation_config": genai_types.GenerateContentConfig(top_p=0.9)},
        )
    with pytest.raises(ValueError):
        validate_gemini_generation_params(
            "gemini-4-argon",
            {
                "generationConfig": genai_types.GenerateContentConfig(
                    thinking_config=genai_types.ThinkingConfig(thinking_budget=0)
                )
            },
        )
    with pytest.raises(ValueError):
        validate_gemini_generation_params(
            "gemini-4-argon",
            {
                "thinking_config": genai_types.ThinkingConfig(
                    thinking_level=genai_types.ThinkingLevel.MINIMAL
                )
            },
        )

    # CamelCase and case-variant forbidden parameter names
    for bad_key in ("topP", "topK", "thinkingBudget", "cachedContent", "Temperature", "TOP_P"):
        with pytest.raises(ValueError):
            validate_gemini_generation_params("gemini-4-argon", {bad_key: 0.5})

    # Reconciled with google-genai==2.34.0 types.ThinkingLevel (no XHIGH)
    with pytest.raises(ValueError):
        validate_gemini_generation_params("gemini-4-hydrogen", {"thinking_level": "xhigh"})


def test_published_manifest_and_script_tightened_invariants() -> None:
    entries = _build_calendar_entries(26)
    turns = _build_turns(1600)
    actual_words = sum(len(t.text.split()) for t in turns)

    art_desc = (
        "Portada minimalista en tonos azul cobalto y dorado que ilustra redes neuronales "
        "conectando ciudades latinoamericanas."
    )
    valid_items = [
        ProducedEpisodeManifestItem(
            episode_number=ep_num,
            title=entries[ep_num - 1].title,
            release_date=entries[ep_num - 1].release_date,
            image_rel_path=f"assets/images/episode_0{ep_num}.png",
            audio_rel_path=f"assets/audio/episode_0{ep_num}.wav",
            graphical_description=art_desc,
            script_summary="Resumen detallado en español del episodio sobre IA en América Latina.",
            estimated_duration_minutes=15.0,
            duration_seconds=900.0,
            turns=turns,
        )
        for ep_num in (1, 2)
    ]

    # Reject broken calendar inside PublishedManifest (non-sequential or bad cadence)
    bad_calendar = list(entries)
    bad_calendar[2] = CalendarEntry(
        episode_number=2,  # duplicate episode number
        release_date=entries[2].release_date,
        title=entries[2].title,
        latam_region_or_country=entries[2].latam_region_or_country,
        topic_summary=entries[2].topic_summary,
        guest_archetype=entries[2].guest_archetype,
        visual_theme=entries[2].visual_theme,
    )
    with pytest.raises(ValidationError):
        PublishedManifest(
            podcast_title="Transformación de IA en LATAM",
            language="es-419",
            cadence="biweekly",
            generated_at_utc="2026-11-30T05:00:00Z",
            calendar=bad_calendar,
            produced_episodes=valid_items,
            site_entry_path="docs/index.html",
            data_json_path="docs/data/podcast_data.json",
            manifest_js_path="docs/data/episodes_manifest.js",
        )

    # Reject title mismatch against calendar
    mismatched_title_items = [
        valid_items[0].model_copy(update={"title": "Otro título que no coincide"}),
        valid_items[1],
    ]
    with pytest.raises(ValidationError):
        PublishedManifest(
            podcast_title="Transformación de IA en LATAM",
            language="es-419",
            cadence="biweekly",
            generated_at_utc="2026-11-30T05:00:00Z",
            calendar=entries,
            produced_episodes=mismatched_title_items,
            site_entry_path="docs/index.html",
            data_json_path="docs/data/podcast_data.json",
            manifest_js_path="docs/data/episodes_manifest.js",
        )

    # Reject release_date mismatch against calendar
    mismatched_date_items = [
        valid_items[0].model_copy(update={"release_date": "2099-01-01"}),
        valid_items[1],
    ]
    with pytest.raises(ValidationError):
        PublishedManifest(
            podcast_title="Transformación de IA en LATAM",
            language="es-419",
            cadence="biweekly",
            generated_at_utc="2026-11-30T05:00:00Z",
            calendar=entries,
            produced_episodes=mismatched_date_items,
            site_entry_path="docs/index.html",
            data_json_path="docs/data/podcast_data.json",
            manifest_js_path="docs/data/episodes_manifest.js",
        )

    # Reject docs/ prefix on image_rel_path and audio_rel_path
    with pytest.raises(ValidationError):
        ProducedEpisodeManifestItem(
            episode_number=1,
            title=entries[0].title,
            release_date=entries[0].release_date,
            image_rel_path="docs/assets/images/episode_01.png",
            audio_rel_path="assets/audio/episode_01.wav",
            graphical_description=art_desc,
            script_summary="Resumen detallado en español del episodio sobre IA en América Latina.",
            estimated_duration_minutes=15.0,
            duration_seconds=900.0,
            turns=turns,
        )
    with pytest.raises(ValidationError):
        ProducedEpisodeManifestItem(
            episode_number=1,
            title=entries[0].title,
            release_date=entries[0].release_date,
            image_rel_path="assets/images/episode_01.png",
            audio_rel_path="docs/assets/audio/episode_01.wav",
            graphical_description=art_desc,
            script_summary="Resumen detallado en español del episodio sobre IA en América Latina.",
            estimated_duration_minutes=15.0,
            duration_seconds=900.0,
            turns=turns,
        )

    # EpisodeScript word_count mismatch rejected (and within tolerance accepted)
    long_turns = _build_turns(3000)
    with pytest.raises(ValidationError):
        EpisodeScript(
            episode_number=1,
            title=entries[0].title,
            estimated_duration_minutes=15.0,
            word_count=1500,
            turns=long_turns,
        )
    within_tol = EpisodeScript(
        episode_number=1,
        title=entries[0].title,
        estimated_duration_minutes=15.0,
        word_count=actual_words + 40,
        turns=turns,
    )
    assert within_tol.word_count == actual_words + 40


def test_secrets_gcp_newline_rejection_and_expanded_scrubbing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_podcast_and_secret_env(monkeypatch)
    monkeypatch.chdir(tmp_path)

    sk_sample = "sk-custom-non-aiza-secret-9876543210"
    ya29_sample = "ya29.a0AfH6SMBxSyntheticOAuthToken12345"
    err = SecretConfigurationError(
        f"Failure with {sk_sample} and {ya29_sample} and secret=inlineSecretValue99"
    )
    err_str = str(err)
    assert sk_sample not in err_str
    assert ya29_sample not in err_str
    assert "inlineSecretValue99" not in err_str
    assert "[REDACTED_API_KEY]" in err_str

    # GCP Secret Manager rejects trailing/embedded newlines just like env vars
    monkeypatch.setenv("GCP_SECRET_RESOURCE", "projects/demo-proj/secrets/gemini-key")

    class _FakePayload:
        def __init__(self, data: bytes) -> None:
            self.data = data

    class _FakeResponse:
        def __init__(self, data: bytes) -> None:
            self.payload = _FakePayload(data)

    class _NewlineClient:
        def access_secret_version(self, *, request: dict[str, str]) -> _FakeResponse:
            return _FakeResponse(b"synthetic-gcp-secret-123456\n")

    fake_sm_mod = py_types.ModuleType("google.cloud.secretmanager")
    fake_sm_mod.SecretManagerServiceClient = _NewlineClient  # type: ignore[attr-defined]
    fake_cloud_mod = py_types.ModuleType("google.cloud")
    fake_cloud_mod.secretmanager = fake_sm_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google.cloud", fake_cloud_mod)
    monkeypatch.setitem(sys.modules, "google.cloud.secretmanager", fake_sm_mod)

    with pytest.raises(SecretConfigurationError) as exc_info:
        get_gemini_api_key()
    assert "synthetic-gcp-secret-123456" not in str(exc_info.value)
