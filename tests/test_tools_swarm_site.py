"""Offline tests for tools, swarm wiring, calendar/script validation, and the static site."""

from __future__ import annotations

import json
import wave
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from latam_podcast.agents.swarm import _wire_schema, build_agents
from latam_podcast.config import get_settings
from latam_podcast.schemas import EpisodeScriptsBundle, PodcastCalendar
from latam_podcast.tools import (
    common,
    gemini_media,
    image_tools,
    media_publisher_tools,
)
from latam_podcast.tools.calendar_tools import (
    persist_calendar_callback,
    validate_episode_scripts,
)


def make_calendar() -> dict[str, Any]:
    start = date(2027, 1, 14)
    return {
        "podcast_title": "Transformación de IA en LATAM",
        "language": "es-419",
        "cadence": "biweekly",
        "episodes": [
            {
                "episode_number": n,
                "release_date": (start + timedelta(days=14 * (n - 1))).isoformat(),
                "title": f"Episodio sintético número {n}",
                "latam_region_or_country": "México",
                "topic_summary": "Un resumen sintético sobre la adopción de IA en la región.",
                "guest_archetype": "Directora de datos",
                "visual_theme": "Ciudad futurista con circuitos dorados",
            }
            for n in range(1, 27)
        ],
    }


def make_script(number: int) -> dict[str, Any]:
    turns = []
    for i in range(40):
        speaker = "Sofía" if i % 2 == 0 else "Mateo"
        text = " ".join(["palabra"] * 45) + f" turno {i}"
        turns.append({"speaker": speaker, "style": "cálida", "text": text})
    words = sum(len(t["text"].split()) for t in turns)
    return {
        "episode_number": number,
        "title": f"Guion sintético {number}",
        "estimated_duration_minutes": 15.0,
        "word_count": words,
        "turns": turns,
    }


class FakeToolContext:
    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state
        self.tool_confirmation = None
        self.requested: list[dict[str, Any]] = []

    def request_confirmation(self, hint: str, payload: Any = None) -> None:
        self.requested.append({"hint": hint, "payload": payload})


@pytest.fixture
def settings(tmp_path: Path):
    s = get_settings(
        output_dir=tmp_path / "site", db_path=tmp_path / "x.db", auto_approve_hitl=True
    )
    common.set_active_settings(s)
    return s


def test_calendar_and_script_fixtures_are_valid() -> None:
    assert len(PodcastCalendar.model_validate(make_calendar()).episodes) == 26
    bundle = EpisodeScriptsBundle.model_validate({"episodes": [make_script(1), make_script(2)]})
    assert len(bundle.episodes) == 2


def test_script_validation_rejects_short_script() -> None:
    short = make_script(1)
    short["turns"] = short["turns"][:10]
    with pytest.raises(ValueError):
        validate_episode_scripts({"episodes": [short, make_script(2)]})


def test_persist_calendar_callback_accepts_json_string_and_writes(settings) -> None:
    ctx = SimpleNamespace(state={"podcast_calendar": json.dumps(make_calendar())})
    assert persist_calendar_callback(ctx) is None
    assert (settings.output_dir / "data" / "calendar.json").exists()


def test_persist_calendar_callback_returns_message_on_invalid(settings) -> None:
    ctx = SimpleNamespace(state={"podcast_calendar": {"bad": True}})
    result = persist_calendar_callback(ctx)
    assert result is not None and "validación" in result.parts[0].text


def test_wire_schema_keeps_property_names_and_drops_constraints() -> None:
    schema = _wire_schema(PodcastCalendar)
    item = schema["properties"]["episodes"]["items"]
    assert "title" in item["properties"]
    assert "maxLength" not in json.dumps(schema)


def test_swarm_is_sequential_with_routed_models(settings) -> None:
    swarm = build_agents(settings)
    names = [a.name for a in swarm.sub_agents]
    assert names == ["CalendarAgent", "ScriptAgent", "ImageAgent", "ConsolidatorPublisherAgent"]
    models = {a.name: a.model for a in swarm.sub_agents}
    assert models["CalendarAgent"] == settings.planner_model
    assert models["ImageAgent"] == settings.fast_model


def test_chunk_turns_respects_word_budget() -> None:
    script = EpisodeScriptsBundle.model_validate(
        {"episodes": [make_script(1), make_script(2)]}
    ).episodes[0]
    chunks = gemini_media.chunk_turns(script.turns, max_words=200)
    assert sum(len(c) for c in chunks) == len(script.turns)
    assert all(sum(len(t.text.split()) for t in c) <= 260 for c in chunks)


def test_write_wav_roundtrip(tmp_path: Path) -> None:
    pcm = gemini_media.silence_pcm(1.5)
    duration = gemini_media.write_wav(tmp_path / "a.wav", pcm)
    assert abs(duration - 1.5) < 0.01
    with wave.open(str(tmp_path / "a.wav"), "rb") as handle:
        assert handle.getframerate() == 24000


async def test_artwork_tool_guided_errors(settings) -> None:
    ctx = FakeToolContext({})
    result = await image_tools.generate_episode_artwork(1, "x" * 20, "d" * 40, ctx)
    assert result["status"] == "error" and result["error_code"] == "SCRIPTS_NOT_AVAILABLE"
    assert result["recovery_instructions"]

    ctx = FakeToolContext({"episode_scripts": {"episodes": [make_script(1), make_script(2)]}})
    result = await image_tools.generate_episode_artwork(9, "x" * 20, "d" * 40, ctx)
    assert result["error_code"] == "UNKNOWN_EPISODE"


async def test_full_offline_tool_flow_publishes_site(settings, monkeypatch) -> None:
    from PIL import Image

    def fake_png(client, model, prompt):  # noqa: ANN001
        import io

        buf = io.BytesIO()
        Image.new("RGB", (64, 36), "navy").save(buf, format="PNG")
        return buf.getvalue()

    def fake_pcm(client, model, chunk, speakers, voices=None):  # noqa: ANN001
        return gemini_media.silence_pcm(2.0), 24000

    monkeypatch.setattr(image_tools, "build_client", lambda: object())
    monkeypatch.setattr(image_tools, "generate_png_bytes", fake_png)
    monkeypatch.setattr(media_publisher_tools, "build_client", lambda: object())
    monkeypatch.setattr(media_publisher_tools, "synthesize_chunk_pcm", fake_pcm)

    state: dict[str, Any] = {
        "podcast_calendar": make_calendar(),
        "episode_scripts": {"episodes": [make_script(1), make_script(2)]},
    }
    ctx = FakeToolContext(state)
    missing = await media_publisher_tools.publish_static_podcast_site(ctx)
    assert missing["error_code"] == "MISSING_ASSETS"

    for n in (1, 2):
        art = await image_tools.generate_episode_artwork(
            n, "Un prompt visual detallado", "Descripción gráfica detallada en español " * 2, ctx
        )
        assert art["status"] == "success"
        audio = await media_publisher_tools.synthesize_episode_audio(n, ctx)
        assert audio["status"] == "success"

    done = await media_publisher_tools.publish_static_podcast_site(ctx)
    assert done["status"] == "success"
    data = json.loads((settings.output_dir / "data" / "podcast_data.json").read_text())
    assert len(data["produced_episodes"]) == 2 and len(data["calendar"]) == 26
    js = (settings.output_dir / "data" / "episodes_manifest.js").read_text()
    assert js.startswith("window.PODCAST_DATA = ")
    assert (settings.output_dir / "assets" / "audio" / "episode_01.wav").exists()


async def test_audio_tool_requests_human_confirmation_when_not_auto_approved(
    tmp_path: Path,
) -> None:
    s = get_settings(
        output_dir=tmp_path / "site", db_path=tmp_path / "x.db", auto_approve_hitl=False
    )
    common.set_active_settings(s)
    ctx = FakeToolContext({"episode_scripts": {"episodes": [make_script(1), make_script(2)]}})
    result = await media_publisher_tools.synthesize_episode_audio(1, ctx)
    assert result["status"] == "pending_confirmation"
    assert ctx.requested


def test_path_traversal_guard(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        common.ensure_inside(tmp_path, tmp_path / ".." / "evil.txt")
