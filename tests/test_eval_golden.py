"""Golden-dataset regression evaluation of the generated podcast outputs (Rubric 5.1).

The golden dataset (``evals/golden_dataset.json``) defines the expected shape of a healthy run.
These checks evaluate the committed outputs under ``docs/`` so regressions in prompts, schemas
or tools are caught in CI without needing an API key.
"""

from __future__ import annotations

import json
import wave
from datetime import date
from pathlib import Path

import pytest

from latam_podcast.schemas import EpisodeScriptsBundle, PodcastCalendar

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
GOLDEN = {
    c["name"]: c["expect"]
    for c in json.loads((ROOT / "tests/evals/golden_dataset.json").read_text())
}

pytestmark = pytest.mark.skipif(
    not (DOCS / "data" / "podcast_data.json").exists(),
    reason="generated outputs not present; run the pipeline first",
)


def _data() -> dict:
    return json.loads((DOCS / "data" / "podcast_data.json").read_text(encoding="utf-8"))


def test_calendar_matches_golden() -> None:
    expect = GOLDEN["calendar_golden_cadence"]
    calendar = PodcastCalendar.model_validate(
        json.loads((DOCS / "data" / "calendar.json").read_text(encoding="utf-8"))
    )
    assert len(calendar.episodes) == expect["episodes"]
    assert calendar.episodes[0].release_date == expect["first_date"]
    dates = [date.fromisoformat(e.release_date) for e in calendar.episodes]
    assert all(
        (b - a).days == expect["cadence_days"] for a, b in zip(dates, dates[1:], strict=False)
    )
    assert len({e.title for e in calendar.episodes}) == len(calendar.episodes)


def test_scripts_match_golden() -> None:
    expect = GOLDEN["scripts_golden_shape"]
    files = sorted((DOCS / "data" / "scripts").glob("episode_*.json"))
    assert len(files) == expect["episodes"]
    bundle = EpisodeScriptsBundle.model_validate(
        {"episodes": [json.loads(f.read_text(encoding="utf-8")) for f in files]}
    )
    for script in bundle.episodes:
        words = sum(len(t.text.split()) for t in script.turns)
        assert words >= expect["min_words"]
        assert {t.speaker for t in script.turns} == set(expect["speakers"])


def test_assets_match_golden() -> None:
    data = _data()
    assert len(data["produced_episodes"]) == 2
    for ep in data["produced_episodes"]:
        image = DOCS / ep["image_rel_path"]
        audio = DOCS / ep["audio_rel_path"]
        assert image.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        with wave.open(str(audio), "rb") as handle:
            seconds = handle.getnframes() / handle.getframerate()
        assert seconds > 8 * 60, f"audio for episode {ep['episode_number']} is too short"
        assert len(ep["graphical_description"]) >= 30


def test_site_is_zero_backend() -> None:
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    assert "data/episodes_manifest.js" in html and "app.js" in html
    assert (DOCS / "data" / "episodes_manifest.js").read_text().startswith("window.PODCAST_DATA")
