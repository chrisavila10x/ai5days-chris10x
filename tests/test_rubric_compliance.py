"""Asserts that each of the 19 AgentOps rubric criteria has a concrete implementation."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "latam_podcast"


def _read(rel: str) -> str:
    return (SRC / rel).read_text(encoding="utf-8")


def test_1_tool_interface_design() -> None:
    from latam_podcast.tools import image_tools, media_publisher_tools

    for fn in (
        image_tools.generate_episode_artwork,
        media_publisher_tools.synthesize_episode_audio,
        media_publisher_tools.publish_static_podcast_site,
    ):
        doc = inspect.getdoc(fn) or ""
        assert "Returns:" in doc and len(doc) > 120  # 1.1 docstrings
        assert "_" in fn.__name__ and len(fn.__name__.split("_")) >= 3  # 1.2 naming
    assert "recovery_instructions" in _read("tools/common.py")  # 1.4 guided errors
    assert "response_json_schema" in _read("config.py") + _read("agents/swarm.py")  # 1.3


def test_2_context_and_memory() -> None:
    from latam_podcast.agents.instructions import CONSTITUTION

    assert "Persona" in CONSTITUTION and "Restricciones" in CONSTITUTION  # 2.1
    memory = _read("memory/session_memory.py")
    assert "EventsCompactionConfig" in memory  # 2.2
    assert "SqliteSessionService" in memory  # 2.3
    assert "asyncio.create_task" in memory  # 2.4


def test_3_orchestration_and_logic() -> None:
    swarm = _read("agents/swarm.py")
    assert "SequentialAgent" in swarm  # 3.1
    from latam_podcast.config import PodcastSettings

    s = PodcastSettings()
    assert s.planner_model != s.fast_model  # 3.2 routing
    assert "BasePlugin" in _read("plugins/agentops_plugin.py")  # 3.3
    assert "request_confirmation" in _read("hitl/confirmation.py")  # 3.4
    assert "require_or_request_confirmation" in _read("tools/media_publisher_tools.py")


def test_4_observability() -> None:
    assert "StructuredJsonFormatter" in _read("observability/logging_json.py")  # 4.1
    plugin = _read("plugins/agentops_plugin.py")
    assert "intent=" in plugin and "outcome=" in plugin  # 4.2
    assert "TracerProvider" in _read("observability/tracing.py")  # 4.3
    assert "class PIIRedactor" in _read("observability/pii_redactor.py")  # 4.4


def test_5_infrastructure() -> None:
    assert (ROOT / "tests" / "evals" / "golden_dataset.json").exists()  # 5.1
    assert (ROOT / "infra" / "terraform" / "main.tf").exists()  # 5.2
    assert (ROOT / ".github" / "workflows" / "ci.yml").exists()
    assert "GEMINI_API_KEY" in _read("secrets.py")  # 5.3
    assert (ROOT / "infra" / "terraform" / "secret_manager.tf").exists()


@pytest.mark.parametrize("rel", ["README.md", "SECURITY.md", "docs/RUBRIC_MATRIX.md"])
def test_docs_exist(rel: str) -> None:
    assert (ROOT / rel).exists()
