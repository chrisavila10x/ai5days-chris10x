"""ADK multi-agent swarm: Sequential pipeline with strategic Gemini model routing."""

from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.apps.app import App
from google.adk.tools import FunctionTool
from pydantic import BaseModel

from latam_podcast.agents.instructions import (
    CALENDAR_INSTRUCTION,
    IMAGE_INSTRUCTION,
    PUBLISHER_INSTRUCTION,
    SCRIPT_INSTRUCTION,
)
from latam_podcast.config import PodcastSettings
from latam_podcast.hitl.confirmation import create_resumability_config
from latam_podcast.memory.session_memory import create_events_compaction_config
from latam_podcast.plugins.agentops_plugin import AgentOpsPlugin
from latam_podcast.schemas import EpisodeScriptsBundle, PodcastCalendar, export_gemini_json_schema
from latam_podcast.tools.calendar_tools import persist_calendar_callback, persist_scripts_callback
from latam_podcast.tools.common import set_active_settings
from latam_podcast.tools.image_tools import generate_episode_artwork
from latam_podcast.tools.media_publisher_tools import (
    publish_static_podcast_site,
    synthesize_episode_audio,
)

APP_NAME = "latam_ai_podcast"

# Gemini rejects schemas with too many states; keep the wire schema structural and let the
# strict Pydantic models (applied by the persist callbacks) enforce bounds and patterns.
_SCHEMA_STRIP_KEYS = frozenset(
    {
        "title",
        "description",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "pattern",
        "minItems",
        "maxItems",
        "additionalProperties",
        "default",
    }
)


def _strip_constraints(node: Any) -> Any:
    """Drop validation keywords but keep property NAMES (e.g. a field called title)."""
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key == "properties" and isinstance(value, dict):
                out[key] = {name: _strip_constraints(sub) for name, sub in value.items()}
            elif key not in _SCHEMA_STRIP_KEYS:
                out[key] = _strip_constraints(value)
        return out
    if isinstance(node, list):
        return [_strip_constraints(item) for item in node]
    return node


def _wire_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    return _strip_constraints(export_gemini_json_schema(model_cls, inline_defs=True))


def build_agents(settings: PodcastSettings) -> SequentialAgent:
    """Build the four-agent sequential swarm.

    Planning agents (calendar, scripts) use the strong planner model with structured output;
    tool-driven agents (artwork, consolidation) use the fast low-cost model.
    """
    set_active_settings(settings)

    def _structured(model_cls: type) -> object:
        return settings.build_adk_generate_content_config(
            "planner",
            response_mime_type="application/json",
            response_json_schema=_wire_schema(model_cls),
        )

    fast_cfg = settings.build_adk_generate_content_config("fast")

    calendar_agent = LlmAgent(
        name="CalendarAgent",
        description="Writes the 1-year biweekly Spanish podcast calendar.",
        model=settings.planner_model,
        instruction=CALENDAR_INSTRUCTION,
        output_key="podcast_calendar",
        generate_content_config=_structured(PodcastCalendar),
        after_agent_callback=persist_calendar_callback,
    )
    script_agent = LlmAgent(
        name="ScriptAgent",
        description="Reads the calendar and writes two 15-minute Spanish scripts.",
        model=settings.planner_model,
        instruction=SCRIPT_INSTRUCTION,
        output_key="episode_scripts",
        generate_content_config=_structured(EpisodeScriptsBundle),
        after_agent_callback=persist_scripts_callback,
    )
    image_agent = LlmAgent(
        name="ImageAgent",
        description="Generates cover artwork and graphical descriptions for each episode.",
        model=settings.fast_model,
        instruction=IMAGE_INSTRUCTION,
        tools=[FunctionTool(generate_episode_artwork)],
        output_key="episode_artwork_report",
        generate_content_config=fast_cfg,
    )
    publisher_agent = LlmAgent(
        name="ConsolidatorPublisherAgent",
        description="Synthesizes audio, then publishes the static podcast web page.",
        model=settings.fast_model,
        instruction=PUBLISHER_INSTRUCTION,
        tools=[FunctionTool(synthesize_episode_audio), FunctionTool(publish_static_podcast_site)],
        output_key="publish_summary",
        generate_content_config=fast_cfg,
    )
    return SequentialAgent(
        name="PodcastSwarm",
        description="Calendar -> Scripts -> Artwork -> Audio + static site.",
        sub_agents=[calendar_agent, script_agent, image_agent, publisher_agent],
    )


def build_app(settings: PodcastSettings, *, api_key: str | None = None) -> App:
    """Wrap the swarm in an ADK App with AgentOps plugin, compaction, and resumability."""
    return App(
        name=APP_NAME,
        root_agent=build_agents(settings),
        plugins=[AgentOpsPlugin()],
        events_compaction_config=create_events_compaction_config(settings, api_key=api_key),
        resumability_config=create_resumability_config(),
    )
