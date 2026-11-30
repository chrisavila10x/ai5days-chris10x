"""Command-line runner: ``python -m latam_podcast.runner [--auto-approve-hitl]``."""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from pathlib import Path

from google.adk.runners import Runner
from google.genai import types

from latam_podcast.agents.swarm import APP_NAME, build_app
from latam_podcast.config import PodcastSettings, get_settings
from latam_podcast.memory.session_memory import create_memory_service, create_session_service
from latam_podcast.observability.logging_json import configure_agentops_logging
from latam_podcast.observability.tracing import configure_tracing
from latam_podcast.secrets import get_gemini_api_key

KICKOFF = (
    "Crea el podcast 'Transformación de IA en LATAM': calendario anual quincenal, guiones de los "
    "dos primeros episodios, portadas y audio, y publica la página estática."
)


async def run_pipeline(settings: PodcastSettings, *, api_key: str) -> list[str]:
    """Run the full swarm once and return the final text emitted by each agent."""
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    configure_agentops_logging(settings.db_path.parent / "agentops_logs.jsonl")
    configure_tracing(settings)

    app = build_app(settings, api_key=api_key)
    session_service = create_session_service(settings.db_path)
    memory_service = create_memory_service(settings.db_path)
    runner = Runner(app=app, session_service=session_service, memory_service=memory_service)
    session = await session_service.create_session(
        app_name=APP_NAME, user_id="producer", session_id=f"run-{uuid.uuid4().hex[:8]}"
    )
    summaries: list[str] = []
    message = types.Content(role="user", parts=[types.Part.from_text(text=KICKOFF)])
    async for event in runner.run_async(
        user_id="producer", session_id=session.id, new_message=message
    ):
        if event.is_final_response() and event.content and event.content.parts:
            text = "".join(p.text or "" for p in event.content.parts if p.text)
            print(f"[{event.author}] {text[:240].replace(chr(10), ' ')}")
            summaries.append(f"{event.author}: {text[:240]}")
    return summaries


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="LATAM AI podcast ADK swarm")
    parser.add_argument("--output-dir", default="docs", help="Static site output directory.")
    parser.add_argument(
        "--auto-approve-hitl",
        action="store_true",
        help="Programmatically approve human-in-the-loop checkpoints (use for CI/batch runs).",
    )
    args = parser.parse_args(argv)
    settings = get_settings(
        load_dotenv_file=True,
        output_dir=Path(args.output_dir),
        auto_approve_hitl=args.auto_approve_hitl,
    )
    api_key = get_gemini_api_key(required=True, load_dotenv_file=True)
    assert api_key is not None
    asyncio.run(run_pipeline(settings, api_key=api_key))
    return 0


if __name__ == "__main__":
    sys.exit(main())
