"""Audio synthesis and static-site publishing tools (both gated by HITL confirmation)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any

from google.adk.tools.tool_context import ToolContext

from latam_podcast.hitl.confirmation import require_or_request_confirmation
from latam_podcast.schemas import (
    EpisodeArtwork,
    EpisodeAudio,
    EpisodeScript,
    EpisodeScriptsBundle,
    PodcastCalendar,
    ProducedEpisodeManifestItem,
    PublishedManifest,
    ToolSuccessResponse,
)
from latam_podcast.tools.common import (
    coerce_state_object,
    ensure_inside,
    episode_stem,
    get_active_settings,
    guided_error,
)
from latam_podcast.tools.gemini_media import (
    DEFAULT_VOICES,
    TTS_SAMPLE_RATE_HZ,
    build_client,
    chunk_turns,
    silence_pcm,
    synthesize_chunk_pcm,
    write_wav,
)


def _load_script(tool_context: ToolContext, episode_number: int) -> EpisodeScript | None:
    try:
        bundle = EpisodeScriptsBundle.model_validate(
            coerce_state_object(tool_context.state.get("episode_scripts"))
        )
    except Exception:  # noqa: BLE001
        return None
    return next((e for e in bundle.episodes if e.episode_number == episode_number), None)


def _synthesize_episode(script: EpisodeScript, settings: Any) -> tuple[bytes, int]:
    client = build_client()
    speakers = list(dict.fromkeys(t.speaker for t in script.turns))
    pair = (speakers[0], speakers[1])
    pcm_parts: list[bytes] = []
    rate = TTS_SAMPLE_RATE_HZ
    for chunk in chunk_turns(script.turns):
        # Gemini multi-speaker TTS needs both speakers present; split lone-speaker chunks safely.
        present = {t.speaker for t in chunk}
        if len(present) < 2:
            other = pair[1] if chunk[0].speaker == pair[0] else pair[0]
            chunk = [*chunk, type(chunk[0])(speaker=other, style="neutral", text="Claro.")]
        data, rate = synthesize_chunk_pcm(client, settings.tts_model, chunk, pair, DEFAULT_VOICES)
        pcm_parts.append(data)
        pcm_parts.append(silence_pcm(0.35, rate))
    return b"".join(pcm_parts), rate


async def synthesize_episode_audio(
    episode_number: int, tool_context: ToolContext
) -> dict[str, Any]:
    """Synthesize the full Spanish two-host audio (WAV) for one scripted episode.

    This is a costly, high-stakes action, so it asks for human confirmation first unless the
    run was started with auto-approval. Call once per produced episode.

    Args:
        episode_number: Episode number (1..27) that must match a scripted episode.

    Returns:
        A dict with ``status='success'`` plus the WAV path and duration, ``status=
        'pending_confirmation'`` while waiting for a human, or ``status='error'`` with
        ``recovery_instructions``.
    """
    settings = get_active_settings()
    script = _load_script(tool_context, episode_number)
    if script is None:
        return guided_error(
            "UNKNOWN_EPISODE",
            f"No scripted episode with number {episode_number} was found in session state.",
            "Call this tool with an episode_number present in the generated episode scripts.",
        )
    speakers = list(dict.fromkeys(t.speaker for t in script.turns))
    if len(speakers) != 2:
        return guided_error(
            "UNSUPPORTED_SPEAKER_COUNT",
            f"Script has {len(speakers)} distinct speakers; TTS supports exactly 2.",
            "Ask the ScriptAgent to rewrite the episode with exactly two hosts.",
        )
    decision = require_or_request_confirmation(
        tool_context,
        action_name="synthesize_episode_audio",
        hint=f"Approve Gemini TTS synthesis for episode {episode_number} ({script.title}).",
        payload={"episode_number": episode_number, "model": settings.tts_model},
        auto_approve=settings.auto_approve_hitl,
    )
    if not decision.approved:
        return decision.response_dict or guided_error(
            "NOT_APPROVED", decision.reason, "Wait for human approval before retrying."
        )

    rel_path = f"assets/audio/{episode_stem(episode_number)}.wav"
    try:
        target = ensure_inside(settings.output_dir, settings.output_dir / rel_path)
        pcm, rate = await asyncio.to_thread(_synthesize_episode, script, settings)
        duration = write_wav(target, pcm, rate)
        audio = EpisodeAudio(
            episode_number=episode_number,
            audio_path=rel_path,
            mime_type="audio/wav",
            duration_seconds=round(duration, 2),
            sample_rate_hz=rate,
        )
    except Exception as exc:  # noqa: BLE001
        return guided_error(
            "AUDIO_SYNTHESIS_FAILED",
            f"Speech synthesis failed: {type(exc).__name__}.",
            "Retry this tool once; if it fails again, report the failure instead of looping.",
        )
    tool_context.state[f"audio_{episode_number}"] = audio.model_dump()
    return ToolSuccessResponse(
        status="success",
        tool_name="synthesize_episode_audio",
        summary=f"Episode {episode_number} audio saved ({duration:.1f}s).",
        artifact_paths=[rel_path],
        state_key=f"audio_{episode_number}",
        metadata_items=[f"model={settings.tts_model}", f"duration_seconds={duration:.1f}"],
    ).model_dump()


def _summary(script: EpisodeScript) -> str:
    first = " ".join(script.turns[0].text.split()[:45])
    return f"{first}…"


async def publish_static_podcast_site(tool_context: ToolContext) -> dict[str, Any]:
    """Publish calendar, scripts, artwork and audio into the zero-backend static web page data.

    Writes ``data/podcast_data.json`` and ``data/episodes_manifest.js`` under the output
    directory so ``index.html`` works from ``file://`` and GitHub Pages. Requires that artwork
    and audio exist for every scripted episode, and asks for human confirmation first.

    Returns:
        A dict with ``status='success'`` and the written file paths, ``status=
        'pending_confirmation'``, or ``status='error'`` with ``recovery_instructions``.
    """
    settings = get_active_settings()
    state = tool_context.state
    try:
        calendar = PodcastCalendar.model_validate(
            coerce_state_object(state.get("podcast_calendar"))
        )
        bundle = EpisodeScriptsBundle.model_validate(
            coerce_state_object(state.get("episode_scripts"))
        )
    except Exception:  # noqa: BLE001
        return guided_error(
            "INPUTS_NOT_READY",
            "Calendar or scripts are missing or invalid in session state.",
            "Make sure the Calendar and Script agents completed successfully, then retry.",
        )

    items: list[ProducedEpisodeManifestItem] = []
    missing: list[str] = []
    by_number = {e.episode_number: e for e in calendar.episodes}
    for script in sorted(bundle.episodes, key=lambda e: e.episode_number):
        n = script.episode_number
        art_raw, audio_raw = state.get(f"artwork_{n}"), state.get(f"audio_{n}")
        if not art_raw:
            missing.append(f"artwork for episode {n}")
        if not audio_raw:
            missing.append(f"audio for episode {n}")
        if not art_raw or not audio_raw or n not in by_number:
            continue
        art, audio = EpisodeArtwork.model_validate(art_raw), EpisodeAudio.model_validate(audio_raw)
        items.append(
            ProducedEpisodeManifestItem(
                episode_number=n,
                title=by_number[n].title,
                release_date=by_number[n].release_date,
                image_rel_path=art.image_path,
                audio_rel_path=audio.audio_path,
                graphical_description=art.graphical_description,
                script_summary=_summary(script),
                estimated_duration_minutes=script.estimated_duration_minutes,
                duration_seconds=audio.duration_seconds,
                turns=script.turns,
            )
        )
    if missing:
        return guided_error(
            "MISSING_ASSETS",
            "Cannot publish yet; missing: " + ", ".join(missing) + ".",
            "Call generate_episode_artwork / synthesize_episode_audio for the missing items "
            "and then call this tool again.",
        )

    decision = require_or_request_confirmation(
        tool_context,
        action_name="publish_static_podcast_site",
        hint="Approve publishing the podcast showcase data to the static site.",
        payload={"episodes": [i.episode_number for i in items]},
        auto_approve=settings.auto_approve_hitl,
    )
    if not decision.approved:
        return decision.response_dict or guided_error(
            "NOT_APPROVED", decision.reason, "Wait for human approval before retrying."
        )

    manifest = PublishedManifest(
        podcast_title=calendar.podcast_title,
        language=calendar.language,
        cadence=calendar.cadence,
        generated_at_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        calendar=calendar.episodes,
        produced_episodes=items,
        site_entry_path="index.html",
        data_json_path="data/podcast_data.json",
        manifest_js_path="data/episodes_manifest.js",
    )
    payload = json.dumps(manifest.model_dump(), ensure_ascii=False, indent=2)
    data_dir = settings.output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    json_path = ensure_inside(settings.output_dir, data_dir / "podcast_data.json")
    js_path = ensure_inside(settings.output_dir, data_dir / "episodes_manifest.js")
    json_path.write_text(payload + "\n", encoding="utf-8")
    js_path.write_text(f"window.PODCAST_DATA = {payload};\n", encoding="utf-8")
    state["publish_report"] = {"episodes": [i.episode_number for i in items]}
    return ToolSuccessResponse(
        status="success",
        tool_name="publish_static_podcast_site",
        summary=f"Published {len(items)} episodes to the static site.",
        artifact_paths=["data/podcast_data.json", "data/episodes_manifest.js", "index.html"],
        state_key="publish_report",
        metadata_items=[f"episodes={len(items)}"],
    ).model_dump()
