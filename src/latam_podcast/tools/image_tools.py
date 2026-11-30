"""Episode artwork tool: generates a cover image with Gemini and records Spanish description."""

from __future__ import annotations

import asyncio
from typing import Any

from google.adk.tools.tool_context import ToolContext

from latam_podcast.schemas import EpisodeArtwork, EpisodeScriptsBundle, ToolSuccessResponse
from latam_podcast.tools.common import (
    coerce_state_object,
    ensure_inside,
    episode_stem,
    get_active_settings,
    guided_error,
)
from latam_podcast.tools.gemini_media import build_client, generate_png_bytes


async def generate_episode_artwork(
    episode_number: int,
    image_prompt: str,
    graphical_description: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Generate the cover artwork PNG for one produced podcast episode.

    Call this once per produced episode (exactly two episodes) after the scripts exist.

    Args:
        episode_number: Episode number (1..27) that must match one of the scripted episodes.
        image_prompt: Detailed visual prompt for the image model (10-1500 characters). Describe
            composition, palette, and LATAM context. Never request text, logos or real people.
        graphical_description: Rich Spanish description (30-2000 characters) of the cover art
            that will be shown on the podcast web page.

    Returns:
        A dict with ``status='success'`` and the saved artwork metadata, or ``status='error'``
        with ``error_code``, ``message`` and ``recovery_instructions``.
    """
    try:
        bundle = EpisodeScriptsBundle.model_validate(
            coerce_state_object(tool_context.state.get("episode_scripts"))
        )
    except Exception:  # noqa: BLE001
        return guided_error(
            "SCRIPTS_NOT_AVAILABLE",
            "No valid episode scripts were found in session state.",
            "Run the ScriptAgent first so that 'episode_scripts' exists, then call this tool.",
        )
    valid_numbers = sorted(ep.episode_number for ep in bundle.episodes)
    if episode_number not in valid_numbers:
        return guided_error(
            "UNKNOWN_EPISODE",
            f"Episode {episode_number} is not one of the scripted episodes {valid_numbers}.",
            f"Retry with episode_number set to one of {valid_numbers}.",
        )
    if not (10 <= len(image_prompt) <= 1500):
        return guided_error(
            "INVALID_IMAGE_PROMPT",
            f"image_prompt has {len(image_prompt)} characters; expected 10-1500.",
            "Rewrite image_prompt to be a concise but vivid visual description and retry.",
        )

    settings = get_active_settings()
    stem = episode_stem(episode_number)
    rel_path = f"assets/images/{stem}.png"
    try:
        target = ensure_inside(settings.output_dir, settings.output_dir / rel_path)
        artwork = EpisodeArtwork(
            episode_number=episode_number,
            image_path=rel_path,
            mime_type="image/png",
            graphical_description=graphical_description,
            prompt_used=image_prompt,
        )
    except ValueError as exc:
        return guided_error(
            "INVALID_ARTWORK_METADATA",
            str(exc)[:400],
            "Ensure graphical_description is 30-2000 characters of Spanish text and retry.",
        )

    safe_prompt = (
        f"{image_prompt}\n\nEstilo: ilustración editorial moderna, horizontal 16:9, sin texto, "
        "sin logotipos y sin personas reales identificables."
    )
    try:
        client = build_client()
        png = await asyncio.to_thread(generate_png_bytes, client, settings.image_model, safe_prompt)
    except Exception as exc:  # noqa: BLE001
        return guided_error(
            "IMAGE_GENERATION_FAILED",
            f"Image model call failed: {type(exc).__name__}.",
            "Retry once with a simpler image_prompt; if it fails again, report the failure.",
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(png)
    tool_context.state[f"artwork_{episode_number}"] = artwork.model_dump()
    return ToolSuccessResponse(
        status="success",
        tool_name="generate_episode_artwork",
        summary=f"Artwork saved for episode {episode_number} ({len(png)} bytes).",
        artifact_paths=[rel_path],
        state_key=f"artwork_{episode_number}",
        metadata_items=[f"model={settings.image_model}"],
    ).model_dump()
