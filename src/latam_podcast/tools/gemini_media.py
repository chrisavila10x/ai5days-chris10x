"""Low-level Gemini API media helpers (image + multi-speaker TTS), using only GEMINI_API_KEY."""

from __future__ import annotations

import io
import re
import time
import wave
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from PIL import Image

from latam_podcast.schemas import DialogueTurn
from latam_podcast.secrets import get_gemini_api_key

TTS_SAMPLE_RATE_HZ = 24000
DEFAULT_VOICES: tuple[str, str] = ("Kore", "Puck")
_MAX_ATTEMPTS = 4


def build_client(api_key: str | None = None) -> genai.Client:
    """Create a Gemini API client authenticated only with GEMINI_API_KEY (never Vertex)."""
    key = api_key or get_gemini_api_key(required=True)
    return genai.Client(api_key=key)


def _retry(fn: Any, *, what: str) -> Any:
    """Run ``fn`` with exponential backoff for transient API failures."""
    last: Exception | None = None
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - surfaced after retries
            last = exc
            if attempt == _MAX_ATTEMPTS:
                break
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"{what} failed after {_MAX_ATTEMPTS} attempts: {type(last).__name__}")


def generate_png_bytes(client: genai.Client, model: str, prompt: str) -> bytes:
    """Generate one cover image with a Gemini image model and return normalized PNG bytes."""

    def _call() -> bytes:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
        )
        for candidate in response.candidates or []:
            for part in (candidate.content.parts if candidate.content else None) or []:
                inline = getattr(part, "inline_data", None)
                if inline is not None and inline.data:
                    image = Image.open(io.BytesIO(inline.data)).convert("RGB")
                    buffer = io.BytesIO()
                    image.save(buffer, format="PNG", optimize=True)
                    return buffer.getvalue()
        raise ValueError("Gemini image response contained no inline image data.")

    return _retry(_call, what="Image generation")


def chunk_turns(turns: list[DialogueTurn], max_words: int = 450) -> list[list[DialogueTurn]]:
    """Group consecutive dialogue turns into TTS-sized chunks (by spoken word count)."""
    chunks: list[list[DialogueTurn]] = []
    current: list[DialogueTurn] = []
    words = 0
    for turn in turns:
        turn_words = len(turn.text.split())
        if current and words + turn_words > max_words:
            chunks.append(current)
            current, words = [], 0
        current.append(turn)
        words += turn_words
    if current:
        chunks.append(current)
    return chunks


def _sample_rate_from_mime(mime_type: str | None) -> int:
    match = re.search(r"rate=(\d+)", mime_type or "")
    return int(match.group(1)) if match else TTS_SAMPLE_RATE_HZ


def _speech_config(speakers: tuple[str, str], voices: tuple[str, str]) -> types.SpeechConfig:
    return types.SpeechConfig(
        multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
            speaker_voice_configs=[
                types.SpeakerVoiceConfig(
                    speaker=speaker,
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                    ),
                )
                for speaker, voice in zip(speakers, voices, strict=True)
            ]
        )
    )


def _extract_pcm_and_rate(data: bytes, mime_type: str | None) -> tuple[bytes, int]:
    """Return raw 16-bit mono PCM bytes and sample rate from either RIFF WAV or raw L16 PCM."""
    if data[:4] == b"RIFF":
        with wave.open(io.BytesIO(data), "rb") as handle:
            return handle.readframes(handle.getnframes()), handle.getframerate()
    return data, _sample_rate_from_mime(mime_type)


def synthesize_chunk_pcm(
    client: genai.Client,
    model: str,
    chunk: list[DialogueTurn],
    speakers: tuple[str, str],
    voices: tuple[str, str] = DEFAULT_VOICES,
) -> tuple[bytes, int]:
    """Synthesize one chunk of a two-speaker Spanish dialogue; return (PCM16 bytes, sample rate)."""
    parts = [
        types.Part(
            text=turn.text,
            speech_metadata=types.SpeechMetadata(speaker=turn.speaker, style=turn.style),
        )
        for turn in chunk
    ]
    contents = [types.Content(role="user", parts=parts)]

    def _call() -> tuple[bytes, int]:
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=_speech_config(speakers, voices),
            ),
        )
        for candidate in response.candidates or []:
            for part in (candidate.content.parts if candidate.content else None) or []:
                inline = getattr(part, "inline_data", None)
                if inline is not None and inline.data:
                    return _extract_pcm_and_rate(inline.data, inline.mime_type)
        raise ValueError("Gemini TTS response contained no inline audio data.")

    return _retry(_call, what="Speech synthesis")


def write_wav(path: Path, pcm: bytes, sample_rate: int = TTS_SAMPLE_RATE_HZ) -> float:
    """Write 16-bit mono PCM to a RIFF WAV file and return the exact duration in seconds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm)
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / float(handle.getframerate())


def silence_pcm(seconds: float, sample_rate: int = TTS_SAMPLE_RATE_HZ) -> bytes:
    """Return ``seconds`` of 16-bit mono silence."""
    return b"\x00\x00" * int(seconds * sample_rate)
