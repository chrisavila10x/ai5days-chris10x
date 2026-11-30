"""Secret management and Gemini Developer API mode enforcement (Rubric 5.3)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
USE_VERTEXAI_ENV = "GOOGLE_GENAI_USE_VERTEXAI"
GCP_SECRET_RESOURCE_ENV = "GCP_SECRET_RESOURCE"

PLACEHOLDER_VALUES: frozenset[str] = frozenset(
    {
        "",
        "your-api-key-here",
        "your_api_key_here",
        "your-gemini-api-key-here",
        "your_gemini_api_key_here",
        "your_gemini_api_key",
        "your-gemini-api-key",
        "replace_with_gemini_api_key",
        "replace-me",
        "changeme",
        "placeholder",
    }
)

_GCP_RESOURCE_RE = re.compile(
    r"^projects/[A-Za-z0-9._-]+/secrets/[A-Za-z0-9._-]+(/versions/([A-Za-z0-9._-]+|latest))?$"
)

_SECRET_SCRUB_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z_-]{16,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"\bsk-[A-Za-z0-9._-]{8,}"),
    re.compile(r"\bya29\.[0-9A-Za-z._-]{8,}"),
    re.compile(r"(?i)\b(secret|api_key|api-key|token|password)\s*=\s*([^\s,;\"']+)"),
)


def scrub_secret_from_text(text: str, secret: str | None = None) -> str:
    """Redact API keys, Bearer/OAuth tokens, secret= assignments, and literal secrets."""
    scrubbed = text
    if secret:
        stripped = secret.strip()
        if len(stripped) >= 6:
            scrubbed = scrubbed.replace(stripped, "[REDACTED_API_KEY]")
    for idx, pattern in enumerate(_SECRET_SCRUB_PATTERNS):
        if idx == len(_SECRET_SCRUB_PATTERNS) - 1:
            scrubbed = pattern.sub(r"\1=[REDACTED_API_KEY]", scrubbed)
        else:
            scrubbed = pattern.sub("[REDACTED_API_KEY]", scrubbed)
    return scrubbed


def mask_secret(value: str | None) -> str:
    """Return a fixed redaction label without revealing any characters of the secret."""
    if value is None or not value.strip():
        return "[UNSET]"
    return "[REDACTED_SECRET]"


class SecretConfigurationError(RuntimeError):
    """Raised when GEMINI_API_KEY or API mode configuration is invalid or missing."""

    def __init__(self, message: str, *, recovery_instructions: str | None = None) -> None:
        scrubbed_message = scrub_secret_from_text(message)
        self.recovery_instructions = (
            scrub_secret_from_text(recovery_instructions) if recovery_instructions else ""
        )
        full_message = (
            f"{scrubbed_message} {self.recovery_instructions}".strip()
            if self.recovery_instructions
            else scrubbed_message
        )
        super().__init__(full_message)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({str(self)!r})"


class SecretStatus(BaseModel):
    """Non-sensitive diagnostic snapshot of Gemini API key configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gemini_api_key_configured: bool = Field(
        ...,
        description="Whether a non-placeholder GEMINI_API_KEY is available.",
    )
    masked_key: str = Field(
        ...,
        description="Redacted status label ('[REDACTED_SECRET]' or '[UNSET]').",
    )
    use_vertexai: Literal["FALSE"] = Field(
        ...,
        description="Enforced GOOGLE_GENAI_USE_VERTEXAI setting ('FALSE').",
    )
    source: Literal["env", "gcp_secret_manager", "unset"] = Field(
        ...,
        description="Where the API key was resolved from.",
    )


def enforce_gemini_developer_api_mode(*, force: bool = True) -> str:
    """Ensure Vertex AI mode is disabled so ADK/GenAI use GEMINI_API_KEY only."""
    raw = os.environ.get(USE_VERTEXAI_ENV, "").strip()
    upper = raw.upper()
    if upper in {"TRUE", "1", "YES"}:
        raise SecretConfigurationError(
            "Vertex AI mode (GOOGLE_GENAI_USE_VERTEXAI=TRUE) is forbidden; "
            "this system uses Gemini Developer API with GEMINI_API_KEY only.",
            recovery_instructions=(
                "Set GOOGLE_GENAI_USE_VERTEXAI=FALSE and unset any Vertex AI overrides."
            ),
        )
    if raw and upper not in {"FALSE", "0", "NO"}:
        raise SecretConfigurationError(
            f"Invalid {USE_VERTEXAI_ENV} value; only FALSE is permitted.",
            recovery_instructions="Set GOOGLE_GENAI_USE_VERTEXAI=FALSE.",
        )
    if force and (not raw or upper in {"FALSE", "0", "NO"}):
        os.environ[USE_VERTEXAI_ENV] = "FALSE"
    return "FALSE"


def _normalize_gcp_secret_resource(resource_name: str) -> str:
    candidate = resource_name.strip()
    if not _GCP_RESOURCE_RE.match(candidate):
        raise SecretConfigurationError(
            "Invalid GCP_SECRET_RESOURCE format.",
            recovery_instructions=(
                "Use 'projects/<project>/secrets/<secret>' or "
                "'projects/<project>/secrets/<secret>/versions/latest'."
            ),
        )
    if "/versions/" not in candidate:
        candidate = f"{candidate}/versions/latest"
    return candidate


def _fetch_from_gcp_secret_manager(resource_name: str) -> str:
    """Lazily fetch GEMINI_API_KEY from GCP Secret Manager without hard GCP dependency."""
    full_resource = _normalize_gcp_secret_resource(resource_name)
    try:
        from google.cloud import secretmanager
    except ImportError as exc:
        raise SecretConfigurationError(
            "GCP_SECRET_RESOURCE is set, but google-cloud-secret-manager is not installed.",
            recovery_instructions=(
                'Install optional GCP extra via `pip install ".[gcp]"` '
                "or export GEMINI_API_KEY directly in your environment."
            ),
        ) from exc

    try:
        client = secretmanager.SecretManagerServiceClient()
        response = client.access_secret_version(request={"name": full_resource})
        payload = response.payload.data.decode("utf-8")
    except Exception as exc:
        raise SecretConfigurationError(
            scrub_secret_from_text(
                f"Failed to access GCP Secret Manager resource {full_resource}: {exc}"
            ),
            recovery_instructions=(
                "Verify Secret Manager IAM permissions and resource path, "
                "or provide GEMINI_API_KEY in the environment."
            ),
        ) from exc

    if any(ch.isspace() for ch in payload):
        raise SecretConfigurationError(
            "Secret retrieved from GCP Secret Manager contains leading, trailing, or internal "
            "whitespace.",
            recovery_instructions=(
                "Store a single-line GEMINI_API_KEY in GCP Secret Manager without spaces or "
                "trailing newlines."
            ),
        )
    if not payload or payload.lower() in PLACEHOLDER_VALUES:
        raise SecretConfigurationError(
            "Secret retrieved from GCP Secret Manager is empty or a placeholder value."
        )
    return payload


def _resolve_gemini_api_key(
    *,
    required: bool = True,
    load_dotenv_file: bool = False,
    dotenv_path: Path | str | None = None,
    gcp_secret_resource: str | None = None,
) -> tuple[str | None, Literal["env", "gcp_secret_manager", "unset"]]:
    enforce_gemini_developer_api_mode(force=True)

    if load_dotenv_file or dotenv_path is not None:
        from dotenv import find_dotenv, load_dotenv

        if dotenv_path is not None:
            resolved_path = Path(dotenv_path)
            if resolved_path.is_file():
                load_dotenv(dotenv_path=resolved_path, override=False)
        else:
            cwd_dotenv = Path.cwd() / ".env"
            if cwd_dotenv.is_file():
                load_dotenv(dotenv_path=cwd_dotenv, override=False)
            else:
                discovered = find_dotenv(usecwd=True)
                if discovered:
                    load_dotenv(dotenv_path=discovered, override=False)

    raw_key = os.environ.get(GEMINI_API_KEY_ENV)
    if raw_key is not None:
        stripped = raw_key.strip()
        if stripped:
            if raw_key != stripped or any(ch.isspace() for ch in stripped):
                raise SecretConfigurationError(
                    "GEMINI_API_KEY contains leading, trailing, or internal whitespace.",
                    recovery_instructions=(
                        "Provide a single-line GEMINI_API_KEY without spaces or newlines."
                    ),
                )
            if stripped.lower() not in PLACEHOLDER_VALUES:
                return stripped, "env"
        elif any(ch in raw_key for ch in ("\n", "\r")):
            raise SecretConfigurationError(
                "GEMINI_API_KEY contains invalid newline characters.",
                recovery_instructions="Provide a valid single-line GEMINI_API_KEY.",
            )

    gcp_resource = (gcp_secret_resource or os.environ.get(GCP_SECRET_RESOURCE_ENV, "")).strip()
    if gcp_resource:
        secret = _fetch_from_gcp_secret_manager(gcp_resource)
        os.environ[GEMINI_API_KEY_ENV] = secret
        return secret, "gcp_secret_manager"

    if not required:
        return None, "unset"

    raise SecretConfigurationError(
        "GEMINI_API_KEY is not configured.",
        recovery_instructions=(
            "Export GEMINI_API_KEY in your shell or local .env file "
            "(with GOOGLE_GENAI_USE_VERTEXAI=FALSE), or set "
            "GCP_SECRET_RESOURCE=projects/<id>/secrets/<name>/versions/latest."
        ),
    )


def get_gemini_api_key(
    required: bool = True,
    *,
    load_dotenv_file: bool = False,
    dotenv_path: Path | str | None = None,
    gcp_secret_resource: str | None = None,
) -> str | None:
    """Resolve GEMINI_API_KEY from env/.env or GCP Secret Manager, enforcing Developer API mode.

    ``load_dotenv_file`` defaults to ``False`` so offline tests stay isolated from a
    developer's local ``.env``; CLI entrypoints such as ``runner.py`` should pass
    ``load_dotenv_file=True``.
    """
    key, _ = _resolve_gemini_api_key(
        required=required,
        load_dotenv_file=load_dotenv_file,
        dotenv_path=dotenv_path,
        gcp_secret_resource=gcp_secret_resource,
    )
    return key


def get_secret_status(
    *,
    load_dotenv_file: bool = False,
    dotenv_path: Path | str | None = None,
) -> SecretStatus:
    """Return non-sensitive diagnostic status for GEMINI_API_KEY without exposing raw secrets."""
    key, source = _resolve_gemini_api_key(
        required=False,
        load_dotenv_file=load_dotenv_file,
        dotenv_path=dotenv_path,
    )
    return SecretStatus(
        gemini_api_key_configured=key is not None,
        masked_key=mask_secret(key),
        use_vertexai="FALSE",
        source=source,
    )


__all__ = [
    "GEMINI_API_KEY_ENV",
    "USE_VERTEXAI_ENV",
    "GCP_SECRET_RESOURCE_ENV",
    "PLACEHOLDER_VALUES",
    "SecretConfigurationError",
    "SecretStatus",
    "enforce_gemini_developer_api_mode",
    "mask_secret",
    "scrub_secret_from_text",
    "get_gemini_api_key",
    "get_secret_status",
]
