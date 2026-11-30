"""Recursive PII and secret redaction for logs, spans, and persistent memory (Rubric 4.4)."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import PurePath
from typing import Any

from pydantic import BaseModel

from latam_podcast.secrets import scrub_secret_from_text

DEFAULT_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "password",
        "passwd",
        "secret",
        "token",
        "private_key",
        "gemini_api_key",
        "access_token",
        "refresh_token",
        "client_secret",
        "auth_token",
        "bearer",
        "credit_card",
        "card_number",
        "cvv",
        "ssn",
        "curp",
        "rfc",
        "cpf",
        "dni",
        "cuit",
        "cuil",
    }
)

_SENSITIVE_KEY_SUFFIXES: tuple[str, ...] = (
    "_api_key",
    "_apikey",
    "_secret",
    "_password",
    "_passwd",
    "_private_key",
    "_access_token",
    "_refresh_token",
    "_client_secret",
    "_auth_token",
    "_bearer",
)

_PEM_KEY_RE = re.compile(
    r"-{5}BEGIN\s+(?:[A-Z0-9]+\s+)*PRIVATE KEY-{5}[\s\S]*?"
    r"-{5}END\s+(?:[A-Z0-9]+\s+)*PRIVATE KEY-{5}",
    re.MULTILINE,
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_INTL_PHONE_RE = re.compile(r"(?<!\w)\+\d{1,3}(?:[\s.-]?\(?\d{1,4}\)?){1,4}[\s.-]?\d{3,4}(?!\w)")
_LOCAL_PHONE_RE = re.compile(
    r"(?<![\w-])(?:\(\d{2,4}\)[\s.-]?\d{3,4}[\s.-]?\d{4}|\d{3}[-\s.]\d{3}[-\s.]\d{4})(?![\w-])"
)
_CARD_RE = re.compile(
    r"(?<![A-Za-z0-9.+])(?:\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{1,7}"
    r"|\d{4}[-\s]?\d{6}[-\s]?\d{5})(?![A-Za-z0-9.])"
)
_CURP_RE = re.compile(r"\b[A-Z]{4}\d{6}[HM][A-Z]{5}[A-Z0-9]\d\b")
_RFC_RE = re.compile(r"\b[A-Z&Ñ]{3,4}\d{6}[A-Z0-9]{3}\b")
_CPF_RE = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")
_CUIT_RE = re.compile(r"\b\d{2}-\d{8}-\d\b")
_LABELED_NATIONAL_ID_RE = re.compile(
    r"(?i)\b(CURP|RFC|CPF|DNI|CUIT|CUIL|RUT)\s*[:=#]?\s*[A-Z0-9.-]{6,20}\b"
)


class PIIRedactor:
    """Recursively scrubs secrets, API keys, and PII across Python values."""

    def __init__(
        self,
        *,
        extra_secrets: Iterable[str] | None = None,
        redact_keys: frozenset[str] = DEFAULT_SENSITIVE_KEYS,
    ) -> None:
        self.extra_secrets: tuple[str, ...] = tuple(
            s.strip() for s in (extra_secrets or ()) if isinstance(s, str) and len(s.strip()) >= 6
        )
        self.redact_keys: frozenset[str] = frozenset(k.strip().lower() for k in redact_keys)

    def _is_sensitive_key(self, key: str) -> bool:
        normalized = key.strip().lower().replace("-", "_")
        if normalized in self.redact_keys:
            return True
        return normalized.endswith(_SENSITIVE_KEY_SUFFIXES)

    def redact_text(self, text: str) -> str:
        """Scrub API keys, tokens, PEM blocks, emails, phones, cards, and LATAM national IDs."""
        if not text:
            return text

        scrubbed = scrub_secret_from_text(text)
        for secret in self.extra_secrets:
            scrubbed = scrub_secret_from_text(scrubbed, secret=secret)

        scrubbed = _PEM_KEY_RE.sub("[REDACTED_PRIVATE_KEY]", scrubbed)
        scrubbed = _EMAIL_RE.sub("[REDACTED_EMAIL]", scrubbed)
        scrubbed = _INTL_PHONE_RE.sub("[REDACTED_PHONE]", scrubbed)
        scrubbed = _CARD_RE.sub("[REDACTED_CARD]", scrubbed)
        scrubbed = _LOCAL_PHONE_RE.sub("[REDACTED_PHONE]", scrubbed)
        scrubbed = _CURP_RE.sub("[REDACTED_NATIONAL_ID]", scrubbed)
        scrubbed = _RFC_RE.sub("[REDACTED_NATIONAL_ID]", scrubbed)
        scrubbed = _CPF_RE.sub("[REDACTED_NATIONAL_ID]", scrubbed)
        scrubbed = _CUIT_RE.sub("[REDACTED_NATIONAL_ID]", scrubbed)
        scrubbed = _LABELED_NATIONAL_ID_RE.sub(r"\1: [REDACTED_NATIONAL_ID]", scrubbed)
        return scrubbed

    def redact(self, value: Any, *, _depth: int = 0) -> Any:
        """Recursively scrub secrets and PII from strings, mappings, sequences, and models."""
        if _depth > 20:
            return "[REDACTED_MAX_DEPTH]"

        if value is None or isinstance(value, (bool, int, float)):
            return value

        if isinstance(value, str):
            return self.redact_text(value)

        if isinstance(value, PurePath):
            return self.redact_text(str(value))

        if isinstance(value, BaseModel):
            return self.redact(value.model_dump(), _depth=_depth + 1)

        if isinstance(value, Mapping):
            result: dict[str, Any] = {}
            for raw_key, item_val in value.items():
                key_str = str(raw_key)
                if self._is_sensitive_key(key_str):
                    if item_val is None or item_val == "":
                        result[key_str] = item_val
                    elif isinstance(item_val, (Mapping, list, tuple, set, frozenset, BaseModel)):
                        result[key_str] = self.redact(item_val, _depth=_depth + 1)
                    else:
                        result[key_str] = "[REDACTED]"
                else:
                    result[key_str] = self.redact(item_val, _depth=_depth + 1)
            return result

        if isinstance(value, list):
            return [self.redact(item, _depth=_depth + 1) for item in value]

        if isinstance(value, tuple):
            return tuple(self.redact(item, _depth=_depth + 1) for item in value)

        if isinstance(value, (set, frozenset)):
            return [self.redact(item, _depth=_depth + 1) for item in value]

        return self.redact_text(str(value))


DEFAULT_REDACTOR = PIIRedactor()


def redact_pii(value: Any) -> Any:
    """Convenience helper using DEFAULT_REDACTOR to scrub PII and secrets recursively."""
    return DEFAULT_REDACTOR.redact(value)


__all__ = [
    "DEFAULT_SENSITIVE_KEYS",
    "DEFAULT_REDACTOR",
    "PIIRedactor",
    "redact_pii",
]
