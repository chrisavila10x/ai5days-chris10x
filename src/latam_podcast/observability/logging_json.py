"""Structured single-line JSON logging with PII redaction and OTel correlation (Rubric 4.1)."""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentelemetry import trace

from latam_podcast.observability.pii_redactor import DEFAULT_REDACTOR, PIIRedactor

_LOG_CONTEXT_VAR: ContextVar[dict[str, Any] | None] = ContextVar(
    "latam_podcast_log_context",
    default=None,
)

_STANDARD_RECORD_ATTRS: frozenset[str] = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)

_CORE_EVENT_FIELDS: tuple[str, ...] = (
    "trace_id",
    "span_id",
    "invocation_id",
    "agent_name",
    "event_type",
    "latency_ms",
    "token_usage",
)


def bind_log_context(**fields: Any) -> Token[dict[str, Any] | None]:
    """Bind contextual telemetry fields (invocation_id, agent_name, trace_id, etc.)."""
    current = dict(_LOG_CONTEXT_VAR.get() or {})
    for key, val in fields.items():
        if val is not None:
            current[key] = val
    return _LOG_CONTEXT_VAR.set(current)


def clear_log_context(token: Token[dict[str, Any] | None] | None = None) -> None:
    """Reset bound contextual telemetry fields."""
    if token is not None:
        _LOG_CONTEXT_VAR.reset(token)
    else:
        _LOG_CONTEXT_VAR.set(None)


def get_log_context() -> dict[str, Any]:
    """Return a shallow copy of the active log context."""
    return dict(_LOG_CONTEXT_VAR.get() or {})


def _active_otel_ids() -> tuple[str | None, str | None]:
    span = trace.get_current_span()
    if span is None:
        return None, None
    sc = span.get_span_context()
    if sc is None or not sc.is_valid:
        return None, None
    return f"{sc.trace_id:032x}", f"{sc.span_id:016x}"


class PIIRedactingFilter(logging.Filter):
    """Logging filter that scrubs LogRecord messages and extra fields before handlers see them."""

    def __init__(self, *, redactor: PIIRedactor | None = None) -> None:
        super().__init__()
        self.redactor = redactor or DEFAULT_REDACTOR

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered_msg = record.getMessage()
        except Exception:
            rendered_msg = str(record.msg)
        record.msg = self.redactor.redact_text(rendered_msg)
        record.args = ()

        if isinstance(record.exc_text, str):
            record.exc_text = self.redactor.redact_text(record.exc_text)

        for key in list(record.__dict__.keys()):
            if key in _STANDARD_RECORD_ATTRS:
                continue
            record.__dict__[key] = self.redactor.redact(record.__dict__[key])
        return True


class StructuredJsonFormatter(logging.Formatter):
    """Single-line JSON log formatter with mandatory zero-arg constructor compatibility."""

    def __init__(self, *, redactor: PIIRedactor | None = None) -> None:
        super().__init__()
        self.redactor = redactor or DEFAULT_REDACTOR

    def format(self, record: logging.LogRecord) -> str:
        ctx = get_log_context()
        otel_trace_id, otel_span_id = _active_otel_ids()

        try:
            raw_message = record.getMessage()
        except Exception:
            raw_message = str(record.msg)

        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": self.redactor.redact_text(raw_message),
            "trace_id": getattr(record, "trace_id", None) or ctx.get("trace_id") or otel_trace_id,
            "span_id": getattr(record, "span_id", None) or ctx.get("span_id") or otel_span_id,
            "invocation_id": getattr(record, "invocation_id", None) or ctx.get("invocation_id"),
            "agent_name": getattr(record, "agent_name", None) or ctx.get("agent_name"),
            "event_type": getattr(record, "event_type", None) or "log",
            "latency_ms": getattr(record, "latency_ms", None),
            "token_usage": self.redactor.redact(getattr(record, "token_usage", None)),
        }

        core_set = set(_CORE_EVENT_FIELDS)
        for key, value in record.__dict__.items():
            if key in _STANDARD_RECORD_ATTRS or key in core_set or key in payload:
                continue
            payload[key] = self.redactor.redact(value)

        if record.exc_info:
            payload["exc_info"] = self.redactor.redact_text(self.formatException(record.exc_info))
        elif record.exc_text:
            payload["exc_info"] = self.redactor.redact_text(record.exc_text)

        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)
        return line.replace("\r", "\\r").replace("\n", "\\n")


def _ensure_pii_filter(logger: logging.Logger, redactor: PIIRedactor | None = None) -> None:
    if not any(isinstance(flt, PIIRedactingFilter) for flt in logger.filters):
        logger.addFilter(PIIRedactingFilter(redactor=redactor))


def configure_agentops_logging(
    log_file: Path | str | None = None,
    level: int = logging.INFO,
    *,
    redactor: PIIRedactor | None = None,
    attach_stream_handler: bool = False,
) -> logging.Logger:
    """Configure the root 'latam_podcast' logger with PII filtering and JSONL/stream output."""
    pkg_logger = logging.getLogger("latam_podcast")
    pkg_logger.setLevel(level)
    _ensure_pii_filter(pkg_logger, redactor=redactor)

    formatter = StructuredJsonFormatter(redactor=redactor)

    if log_file is not None:
        resolved_path = Path(log_file).resolve()
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        already_attached = any(
            isinstance(h, logging.FileHandler)
            and Path(getattr(h, "baseFilename", "")).resolve() == resolved_path
            for h in pkg_logger.handlers
        )
        if not already_attached:
            file_handler = logging.FileHandler(resolved_path, encoding="utf-8")
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            pkg_logger.addHandler(file_handler)

    if attach_stream_handler:
        has_stream = any(
            isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
            for h in pkg_logger.handlers
        )
        if not has_stream:
            stream_handler = logging.StreamHandler(sys.stderr)
            stream_handler.setLevel(level)
            stream_handler.setFormatter(formatter)
            pkg_logger.addHandler(stream_handler)

    return pkg_logger


def get_agentops_logger(name: str = "latam_podcast.agentops") -> logging.Logger:
    """Return a child logger under 'latam_podcast' with PIIRedactingFilter active."""
    pkg_logger = logging.getLogger("latam_podcast")
    _ensure_pii_filter(pkg_logger)

    qualified_name = (
        name
        if name == "latam_podcast" or name.startswith("latam_podcast.")
        else (f"latam_podcast.{name}")
    )
    logger = logging.getLogger(qualified_name)
    logger.propagate = True
    if logger.level == logging.NOTSET and pkg_logger.level == logging.NOTSET:
        pkg_logger.setLevel(logging.INFO)
    return logger


def log_agentops_event(
    logger: logging.Logger,
    *,
    event_type: str,
    message: str,
    level: int = logging.INFO,
    agent_name: str | None = None,
    invocation_id: str | None = None,
    trace_id: str | None = None,
    span_id: str | None = None,
    latency_ms: float | None = None,
    token_usage: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
    redactor: PIIRedactor | None = None,
) -> None:
    """Emit a PII-redacted structured AgentOps log record correlated with OTel trace context."""
    active_redactor = redactor or DEFAULT_REDACTOR
    ctx = get_log_context()
    otel_trace_id, otel_span_id = _active_otel_ids()

    scrubbed_message = active_redactor.redact_text(message)
    record_extra: dict[str, Any] = {
        "event_type": event_type,
        "trace_id": trace_id or ctx.get("trace_id") or otel_trace_id,
        "span_id": span_id or ctx.get("span_id") or otel_span_id,
        "invocation_id": invocation_id or ctx.get("invocation_id"),
        "agent_name": agent_name or ctx.get("agent_name"),
        "latency_ms": latency_ms,
        "token_usage": active_redactor.redact(token_usage),
    }

    if extra:
        for key, value in extra.items():
            if key in _STANDARD_RECORD_ATTRS or key in record_extra:
                continue
            record_extra[key] = active_redactor.redact(value)

    logger.log(level, scrubbed_message, extra=record_extra)


__all__ = [
    "PIIRedactingFilter",
    "StructuredJsonFormatter",
    "bind_log_context",
    "clear_log_context",
    "configure_agentops_logging",
    "get_agentops_logger",
    "get_log_context",
    "log_agentops_event",
]
