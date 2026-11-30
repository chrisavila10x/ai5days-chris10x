"""Observability package: PII redaction, structured JSON logging, and OTel tracing."""

from latam_podcast.observability.logging_json import (
    PIIRedactingFilter,
    StructuredJsonFormatter,
    bind_log_context,
    clear_log_context,
    configure_agentops_logging,
    get_agentops_logger,
    get_log_context,
    log_agentops_event,
)
from latam_podcast.observability.pii_redactor import (
    DEFAULT_REDACTOR,
    DEFAULT_SENSITIVE_KEYS,
    PIIRedactor,
    redact_pii,
)
from latam_podcast.observability.tracing import (
    JsonlSpanExporter,
    configure_tracing,
    format_trace_ids,
    get_tracer,
    scrub_span_attributes,
)

__all__ = [
    "DEFAULT_REDACTOR",
    "DEFAULT_SENSITIVE_KEYS",
    "PIIRedactor",
    "redact_pii",
    "PIIRedactingFilter",
    "StructuredJsonFormatter",
    "bind_log_context",
    "clear_log_context",
    "configure_agentops_logging",
    "get_agentops_logger",
    "get_log_context",
    "log_agentops_event",
    "JsonlSpanExporter",
    "configure_tracing",
    "format_trace_ids",
    "get_tracer",
    "scrub_span_attributes",
]
