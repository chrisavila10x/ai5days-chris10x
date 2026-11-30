"""OpenTelemetry distributed tracing with offline JSONL export and OTLP support (Rubric 4.3)."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

from latam_podcast.config import PodcastSettings
from latam_podcast.observability.logging_json import get_agentops_logger, log_agentops_event
from latam_podcast.observability.pii_redactor import DEFAULT_REDACTOR, PIIRedactor

_TRACING_LOCK = threading.Lock()
_MANAGED_EXPORTER: JsonlSpanExporter | None = None
_MANAGED_OTLP_ENDPOINT: str | None = None


def format_trace_ids(span: trace.Span | None = None) -> tuple[str | None, str | None]:
    """Return 32-char trace_id hex and 16-char span_id hex for the given or current span."""
    target = span or trace.get_current_span()
    if target is None:
        return None, None
    sc = target.get_span_context()
    if sc is None or not sc.is_valid:
        return None, None
    return f"{sc.trace_id:032x}", f"{sc.span_id:016x}"


def scrub_span_attributes(
    attrs: Mapping[str, Any] | None,
    *,
    redactor: PIIRedactor | None = None,
) -> dict[str, str | int | float | bool]:
    """Redact PII/secrets and coerce values to OTel-supported primitive attribute types."""
    if not attrs:
        return {}
    active_redactor = redactor or DEFAULT_REDACTOR
    redacted = active_redactor.redact(dict(attrs))
    cleaned: dict[str, str | int | float | bool] = {}
    for key, value in redacted.items():
        if value is None:
            continue
        if isinstance(value, (bool, int, float, str)):
            cleaned[str(key)] = value
        else:
            cleaned[str(key)] = json.dumps(value, ensure_ascii=False, default=str)
    return cleaned


class JsonlSpanExporter(SpanExporter):
    """Thread-safe OpenTelemetry SpanExporter writing PII-scrubbed spans as JSONL."""

    def __init__(
        self,
        output_path: Path | str,
        *,
        redactor: PIIRedactor | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._output_path = Path(output_path)
        self._redactor = redactor or DEFAULT_REDACTOR

    @property
    def output_path(self) -> Path:
        with self._lock:
            return self._output_path

    def set_output_path(self, output_path: Path | str) -> None:
        """Update the destination JSONL path safely across test runs."""
        with self._lock:
            self._output_path = Path(output_path)

    def _serialize_span(self, span: ReadableSpan) -> dict[str, Any]:
        sc = span.context
        trace_id = f"{sc.trace_id:032x}" if sc is not None else None
        span_id = f"{sc.span_id:016x}" if sc is not None else None
        parent_span_id = f"{span.parent.span_id:016x}" if span.parent is not None else None

        start_ns = span.start_time
        end_ns = span.end_time
        duration_ms: float | None = None
        if start_ns is not None and end_ns is not None:
            duration_ms = round((end_ns - start_ns) / 1_000_000.0, 3)

        events_payload = [
            {
                "name": ev.name,
                "timestamp_ns": ev.timestamp,
                "attributes": self._redactor.redact(dict(ev.attributes or {})),
            }
            for ev in (span.events or ())
        ]

        resource_attrs: dict[str, Any] = {}
        if span.resource is not None and span.resource.attributes is not None:
            resource_attrs = self._redactor.redact(dict(span.resource.attributes))

        return {
            "name": span.name,
            "trace_id": trace_id,
            "span_id": span_id,
            "parent_span_id": parent_span_id,
            "start_time_ns": start_ns,
            "end_time_ns": end_ns,
            "duration_ms": duration_ms,
            "status_code": span.status.status_code.name if span.status else "UNSET",
            "status_description": (
                self._redactor.redact_text(span.status.description)
                if span.status and span.status.description
                else None
            ),
            "attributes": self._redactor.redact(dict(span.attributes or {})),
            "events": events_payload,
            "resource": resource_attrs,
        }

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if not spans:
            return SpanExportResult.SUCCESS
        try:
            lines = [
                json.dumps(self._serialize_span(span), ensure_ascii=False, default=str)
                for span in spans
            ]
            with self._lock:
                self._output_path.parent.mkdir(parents=True, exist_ok=True)
                with self._output_path.open("a", encoding="utf-8") as handle:
                    for line in lines:
                        handle.write(line.replace("\n", "\\n") + "\n")
            return SpanExportResult.SUCCESS
        except OSError:
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def _try_attach_otlp_exporter(provider: TracerProvider, endpoint: str) -> None:
    global _MANAGED_OTLP_ENDPOINT
    if _MANAGED_OTLP_ENDPOINT == endpoint:
        return
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    except ImportError:
        logger = get_agentops_logger("latam_podcast.tracing")
        log_agentops_event(
            logger,
            event_type="tracing_otlp_unavailable",
            message=(
                "OTLP endpoint configured, but opentelemetry-exporter-otlp is not installed; "
                "continuing with local JsonlSpanExporter."
            ),
            extra={"otlp_endpoint": endpoint},
        )
        _MANAGED_OTLP_ENDPOINT = endpoint
        return

    otlp_exporter = OTLPSpanExporter(endpoint=endpoint)
    provider.add_span_processor(SimpleSpanProcessor(otlp_exporter))
    _MANAGED_OTLP_ENDPOINT = endpoint


def configure_tracing(
    settings: PodcastSettings | None = None,
    *,
    service_name: str | None = None,
    jsonl_path: Path | str | None = None,
    otlp_endpoint: str | None = None,
    redactor: PIIRedactor | None = None,
) -> TracerProvider:
    """Configure or update the process-wide OpenTelemetry TracerProvider with JsonlSpanExporter."""
    global _MANAGED_EXPORTER

    resolved_service = service_name or (
        settings.otel_service_name if settings is not None else "latam-ai-podcast-adk"
    )
    if jsonl_path is not None:
        resolved_jsonl = Path(jsonl_path)
    elif settings is not None:
        resolved_jsonl = settings.db_path.parent / "agentops_traces.jsonl"
    else:
        resolved_jsonl = Path(".local/agentops_traces.jsonl")

    resolved_otlp = (
        otlp_endpoint
        if otlp_endpoint is not None
        else (settings.otel_exporter_otlp_endpoint if settings is not None else None)
    )

    with _TRACING_LOCK:
        current_provider = trace.get_tracer_provider()
        if isinstance(current_provider, TracerProvider):
            provider = current_provider
            if _MANAGED_EXPORTER is None:
                _MANAGED_EXPORTER = JsonlSpanExporter(resolved_jsonl, redactor=redactor)
                provider.add_span_processor(SimpleSpanProcessor(_MANAGED_EXPORTER))
            else:
                _MANAGED_EXPORTER.set_output_path(resolved_jsonl)
        else:
            provider = TracerProvider(resource=Resource.create({"service.name": resolved_service}))
            _MANAGED_EXPORTER = JsonlSpanExporter(resolved_jsonl, redactor=redactor)
            provider.add_span_processor(SimpleSpanProcessor(_MANAGED_EXPORTER))
            trace.set_tracer_provider(provider)

        if resolved_otlp:
            _try_attach_otlp_exporter(provider, resolved_otlp)

        return provider


def get_tracer(name: str = "latam_podcast") -> trace.Tracer:
    """Return an OpenTelemetry Tracer bound to the active TracerProvider."""
    return trace.get_tracer(name)


__all__ = [
    "JsonlSpanExporter",
    "configure_tracing",
    "format_trace_ids",
    "get_tracer",
    "scrub_span_attributes",
]
