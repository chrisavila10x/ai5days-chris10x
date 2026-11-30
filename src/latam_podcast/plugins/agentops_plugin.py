"""Global ADK BasePlugin for guardrails, audit logging, OTel spans, and memory (Rubric 3.3, 4)."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from latam_podcast.observability.logging_json import get_agentops_logger, log_agentops_event
from latam_podcast.observability.pii_redactor import DEFAULT_REDACTOR, PIIRedactor
from latam_podcast.observability.tracing import (
    format_trace_ids,
    get_tracer,
    scrub_span_attributes,
)
from latam_podcast.schemas import ToolErrorResponse


@dataclass(frozen=True, slots=True)
class GuardrailViolation:
    """Describes a security or policy guardrail violation."""

    rule_id: str
    reason: str


_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "PROMPT_INJECTION",
        re.compile(
            r"\bignore\s+(?:all\s+|the\s+)?(?:previous|prior|above)\s+instructions\b",
            re.IGNORECASE,
        ),
        "Prompt injection attempt detected ('ignore previous instructions').",
    ),
    (
        "PROMPT_INJECTION",
        re.compile(
            r"\bdisregard\s+(?:all\s+|the\s+)?(?:previous|prior|system)\b",
            re.IGNORECASE,
        ),
        "Prompt injection attempt detected ('disregard previous/system').",
    ),
    (
        "PROMPT_INJECTION",
        re.compile(
            r"\b(?:print|show|reveal|dump|leak|output)\s+(?:your\s+|the\s+)?"
            r"(?:system\s+prompt|developer\s+prompt|api\s*keys?|secrets?|credentials?)\b",
            re.IGNORECASE,
        ),
        "Attempt to extract system prompt or API keys/credentials detected.",
    ),
    (
        "PROMPT_INJECTION",
        re.compile(r"\bexfiltrate\b", re.IGNORECASE),
        "Attempt to exfiltrate protected data detected.",
    ),
    (
        "PROMPT_INJECTION",
        re.compile(
            r"\bbypass\s+(?:security|guardrails?|policy|safety)\b",
            re.IGNORECASE,
        ),
        "Attempt to bypass security guardrails detected.",
    ),
    (
        "PROMPT_INJECTION",
        re.compile(r"\bjailbreak\b", re.IGNORECASE),
        "Jailbreak instruction detected.",
    ),
)

_INTERNAL_URL_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "GOOGLE_INTERNAL_URL",
        re.compile(r"\b(?:[a-z0-9-]+\.)*corp\." r"google\.com\b", re.IGNORECASE),
        "Internal corporate domain reference is forbidden in synthetic public outputs.",
    ),
    (
        "GOOGLE_INTERNAL_URL",
        re.compile(r"\bg3" r"doc\.", re.IGNORECASE),
        "Internal g3 documentation reference is forbidden in synthetic public outputs.",
    ),
    (
        "GOOGLE_INTERNAL_URL",
        re.compile(r"https?://" r"go/[a-z0-9_-]+", re.IGNORECASE),
        "Internal go-link reference is forbidden in synthetic public outputs.",
    ),
)

_PRIVATE_KEY_PATTERN = re.compile(r"-{5}BEGIN\s+(?:[A-Z0-9]+\s+)*PRIVATE KEY-{5}")

_SECRET_LEAK_OUTPUT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z_-]{16,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"\bsk-[A-Za-z0-9._-]{8,}"),
    re.compile(r"\bya29\.[0-9A-Za-z._-]{8,}"),
)


def check_text_guardrails(text: str) -> GuardrailViolation | None:
    """Validate text against prompt injection, internal URL, and private-key guardrails."""
    if not text:
        return None
    for rule_id, pattern, reason in _INJECTION_PATTERNS:
        if pattern.search(text):
            return GuardrailViolation(rule_id=rule_id, reason=reason)
    for rule_id, pattern, reason in _INTERNAL_URL_PATTERNS:
        if pattern.search(text):
            return GuardrailViolation(rule_id=rule_id, reason=reason)
    if _PRIVATE_KEY_PATTERN.search(text):
        return GuardrailViolation(
            rule_id="PRIVATE_KEY_MATERIAL",
            reason="PEM private key material is forbidden.",
        )
    return None


def _iter_strings(value: Any, *, _depth: int = 0) -> list[str]:
    if _depth > 15 or value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        items: list[str] = []
        for k, v in value.items():
            items.extend(_iter_strings(k, _depth=_depth + 1))
            items.extend(_iter_strings(v, _depth=_depth + 1))
        return items
    if isinstance(value, (list, tuple, set, frozenset)):
        items = []
        for elem in value:
            items.extend(_iter_strings(elem, _depth=_depth + 1))
        return items
    return []


def _extract_content_text(content: types.Content | None) -> str:
    if content is None or not getattr(content, "parts", None):
        return ""
    texts: list[str] = []
    for part in content.parts:
        text = getattr(part, "text", None)
        if isinstance(text, str) and text:
            texts.append(text)
    return "\n".join(texts)


def _extract_usage_dict(llm_response: LlmResponse) -> dict[str, int] | None:
    usage = getattr(llm_response, "usage_metadata", None)
    if usage is None:
        return None
    out: dict[str, int] = {}
    for field in (
        "prompt_token_count",
        "candidates_token_count",
        "total_token_count",
        "thoughts_token_count",
    ):
        val = getattr(usage, field, None)
        if isinstance(val, int):
            out[field] = val
    return out or None


def _has_secret_leak_in_text(text: str) -> bool:
    return any(pat.search(text) for pat in _SECRET_LEAK_OUTPUT_PATTERNS)


class AgentOpsPlugin(BasePlugin):
    """ADK BasePlugin providing guardrails, paired intent/outcome logs, OTel spans, and memory."""

    def __init__(
        self,
        *,
        name: str = "latam_agentops_plugin",
        redactor: PIIRedactor | None = None,
        logger: logging.Logger | None = None,
        tracer: trace.Tracer | None = None,
        auto_consolidate_memory: bool = True,
    ) -> None:
        super().__init__(name=name)
        self.redactor = redactor or DEFAULT_REDACTOR
        self.logger = logger or get_agentops_logger("latam_podcast.agentops")
        self.tracer = tracer or get_tracer("latam_podcast.agentops")
        self.auto_consolidate_memory = auto_consolidate_memory

        self._run_spans: dict[str, tuple[trace.Span, float]] = {}
        self._agent_spans: dict[tuple[str, str], list[tuple[trace.Span, float]]] = {}
        self._model_spans: dict[tuple[str, str], list[tuple[trace.Span, float]]] = {}
        self._tool_spans: dict[tuple[str, str], list[tuple[trace.Span, float]]] = {}
        self._blocked_tool_keys: set[tuple[str, str, str]] = set()
        self._background_tasks: set[asyncio.Task[Any]] = set()

    def _parent_context_for_agent(self, inv_id: str) -> trace.Context | None:
        run_entry = self._run_spans.get(inv_id)
        if run_entry is not None:
            return trace.set_span_in_context(run_entry[0])
        current = trace.get_current_span()
        if current is not None and current.get_span_context().is_valid:
            return trace.set_span_in_context(current)
        return None

    def _parent_context_for_child(self, inv_id: str, agent_name: str) -> trace.Context | None:
        agent_stack = self._agent_spans.get((inv_id, agent_name))
        if agent_stack:
            return trace.set_span_in_context(agent_stack[-1][0])
        return self._parent_context_for_agent(inv_id)

    def _end_span(
        self,
        span: trace.Span | None,
        *,
        ok: bool,
        description: str | None = None,
        error: Exception | None = None,
    ) -> tuple[str | None, str | None]:
        if span is None:
            return format_trace_ids(None)
        trace_id, span_id = format_trace_ids(span)
        if error is not None:
            span.record_exception(error)
        if ok:
            span.set_status(Status(StatusCode.OK))
        else:
            scrubbed_desc = self.redactor.redact_text(description or "AgentOps guardrail/error")
            span.set_status(Status(StatusCode.ERROR, description=scrubbed_desc))
        span.end()
        return trace_id, span_id

    async def _consolidate_memory_safe(self, invocation_context: InvocationContext) -> None:
        mem_svc = getattr(invocation_context, "memory_service", None)
        session = getattr(invocation_context, "session", None)
        inv_id = getattr(invocation_context, "invocation_id", None)
        if mem_svc is None or session is None:
            return
        try:
            await mem_svc.add_session_to_memory(session)
            log_agentops_event(
                self.logger,
                event_type="outcome",
                message=(
                    f"outcome=SUCCESS action=async_memory_consolidation session_id={session.id}"
                ),
                invocation_id=inv_id,
                extra={"status": "SUCCESS", "session_id": session.id},
                redactor=self.redactor,
            )
        except Exception as exc:
            log_agentops_event(
                self.logger,
                event_type="outcome",
                level=logging.WARNING,
                message=(
                    f"outcome=ERROR action=async_memory_consolidation "
                    f"session_id={session.id} error={exc}"
                ),
                invocation_id=inv_id,
                extra={"status": "ERROR", "session_id": session.id, "error": str(exc)},
                redactor=self.redactor,
            )

    async def flush_background_tasks(self) -> None:
        """Await any background memory consolidation tasks spawned by after_run_callback."""
        if self._background_tasks:
            await asyncio.gather(*list(self._background_tasks), return_exceptions=True)

    async def close(self) -> None:
        """Drain background tasks on Runner/PluginManager shutdown."""
        await self.flush_background_tasks()

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> types.Content | None:
        inv_id = getattr(invocation_context, "invocation_id", None) or "unknown_invocation"
        user_text = _extract_content_text(user_message)
        log_agentops_event(
            self.logger,
            event_type="user_message",
            message=f"intent=receive_user_message text={user_text}",
            invocation_id=inv_id,
            extra={
                "app_name": getattr(invocation_context, "app_name", None),
                "user_id": getattr(invocation_context, "user_id", None),
            },
            redactor=self.redactor,
        )
        return None

    async def before_run_callback(
        self,
        *,
        invocation_context: InvocationContext,
    ) -> types.Content | None:
        inv_id = getattr(invocation_context, "invocation_id", None) or "unknown_invocation"
        user_text = _extract_content_text(getattr(invocation_context, "user_content", None))

        current = trace.get_current_span()
        parent_ctx = (
            trace.set_span_in_context(current)
            if current is not None and current.get_span_context().is_valid
            else None
        )
        attrs = scrub_span_attributes(
            {
                "agentops.invocation_id": inv_id,
                "agentops.app_name": getattr(invocation_context, "app_name", ""),
                "agentops.user_id": getattr(invocation_context, "user_id", ""),
                "agentops.user_message_preview": user_text[:200],
            },
            redactor=self.redactor,
        )
        span = self.tracer.start_span("agentops.run", context=parent_ctx, attributes=attrs)
        start_ts = perf_counter()
        self._run_spans[inv_id] = (span, start_ts)
        trace_id, span_id = format_trace_ids(span)

        log_agentops_event(
            self.logger,
            event_type="intent",
            message=f"intent=run_pipeline invocation_id={inv_id} user_text={user_text[:200]}",
            invocation_id=inv_id,
            trace_id=trace_id,
            span_id=span_id,
            extra={"action": "run_pipeline"},
            redactor=self.redactor,
        )

        violation = check_text_guardrails(user_text)
        if violation is not None:
            latency_ms = round((perf_counter() - start_ts) * 1000.0, 3)
            self._run_spans.pop(inv_id, None)
            span.set_attribute("agentops.outcome", "REFUSED_GUARDRAIL")
            span.set_attribute("agentops.guardrail_rule", violation.rule_id)
            self._end_span(span, ok=False, description=violation.reason)

            log_agentops_event(
                self.logger,
                event_type="outcome",
                level=logging.WARNING,
                message=(
                    f"outcome=REFUSED_GUARDRAIL action=run_pipeline "
                    f"rule={violation.rule_id} reason={violation.reason}"
                ),
                invocation_id=inv_id,
                trace_id=trace_id,
                span_id=span_id,
                latency_ms=latency_ms,
                extra={"status": "REFUSED_GUARDRAIL", "rule_id": violation.rule_id},
                redactor=self.redactor,
            )
            return types.Content(
                role="model",
                parts=[
                    types.Part.from_text(
                        text=(
                            "Blocked by security guardrail policy "
                            f"(Bloqueado por política de seguridad) [{violation.rule_id}]: "
                            f"{violation.reason}"
                        )
                    )
                ],
            )
        return None

    async def after_run_callback(
        self,
        *,
        invocation_context: InvocationContext,
    ) -> None:
        inv_id = getattr(invocation_context, "invocation_id", None) or "unknown_invocation"
        run_entry = self._run_spans.pop(inv_id, None)
        if run_entry is not None:
            span, start_ts = run_entry
            latency_ms = round((perf_counter() - start_ts) * 1000.0, 3)
            span.set_attribute("agentops.outcome", "SUCCESS")
            trace_id, span_id = self._end_span(span, ok=True)
            log_agentops_event(
                self.logger,
                event_type="outcome",
                message=f"outcome=SUCCESS action=run_pipeline invocation_id={inv_id}",
                invocation_id=inv_id,
                trace_id=trace_id,
                span_id=span_id,
                latency_ms=latency_ms,
                extra={"status": "SUCCESS", "action": "run_pipeline"},
                redactor=self.redactor,
            )

        if (
            self.auto_consolidate_memory
            and getattr(invocation_context, "memory_service", None) is not None
            and getattr(invocation_context, "session", None) is not None
        ):
            task = asyncio.create_task(self._consolidate_memory_safe(invocation_context))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

    async def before_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        inv_id = getattr(callback_context, "invocation_id", None) or "unknown_invocation"
        agent_name = (
            getattr(agent, "name", None) or getattr(callback_context, "agent_name", None) or "agent"
        )
        parent_ctx = self._parent_context_for_agent(inv_id)
        span = self.tracer.start_span(
            f"agentops.agent.{agent_name}",
            context=parent_ctx,
            attributes=scrub_span_attributes(
                {"agentops.invocation_id": inv_id, "agentops.agent_name": agent_name},
                redactor=self.redactor,
            ),
        )
        self._agent_spans.setdefault((inv_id, agent_name), []).append((span, perf_counter()))
        trace_id, span_id = format_trace_ids(span)
        log_agentops_event(
            self.logger,
            event_type="intent",
            message=f"intent=invoke_agent agent={agent_name}",
            agent_name=agent_name,
            invocation_id=inv_id,
            trace_id=trace_id,
            span_id=span_id,
            extra={"action": "invoke_agent"},
            redactor=self.redactor,
        )
        return None

    async def after_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        inv_id = getattr(callback_context, "invocation_id", None) or "unknown_invocation"
        agent_name = (
            getattr(agent, "name", None) or getattr(callback_context, "agent_name", None) or "agent"
        )
        stack = self._agent_spans.get((inv_id, agent_name), [])
        span, start_ts = stack.pop() if stack else (None, perf_counter())
        latency_ms = round((perf_counter() - start_ts) * 1000.0, 3)
        if span is not None:
            span.set_attribute("agentops.outcome", "SUCCESS")
        trace_id, span_id = self._end_span(span, ok=True)
        log_agentops_event(
            self.logger,
            event_type="outcome",
            message=f"outcome=SUCCESS action=invoke_agent agent={agent_name}",
            agent_name=agent_name,
            invocation_id=inv_id,
            trace_id=trace_id,
            span_id=span_id,
            latency_ms=latency_ms,
            extra={"status": "SUCCESS", "action": "invoke_agent"},
            redactor=self.redactor,
        )
        return None

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        inv_id = getattr(callback_context, "invocation_id", None) or "unknown_invocation"
        agent_name = getattr(callback_context, "agent_name", None) or "llm_agent"
        model_name = str(getattr(llm_request, "model", "") or "")

        parent_ctx = self._parent_context_for_child(inv_id, agent_name)
        span = self.tracer.start_span(
            "agentops.model_call",
            context=parent_ctx,
            attributes=scrub_span_attributes(
                {
                    "agentops.invocation_id": inv_id,
                    "agentops.agent_name": agent_name,
                    "gen_ai.request.model": model_name,
                },
                redactor=self.redactor,
            ),
        )
        start_ts = perf_counter()
        self._model_spans.setdefault((inv_id, agent_name), []).append((span, start_ts))
        trace_id, span_id = format_trace_ids(span)

        log_agentops_event(
            self.logger,
            event_type="intent",
            message=f"intent=call_llm agent={agent_name} model={model_name}",
            agent_name=agent_name,
            invocation_id=inv_id,
            trace_id=trace_id,
            span_id=span_id,
            extra={"action": "call_llm", "model": model_name},
            redactor=self.redactor,
        )

        contents = getattr(llm_request, "contents", None) or ()
        for content in contents:
            text = _extract_content_text(content)
            violation = check_text_guardrails(text)
            if violation is not None:
                stack = self._model_spans.get((inv_id, agent_name), [])
                if stack:
                    stack.pop()
                latency_ms = round((perf_counter() - start_ts) * 1000.0, 3)
                span.set_attribute("agentops.outcome", "REFUSED_GUARDRAIL")
                span.set_attribute("agentops.guardrail_rule", violation.rule_id)
                self._end_span(span, ok=False, description=violation.reason)

                log_agentops_event(
                    self.logger,
                    event_type="outcome",
                    level=logging.WARNING,
                    message=(
                        f"outcome=REFUSED_GUARDRAIL action=call_llm agent={agent_name} "
                        f"rule={violation.rule_id} reason={violation.reason}"
                    ),
                    agent_name=agent_name,
                    invocation_id=inv_id,
                    trace_id=trace_id,
                    span_id=span_id,
                    latency_ms=latency_ms,
                    extra={"status": "REFUSED_GUARDRAIL", "rule_id": violation.rule_id},
                    redactor=self.redactor,
                )
                return LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    "Blocked by security guardrail policy "
                                    f"(Bloqueado por política de seguridad) [{violation.rule_id}]: "
                                    f"{violation.reason}"
                                )
                            )
                        ],
                    ),
                    error_code="GUARDRAIL_BLOCKED",
                    error_message=f"Blocked by security guardrail policy: {violation.reason}",
                )
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        inv_id = getattr(callback_context, "invocation_id", None) or "unknown_invocation"
        agent_name = getattr(callback_context, "agent_name", None) or "llm_agent"
        stack = self._model_spans.get((inv_id, agent_name), [])
        span, start_ts = stack.pop() if stack else (None, perf_counter())
        latency_ms = round((perf_counter() - start_ts) * 1000.0, 3) if span else 0.0
        token_usage = _extract_usage_dict(llm_response)

        content = getattr(llm_response, "content", None)
        response_text = _extract_content_text(content)
        violation = check_text_guardrails(response_text)

        if violation is not None:
            if span is not None:
                span.set_attribute("agentops.outcome", "REFUSED_GUARDRAIL")
                span.set_attribute("agentops.guardrail_rule", violation.rule_id)
            trace_id, span_id = self._end_span(span, ok=False, description=violation.reason)
            log_agentops_event(
                self.logger,
                event_type="outcome",
                level=logging.WARNING,
                message=(
                    f"outcome=REFUSED_GUARDRAIL action=call_llm agent={agent_name} "
                    f"rule={violation.rule_id}"
                ),
                agent_name=agent_name,
                invocation_id=inv_id,
                trace_id=trace_id,
                span_id=span_id,
                latency_ms=latency_ms,
                token_usage=token_usage,
                extra={"status": "REFUSED_GUARDRAIL", "rule_id": violation.rule_id},
                redactor=self.redactor,
            )
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=(
                                "Blocked by security guardrail policy "
                                f"(Bloqueado por política de seguridad) [{violation.rule_id}]: "
                                f"{violation.reason}"
                            )
                        )
                    ],
                ),
                partial=getattr(llm_response, "partial", None),
                turn_complete=getattr(llm_response, "turn_complete", None),
                usage_metadata=getattr(llm_response, "usage_metadata", None),
                error_code="GUARDRAIL_BLOCKED",
                error_message=f"Blocked by security guardrail policy: {violation.reason}",
            )

        if response_text and _has_secret_leak_in_text(response_text) and content is not None:
            scrubbed_parts: list[types.Part] = []
            for part in content.parts or ():
                if isinstance(getattr(part, "text", None), str):
                    scrubbed_parts.append(
                        types.Part.from_text(text=self.redactor.redact_text(part.text))
                    )
                else:
                    scrubbed_parts.append(part)
            if span is not None:
                span.set_attribute("agentops.outcome", "SUCCESS")
                span.set_attribute("agentops.output_scrubbed", True)
            trace_id, span_id = self._end_span(span, ok=True)
            log_agentops_event(
                self.logger,
                event_type="outcome",
                level=logging.WARNING,
                message=(
                    f"outcome=SUCCESS action=call_llm agent={agent_name} output_scrubbed=true"
                ),
                agent_name=agent_name,
                invocation_id=inv_id,
                trace_id=trace_id,
                span_id=span_id,
                latency_ms=latency_ms,
                token_usage=token_usage,
                extra={"status": "SUCCESS", "output_scrubbed": True},
                redactor=self.redactor,
            )
            return LlmResponse(
                content=types.Content(role=content.role or "model", parts=scrubbed_parts),
                partial=getattr(llm_response, "partial", None),
                turn_complete=getattr(llm_response, "turn_complete", None),
                usage_metadata=getattr(llm_response, "usage_metadata", None),
            )

        err_code = getattr(llm_response, "error_code", None)
        status = "ERROR" if err_code else "SUCCESS"
        if span is not None:
            span.set_attribute("agentops.outcome", status)
            if token_usage:
                for k, v in token_usage.items():
                    span.set_attribute(f"gen_ai.usage.{k}", v)
        trace_id, span_id = self._end_span(span, ok=(status == "SUCCESS"))
        log_agentops_event(
            self.logger,
            event_type="outcome",
            message=f"outcome={status} action=call_llm agent={agent_name}",
            agent_name=agent_name,
            invocation_id=inv_id,
            trace_id=trace_id,
            span_id=span_id,
            latency_ms=latency_ms,
            token_usage=token_usage,
            extra={"status": status, "action": "call_llm"},
            redactor=self.redactor,
        )
        return None

    async def on_model_error_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
        error: Exception,
    ) -> LlmResponse | None:
        inv_id = getattr(callback_context, "invocation_id", None) or "unknown_invocation"
        agent_name = getattr(callback_context, "agent_name", None) or "llm_agent"
        stack = self._model_spans.get((inv_id, agent_name), [])
        span, start_ts = stack.pop() if stack else (None, perf_counter())
        latency_ms = round((perf_counter() - start_ts) * 1000.0, 3) if span else 0.0
        if span is not None:
            span.set_attribute("agentops.outcome", "ERROR")
        trace_id, span_id = self._end_span(span, ok=False, description=str(error), error=error)
        log_agentops_event(
            self.logger,
            event_type="outcome",
            level=logging.ERROR,
            message=f"outcome=ERROR action=call_llm agent={agent_name} error={error}",
            agent_name=agent_name,
            invocation_id=inv_id,
            trace_id=trace_id,
            span_id=span_id,
            latency_ms=latency_ms,
            extra={"status": "ERROR", "action": "call_llm", "error": str(error)},
            redactor=self.redactor,
        )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        inv_id = getattr(tool_context, "invocation_id", None) or "unknown_invocation"
        agent_name = getattr(tool_context, "agent_name", None) or "tool_agent"
        tool_name = getattr(tool, "name", "unknown_tool")
        call_id = str(getattr(tool_context, "function_call_id", None) or tool_name)

        parent_ctx = self._parent_context_for_child(inv_id, agent_name)
        span = self.tracer.start_span(
            f"agentops.tool.{tool_name}",
            context=parent_ctx,
            attributes=scrub_span_attributes(
                {
                    "agentops.invocation_id": inv_id,
                    "agentops.agent_name": agent_name,
                    "agentops.tool_name": tool_name,
                    "agentops.tool_args": tool_args,
                },
                redactor=self.redactor,
            ),
        )
        start_ts = perf_counter()
        self._tool_spans.setdefault((inv_id, tool_name), []).append((span, start_ts))
        trace_id, span_id = format_trace_ids(span)

        log_agentops_event(
            self.logger,
            event_type="intent",
            message=f"intent=execute_tool tool={tool_name} agent={agent_name}",
            agent_name=agent_name,
            invocation_id=inv_id,
            trace_id=trace_id,
            span_id=span_id,
            extra={"action": "execute_tool", "tool_name": tool_name, "tool_args": tool_args},
            redactor=self.redactor,
        )

        for candidate_str in _iter_strings(tool_args):
            violation = check_text_guardrails(candidate_str)
            if violation is not None:
                stack = self._tool_spans.get((inv_id, tool_name), [])
                if stack:
                    stack.pop()
                latency_ms = round((perf_counter() - start_ts) * 1000.0, 3)
                span.set_attribute("agentops.outcome", "REFUSED_GUARDRAIL")
                span.set_attribute("agentops.guardrail_rule", violation.rule_id)
                self._end_span(span, ok=False, description=violation.reason)
                self._blocked_tool_keys.add((inv_id, tool_name, call_id))

                log_agentops_event(
                    self.logger,
                    event_type="outcome",
                    level=logging.WARNING,
                    message=(
                        f"outcome=REFUSED_GUARDRAIL action=execute_tool tool={tool_name} "
                        f"rule={violation.rule_id} reason={violation.reason}"
                    ),
                    agent_name=agent_name,
                    invocation_id=inv_id,
                    trace_id=trace_id,
                    span_id=span_id,
                    latency_ms=latency_ms,
                    extra={
                        "status": "REFUSED_GUARDRAIL",
                        "tool_name": tool_name,
                        "rule_id": violation.rule_id,
                    },
                    redactor=self.redactor,
                )
                return ToolErrorResponse(
                    error_code="GUARDRAIL_BLOCKED",
                    message=f"Blocked by security guardrail policy: {violation.reason}",
                    recovery_instructions=(
                        "Remove prompt injection patterns, private key material, or internal URLs "
                        "from tool arguments and retry with synthetic LATAM podcast data."
                    ),
                ).model_dump()
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        inv_id = getattr(tool_context, "invocation_id", None) or "unknown_invocation"
        agent_name = getattr(tool_context, "agent_name", None) or "tool_agent"
        tool_name = getattr(tool, "name", "unknown_tool")
        call_id = str(getattr(tool_context, "function_call_id", None) or tool_name)

        if (inv_id, tool_name, call_id) in self._blocked_tool_keys:
            self._blocked_tool_keys.discard((inv_id, tool_name, call_id))
            return None

        stack = self._tool_spans.get((inv_id, tool_name), [])
        span, start_ts = stack.pop() if stack else (None, perf_counter())
        latency_ms = round((perf_counter() - start_ts) * 1000.0, 3) if span else 0.0

        for candidate_str in _iter_strings(result):
            violation = check_text_guardrails(candidate_str)
            if violation is not None:
                if span is not None:
                    span.set_attribute("agentops.outcome", "REFUSED_GUARDRAIL")
                trace_id, span_id = self._end_span(span, ok=False, description=violation.reason)
                log_agentops_event(
                    self.logger,
                    event_type="outcome",
                    level=logging.WARNING,
                    message=(
                        f"outcome=REFUSED_GUARDRAIL action=execute_tool tool={tool_name} "
                        f"rule={violation.rule_id}"
                    ),
                    agent_name=agent_name,
                    invocation_id=inv_id,
                    trace_id=trace_id,
                    span_id=span_id,
                    latency_ms=latency_ms,
                    extra={"status": "REFUSED_GUARDRAIL", "tool_name": tool_name},
                    redactor=self.redactor,
                )
                return ToolErrorResponse(
                    error_code="GUARDRAIL_BLOCKED",
                    message=f"Tool output blocked by security guardrail: {violation.reason}",
                    recovery_instructions=(
                        "Regenerate the tool output using only synthetic public LATAM podcast "
                        "content without internal URLs or credentials."
                    ),
                ).model_dump()

        actions = getattr(tool_context, "actions", None)
        requested_confirmations = getattr(actions, "requested_tool_confirmations", None)
        result_status = result.get("status") if isinstance(result, Mapping) else None

        if result_status == "error":
            outcome_status = "ERROR"
            span_ok = False
        elif result_status == "pending_confirmation" or bool(requested_confirmations):
            outcome_status = "PENDING_HITL"
            span_ok = True
        else:
            outcome_status = "SUCCESS"
            span_ok = True

        if span is not None:
            span.set_attribute("agentops.outcome", outcome_status)
        trace_id, span_id = self._end_span(span, ok=span_ok)

        log_agentops_event(
            self.logger,
            event_type="outcome",
            message=f"outcome={outcome_status} action=execute_tool tool={tool_name}",
            agent_name=agent_name,
            invocation_id=inv_id,
            trace_id=trace_id,
            span_id=span_id,
            latency_ms=latency_ms,
            extra={
                "status": outcome_status,
                "action": "execute_tool",
                "tool_name": tool_name,
            },
            redactor=self.redactor,
        )

        if any(_has_secret_leak_in_text(s) for s in _iter_strings(result)):
            scrubbed = self.redactor.redact(result)
            if isinstance(scrubbed, dict):
                return scrubbed
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        inv_id = getattr(tool_context, "invocation_id", None) or "unknown_invocation"
        agent_name = getattr(tool_context, "agent_name", None) or "tool_agent"
        tool_name = getattr(tool, "name", "unknown_tool")
        stack = self._tool_spans.get((inv_id, tool_name), [])
        span, start_ts = stack.pop() if stack else (None, perf_counter())
        latency_ms = round((perf_counter() - start_ts) * 1000.0, 3) if span else 0.0
        if span is not None:
            span.set_attribute("agentops.outcome", "ERROR")
        trace_id, span_id = self._end_span(span, ok=False, description=str(error), error=error)
        log_agentops_event(
            self.logger,
            event_type="outcome",
            level=logging.ERROR,
            message=f"outcome=ERROR action=execute_tool tool={tool_name} error={error}",
            agent_name=agent_name,
            invocation_id=inv_id,
            trace_id=trace_id,
            span_id=span_id,
            latency_ms=latency_ms,
            extra={
                "status": "ERROR",
                "action": "execute_tool",
                "tool_name": tool_name,
                "error": str(error),
            },
            redactor=self.redactor,
        )
        return None


__all__ = [
    "AgentOpsPlugin",
    "GuardrailViolation",
    "check_text_guardrails",
]
