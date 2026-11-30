"""Human-in-the-Loop (HITL) confirmation helpers using ADK ResumabilityConfig (Rubric 3.4)."""

from __future__ import annotations

from typing import Any, Literal

from google.adk.apps.app import ResumabilityConfig
from google.adk.tools.tool_context import ToolContext
from pydantic import BaseModel, ConfigDict, Field

from latam_podcast.observability.pii_redactor import DEFAULT_REDACTOR, PIIRedactor
from latam_podcast.schemas import ToolErrorResponse, ToolSuccessResponse


class ConfirmationDecision(BaseModel):
    """Structured outcome of an HITL confirmation check."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    approved: bool = Field(..., description="Whether the high-stakes action may proceed.")
    status: Literal["approved", "pending_confirmation", "rejected"] = Field(
        ...,
        description="Current HITL confirmation state.",
    )
    reason: str = Field(..., description="Human-readable rationale for the decision.")
    payload: dict[str, Any] = Field(
        default_factory=dict,
        description="Sanitized confirmation metadata payload.",
    )
    response_dict: dict[str, Any] | None = Field(
        default=None,
        description="Structured tool response dict to return immediately if not approved.",
    )


def create_resumability_config(*, is_resumable: bool = True) -> ResumabilityConfig:
    """Create ADK ResumabilityConfig enabling pause-and-resume for HITL confirmations."""
    return ResumabilityConfig(is_resumable=is_resumable)


def require_or_request_confirmation(
    tool_context: ToolContext | None,
    *,
    action_name: str,
    hint: str,
    payload: dict[str, Any] | None = None,
    auto_approve: bool = False,
    redactor: PIIRedactor | None = None,
) -> ConfirmationDecision:
    """Enforce HITL confirmation via ToolContext.request_confirmation or auto_approve mode."""
    active_redactor = redactor or DEFAULT_REDACTOR
    scrubbed_hint = active_redactor.redact_text(hint)
    raw_payload = dict(payload or {})
    scrubbed_payload = active_redactor.redact(raw_payload)
    if not isinstance(scrubbed_payload, dict):
        scrubbed_payload = {"value": scrubbed_payload}

    if auto_approve:
        return ConfirmationDecision(
            approved=True,
            status="approved",
            reason="Auto-approved via PodcastSettings (auto_approve_hitl=True).",
            payload={"auto_approved": True, **scrubbed_payload},
            response_dict=None,
        )

    if tool_context is None:
        err = ToolErrorResponse(
            error_code="MISSING_TOOL_CONTEXT",
            message=f"Cannot request human confirmation for '{action_name}' without ToolContext.",
            recovery_instructions=(
                "Invoke this tool inside an ADK Runner configured with "
                "ResumabilityConfig(is_resumable=True), or enable auto_approve_hitl=True "
                "for automated non-interactive runs."
            ),
        )
        return ConfirmationDecision(
            approved=False,
            status="rejected",
            reason="Missing ToolContext for interactive HITL confirmation.",
            payload=scrubbed_payload,
            response_dict=err.model_dump(),
        )

    confirmation = getattr(tool_context, "tool_confirmation", None)
    if confirmation is None:
        tool_context.request_confirmation(hint=scrubbed_hint, payload=scrubbed_payload)
        pending = ToolSuccessResponse(
            status="pending_confirmation",
            tool_name=action_name,
            summary=f"Human confirmation requested before '{action_name}': {scrubbed_hint}",
            artifact_paths=[],
            state_key=None,
            metadata_items=[f"action={action_name}", "hitl=pending_confirmation"],
        )
        return ConfirmationDecision(
            approved=False,
            status="pending_confirmation",
            reason=scrubbed_hint,
            payload=scrubbed_payload,
            response_dict=pending.model_dump(),
        )

    conf_payload = getattr(confirmation, "payload", None)
    scrubbed_conf_payload = active_redactor.redact(
        dict(conf_payload) if isinstance(conf_payload, dict) else {"value": conf_payload}
    )
    if not isinstance(scrubbed_conf_payload, dict):
        scrubbed_conf_payload = {"value": scrubbed_conf_payload}

    if bool(getattr(confirmation, "confirmed", False)):
        return ConfirmationDecision(
            approved=True,
            status="approved",
            reason="Approved by human reviewer.",
            payload=scrubbed_conf_payload,
            response_dict=None,
        )

    rejected = ToolErrorResponse(
        error_code="HITL_REJECTED",
        message=f"Human reviewer rejected '{action_name}'.",
        recovery_instructions=(
            "Review the feedback in the confirmation payload and revise the podcast outputs "
            "before requesting publication confirmation again."
        ),
    )
    return ConfirmationDecision(
        approved=False,
        status="rejected",
        reason="Rejected by human reviewer.",
        payload=scrubbed_conf_payload,
        response_dict=rejected.model_dump(),
    )


__all__ = [
    "ConfirmationDecision",
    "create_resumability_config",
    "require_or_request_confirmation",
]
