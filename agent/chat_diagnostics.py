"""Request-local, content-free diagnostics for authenticated chat execution."""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass, field
import logging
import re
from uuid import uuid4

_logger = logging.getLogger("agent.chat_diagnostics")
_APPROVAL_GATE_REASONS = frozenset({
    "approved",
    "approval_phrase_not_matched",
    "no_pending_confirmation",
    "confirmation_missing",
    "confirmation_owner_mismatch",
    "confirmation_expired",
    "confirmation_consumed",
    "session_claim_conflict",
    "session_version_conflict",
})
_GRAPH_TERMINATION_REASONS = frozenset({
    "model_call_limit",
    "tool_round_limit",
    "tool_call_limit",
    "repeated_tool_call",
    "malformed_tool_response",
    "unsupported_tool_call",
    "empty_model_response",
    "provider_unavailable",
    "provider_unavailable_after_read_only_tool",
    "mutation_bound_fail_closed",
})
_GROUNDING_REASONS = frozenset({
    "unsupported_dish_claim",
    "unsupported_price_claim",
    "unsupported_diet_claim",
    "unknown_allergen_claim",
    "unsupported_allergen_claim",
    "unsupported_spice_claim",
    "unsupported_preparation_claim",
    "unsupported_cart_claim",
})
_GROUNDING_DIAGNOSTIC_REASONS = frozenset({
    "catalog_refusal_model_response",
    "catalog_refusal_with_verified_result",
})


@dataclass(slots=True)
class ChatDiagnosticContext:
    correlation_id: str = field(default_factory=lambda: str(uuid4()))
    stage: str = "before_graph"
    commerce_mutation_confirmed: bool = False
    finalization_committed: bool = False


_CURRENT: ContextVar[ChatDiagnosticContext | None] = ContextVar("chat_diagnostic_context", default=None)


def bind_chat_diagnostics(context: ChatDiagnosticContext) -> Token[ChatDiagnosticContext | None]:
    return _CURRENT.set(context)


def reset_chat_diagnostics(token: Token[ChatDiagnosticContext | None]) -> None:
    _CURRENT.reset(token)


def emit_chat_stage(stage: str) -> None:
    context = _CURRENT.get()
    if context is None:
        return
    context.stage = stage
    _logger.info(
        "agent_chat_diagnostic correlation_id=%s event=stage stage=%s commerce_mutation_confirmed=%s finalization_committed=%s",
        context.correlation_id,
        stage,
        str(context.commerce_mutation_confirmed).lower(),
        str(context.finalization_committed).lower(),
    )


def emit_graph_termination(reason_code: str, *, model_calls: int, tool_calls: int) -> None:
    """Emit bounded counters and an allowlisted stop reason, without request data."""
    context = _CURRENT.get()
    if context is None or reason_code not in _GRAPH_TERMINATION_REASONS:
        return
    if not (0 <= model_calls <= 16 and 0 <= tool_calls <= 32):
        return
    _logger.info(
        "agent_chat_diagnostic correlation_id=%s event=graph_termination reason_code=%s model_calls=%d tool_calls=%d commerce_mutation_confirmed=%s finalization_committed=%s",
        context.correlation_id,
        reason_code,
        model_calls,
        tool_calls,
        str(context.commerce_mutation_confirmed).lower(),
        str(context.finalization_committed).lower(),
    )


def mark_commerce_mutation_confirmed() -> None:
    context = _CURRENT.get()
    if context is None:
        return
    context.commerce_mutation_confirmed = True
    _logger.info(
        "agent_chat_diagnostic correlation_id=%s event=commerce_mutation_confirmed stage=%s commerce_mutation_confirmed=true finalization_committed=%s",
        context.correlation_id,
        context.stage,
        str(context.finalization_committed).lower(),
    )


def mark_finalization_committed() -> None:
    context = _CURRENT.get()
    if context is None:
        return
    context.finalization_committed = True
    emit_chat_stage("finalization_committed")


def log_approval_gate(reason_code: str) -> None:
    """Log only a fixed authorization-gate outcome, never request content or IDs."""
    context = _CURRENT.get()
    if context is None or reason_code not in _APPROVAL_GATE_REASONS:
        return
    _logger.info(
        "agent_chat_diagnostic correlation_id=%s event=approval_gate reason_code=%s commerce_mutation_confirmed=%s finalization_committed=%s",
        context.correlation_id,
        reason_code,
        str(context.commerce_mutation_confirmed).lower(),
        str(context.finalization_committed).lower(),
    )


def log_grounding_rejection(reason_code: str) -> None:
    """Log only an allowlisted grounding reason, never response or tool content."""
    context = _CURRENT.get()
    if context is None or reason_code not in _GROUNDING_REASONS:
        return
    _logger.info(
        "agent_chat_diagnostic correlation_id=%s event=grounding_rejection reason_code=%s commerce_mutation_confirmed=%s finalization_committed=%s",
        context.correlation_id,
        reason_code,
        str(context.commerce_mutation_confirmed).lower(),
        str(context.finalization_committed).lower(),
    )


def log_grounding_diagnostic(reason_code: str) -> None:
    """Log a fixed catalog-grounding decision without request content."""
    context = _CURRENT.get()
    if context is None or reason_code not in _GROUNDING_DIAGNOSTIC_REASONS:
        return
    _logger.info(
        "agent_chat_diagnostic correlation_id=%s event=grounding_diagnostic reason_code=%s commerce_mutation_confirmed=%s finalization_committed=%s",
        context.correlation_id,
        reason_code,
        str(context.commerce_mutation_confirmed).lower(),
        str(context.finalization_committed).lower(),
    )


def _exception_category(exc: BaseException) -> str:
    if isinstance(getattr(exc, "diagnostic_reason", None), str):
        return "state_validation"
    module = type(exc).__module__
    if module.startswith(("groq", "langchain_groq")):
        return "model_provider"
    if module.startswith("sqlalchemy"):
        return "persistence"
    if module.startswith(("langgraph", "langchain")):
        return "graph_runtime"
    if module.startswith("agent"):
        return "agent_tool"
    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return "validation_or_state"
    return "unexpected"


def log_chat_failure(exc: BaseException) -> None:
    context = _CURRENT.get()
    if context is None:
        return
    exception_class = type(exc).__name__
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", exception_class) is None:
        exception_class = "UnknownException"
    diagnostic_reason = getattr(exc, "diagnostic_reason", None)
    provider_fields: tuple[int | None, str] | None = None
    if _exception_category(exc) == "model_provider":
        raw_status = getattr(exc, "status_code", None)
        provider_status = raw_status if type(raw_status) is int and 400 <= raw_status <= 599 else None
        raw_code = getattr(exc, "code", None)
        provider_code = (
            raw_code
            if isinstance(raw_code, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", raw_code)
            else "unavailable"
        )
        provider_fields = (provider_status, provider_code)
    if isinstance(diagnostic_reason, str) and re.fullmatch(r"[a-z_]{1,48}", diagnostic_reason):
        # Only fixed diagnostic fields are emitted; rejected content is never logged.
        _logger.error(
            "agent_chat_diagnostic correlation_id=%s event=validation_failure stage=%s exception_class=%s exception_category=%s reason_code=%s commerce_mutation_confirmed=%s finalization_committed=%s",
            context.correlation_id,
            context.stage,
            exception_class,
            _exception_category(exc),
            diagnostic_reason,
            str(context.commerce_mutation_confirmed).lower(),
            str(context.finalization_committed).lower(),
        )
        return
    if provider_fields is not None:
        _logger.error(
            "agent_chat_diagnostic correlation_id=%s event=failure stage=%s exception_class=%s exception_category=model_provider provider_http_status=%s provider_error_code=%s commerce_mutation_confirmed=%s finalization_committed=%s",
            context.correlation_id,
            context.stage,
            exception_class,
            provider_fields[0] if provider_fields[0] is not None else "unavailable",
            provider_fields[1],
            str(context.commerce_mutation_confirmed).lower(),
            str(context.finalization_committed).lower(),
        )
        return
    _logger.error(
        "agent_chat_diagnostic correlation_id=%s event=failure stage=%s exception_class=%s exception_category=%s commerce_mutation_confirmed=%s finalization_committed=%s",
        context.correlation_id,
        context.stage,
        exception_class,
        _exception_category(exc),
        str(context.commerce_mutation_confirmed).lower(),
        str(context.finalization_committed).lower(),
    )
