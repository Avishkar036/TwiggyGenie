from __future__ import annotations

from agent.chat_diagnostics import (
    ChatDiagnosticContext,
    bind_chat_diagnostics,
    log_approval_gate,
    log_chat_failure,
    reset_chat_diagnostics,
)


def test_approval_gate_diagnostic_contains_only_fixed_reason_code(caplog):
    caplog.set_level("INFO", logger="agent.chat_diagnostics")
    context = ChatDiagnosticContext(correlation_id="diagnostic-test")
    token = bind_chat_diagnostics(context)
    try:
        log_approval_gate("confirmation_expired")
        log_approval_gate("private-confirmation-id")
    finally:
        reset_chat_diagnostics(token)

    assert "event=approval_gate reason_code=confirmation_expired" in caplog.text
    assert "private-confirmation-id" not in caplog.text


def test_provider_failure_logs_only_safe_status_and_code(caplog):
    class FakeBadRequestError(Exception):
        __module__ = "groq._exceptions"

        def __init__(self) -> None:
            super().__init__("SENSITIVE_PROMPT_CONTENT")
            self.status_code = 400
            self.code = "invalid_request_error"
            self.body = {
                "message": "SENSITIVE_RESPONSE_BODY",
                "api_key": "SECRET_API_KEY_SENTINEL",
            }

    caplog.set_level("ERROR", logger="agent.chat_diagnostics")
    context = ChatDiagnosticContext(
        correlation_id="diagnostic-test",
        stage="graph_invocation",
    )
    token = bind_chat_diagnostics(context)
    try:
        log_chat_failure(FakeBadRequestError())
    finally:
        reset_chat_diagnostics(token)

    assert "stage=graph_invocation" in caplog.text
    assert "exception_category=model_provider" in caplog.text
    assert "provider_http_status=400" in caplog.text
    assert "provider_error_code=invalid_request_error" in caplog.text
    assert "SENSITIVE_PROMPT_CONTENT" not in caplog.text
    assert "SENSITIVE_RESPONSE_BODY" not in caplog.text
    assert "SECRET_API_KEY_SENTINEL" not in caplog.text


def test_unsafe_provider_code_is_omitted_from_diagnostics(caplog):
    class FakeBadRequestError(Exception):
        __module__ = "groq._exceptions"

        def __init__(self) -> None:
            super().__init__("do not log this")
            self.status_code = 400
            self.code = "Authorization: Bearer SECRET_SENTINEL"

    caplog.set_level("ERROR", logger="agent.chat_diagnostics")
    token = bind_chat_diagnostics(ChatDiagnosticContext(correlation_id="diagnostic-test"))
    try:
        log_chat_failure(FakeBadRequestError())
    finally:
        reset_chat_diagnostics(token)

    assert "provider_error_code=unavailable" in caplog.text
    assert "SECRET_SENTINEL" not in caplog.text
