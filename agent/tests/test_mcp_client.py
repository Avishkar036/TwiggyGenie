import asyncio
import logging
from typing import Any

import httpx2
import pytest
from mcp.server.mcpserver import Context, MCPServer

from agent.mcp_client import (
    MCPClientArgumentError,
    MCPClientError,
    _validate_mcp_url,
    call_mcp_tool,
)
from agent.logging_security import (
    MCP_STREAMABLE_HTTP_LOGGER,
    install_mcp_streamable_http_log_filter,
)


def _create_mock_mcp_app():
    server = MCPServer(name="Twiggy Genie MCP test", version="0.1.0")

    @server.tool(name="inspect_request")
    async def inspect_request(ctx: Context, value: str) -> dict[str, str | None]:
        """Echo a test value and the request-scoped auth header."""
        await asyncio.sleep(0.01)
        return {"authorization": ctx.headers.get("authorization"), "value": value}

    return server.streamable_http_app(streamable_http_path="/mcp", stateless_http=True)


@pytest.mark.anyio
async def test_call_mcp_tool_initializes_and_returns_tool_result() -> None:
    app = _create_mock_mcp_app()
    transport = httpx2.ASGITransport(app=app)
    authorization = "bEaReR request-scoped-test-token"

    async with app.router.lifespan_context(app):
        result = await call_mcp_tool(
            "http://127.0.0.1:8001/mcp",
            authorization,
            "inspect_request",
            {"value": "hello"},
            transport=transport,
        )

    assert result.is_error is False
    assert result.structured_content == {
        "authorization": authorization,
        "value": "hello",
    }


@pytest.mark.anyio
async def test_call_mcp_tool_isolates_concurrent_bearer_tokens() -> None:
    app = _create_mock_mcp_app()
    transport = httpx2.ASGITransport(app=app)
    first_authorization = "Bearer first-request-token"
    second_authorization = "Bearer second-request-token"

    async with app.router.lifespan_context(app):
        first, second = await asyncio.gather(
            call_mcp_tool(
                "http://127.0.0.1:8001/mcp",
                first_authorization,
                "inspect_request",
                {"value": "first"},
                transport=transport,
            ),
            call_mcp_tool(
                "http://127.0.0.1:8001/mcp",
                second_authorization,
                "inspect_request",
                {"value": "second"},
                transport=transport,
            ),
        )

    assert first.structured_content == {
        "authorization": first_authorization,
        "value": "first",
    }
    assert second.structured_content == {
        "authorization": second_authorization,
        "value": "second",
    }


@pytest.mark.anyio
async def test_concurrent_tokens_and_payloads_never_appear_in_sdk_logs(caplog) -> None:
    app = _create_mock_mcp_app()
    transport = httpx2.ASGITransport(app=app)
    first_token = "Bearer first-log-token-sentinel"
    second_token = "Bearer second-log-token-sentinel"
    first_payload = "first-private-payload-sentinel"
    second_payload = "second-private-payload-sentinel"
    caplog.set_level(logging.DEBUG, logger=MCP_STREAMABLE_HTTP_LOGGER)

    async with app.router.lifespan_context(app):
        first, second = await asyncio.gather(
            call_mcp_tool(
                "http://127.0.0.1:8001/mcp",
                first_token,
                "inspect_request",
                {"value": first_payload},
                transport=transport,
            ),
            call_mcp_tool(
                "http://127.0.0.1:8001/mcp",
                second_token,
                "inspect_request",
                {"value": second_payload},
                transport=transport,
            ),
        )

    assert first.structured_content["authorization"] == first_token
    assert first.structured_content["value"] == first_payload
    assert second.structured_content["authorization"] == second_token
    assert second.structured_content["value"] == second_payload
    _assert_sdk_logs_are_redacted(caplog, (first_token, second_token, first_payload, second_payload))


@pytest.mark.anyio
async def test_sdk_exception_logs_are_redacted_and_static_diagnostics_remain(caplog) -> None:
    token = "Bearer unique-fake-bearer-sentinel"
    private_detail = "private-transport-detail-sentinel"
    caplog.set_level(logging.DEBUG, logger=MCP_STREAMABLE_HTTP_LOGGER)

    class BrokenTransport(httpx2.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ConnectError(f"{private_detail} {token}", request=request)

    with pytest.raises(MCPClientError, match="^MCP tool invocation failed\\.$"):
        await call_mcp_tool(
            "http://127.0.0.1:8001/mcp",
            token,
            "inspect_request",
            {"value": private_detail},
            transport=BrokenTransport(),
        )

    sdk_logger = logging.getLogger(MCP_STREAMABLE_HTTP_LOGGER)
    sdk_logger.debug("GET SSE connection established")
    try:
        raise RuntimeError(f"{private_detail} {token}")
    except RuntimeError:
        sdk_logger.exception("Error in post_writer")
    _assert_sdk_logs_are_redacted(caplog, (token, private_detail))
    assert any(
        record.getMessage() == "MCP Streamable HTTP transport opening."
        for record in caplog.records
    )
    assert any(
        record.getMessage() == "MCP SDK emitted a redacted diagnostic."
        for record in caplog.records
    )


@pytest.mark.parametrize(
    "mcp_url",
    [
        "ftp://127.0.0.1/mcp",
        "http://user:password@127.0.0.1/mcp",
        "http://host:/mcp",
        "https://host:/mcp",
        "http://127.0.0.1/mcp?credential=hidden",
        "http://127.0.0.1/mcp#fragment",
        "http:///mcp",
        "http://bad host/mcp",
        "http://bad..host/mcp",
        "http://127.0.0.1:99999/mcp",
    ],
)
@pytest.mark.anyio
async def test_call_mcp_tool_rejects_invalid_urls_before_transport(mcp_url: str) -> None:
    class UnexpectedTransport(httpx2.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
            pytest.fail("invalid MCP URL must be rejected before network activity")

    with pytest.raises(MCPClientArgumentError, match="valid MCP HTTP or HTTPS URL"):
        await call_mcp_tool(
            mcp_url,
            "Bearer valid-test-token",
            "inspect_request",
            {"value": "hello"},
            transport=UnexpectedTransport(),
        )


@pytest.mark.parametrize(
    "mcp_url",
    ["http://host:8000/mcp", "https://host/mcp"],
)
def test_validate_mcp_url_accepts_valid_explicit_and_default_ports(mcp_url: str) -> None:
    _validate_mcp_url(mcp_url)


def _assert_sdk_logs_are_redacted(caplog, sentinels: tuple[str, ...]) -> None:
    records = [record for record in caplog.records if record.name == MCP_STREAMABLE_HTTP_LOGGER]
    assert records
    for record in records:
        assert record.args == ()
        assert record.exc_info is None
        assert record.exc_text is None
        assert record.stack_info is None
        observed = " ".join((str(record.msg), record.getMessage(), repr(record.args)))
        assert all(sentinel not in observed for sentinel in sentinels)


@pytest.mark.anyio
async def test_call_mcp_tool_hides_transport_exception_details() -> None:
    token = "Bearer transport-secret-token"

    class BrokenTransport(httpx2.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ConnectError(
                f"private transport detail containing {token}", request=request
            )

    with pytest.raises(MCPClientError) as error:
        await call_mcp_tool(
            "http://127.0.0.1:8001/mcp",
            token,
            "inspect_request",
            {"value": "hello"},
            transport=BrokenTransport(),
        )

    assert str(error.value) == "MCP tool invocation failed."
    assert token not in repr(error.value)
    assert error.value.__cause__ is None


@pytest.mark.anyio
async def test_call_mcp_tool_rejects_user_id_before_opening_transport() -> None:
    class UnexpectedTransport(httpx2.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
            pytest.fail("user_id must be rejected before any MCP request")

    with pytest.raises(MCPClientArgumentError, match="user_id"):
        await call_mcp_tool(
            "http://127.0.0.1:8001/mcp",
            "Bearer valid-test-token",
            "inspect_request",
            {"value": "hello", "user_id": "not-an-identity"},
            transport=UnexpectedTransport(),
        )


@pytest.mark.anyio
async def test_call_mcp_tool_rejects_missing_or_malformed_bearer_before_transport() -> None:
    class UnexpectedTransport(httpx2.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
            pytest.fail("invalid authorization must be rejected before any MCP request")

    for authorization in ("", "Basic test-token", "Bearer", "Bearer token with-space"):
        with pytest.raises(MCPClientArgumentError):
            await call_mcp_tool(
                "http://127.0.0.1:8001/mcp",
                authorization,
                "inspect_request",
                {"value": "hello"},
                transport=UnexpectedTransport(),
            )
