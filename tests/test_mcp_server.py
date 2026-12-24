"""Connectivity and credential-boundary tests for the MCP foundation."""

import pytest
import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from mcp_server.commerce_client import (
    CommerceAPIClient,
    MissingBearerCredentialsError,
    extract_bearer_authorization,
)
from mcp_server.server import app


@pytest.mark.anyio
async def test_health_is_public_and_returns_ok() -> None:
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://mcp.test") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.anyio
async def test_official_client_initializes_over_streamable_http() -> None:
    transport = httpx2.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    initialized = await session.initialize()
                    tools = await session.list_tools()

    assert initialized.server_info.name == "Twiggy Genie MCP"
    assert tools.tools == []


def test_bearer_header_is_forwarded_without_normalizing_value() -> None:
    header = "bEaReR user.jwt.token"

    assert extract_bearer_authorization({"Authorization": header}) == header


@pytest.mark.anyio
async def test_commerce_client_fails_closed_without_credentials() -> None:
    client = CommerceAPIClient("http://commerce.test")

    with pytest.raises(MissingBearerCredentialsError):
        await client.request("GET", "/api/cart", authorization=None)


@pytest.mark.anyio
async def test_commerce_client_forwards_request_scoped_header_exactly() -> None:
    received_authorization: list[str | None] = []

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        received_authorization.append(request.headers.get("authorization"))
        return httpx2.Response(200, json={"ok": True})

    client = CommerceAPIClient(
        "http://commerce.test",
        transport=httpx2.MockTransport(commerce_api),
    )
    authorization = "bEaReR user.jwt.token"
    response = await client.request("GET", "/api/cart", authorization=authorization)

    assert response.status_code == 200
    assert received_authorization == [authorization]


@pytest.mark.anyio
async def test_commerce_client_rejects_non_api_target_paths() -> None:
    client = CommerceAPIClient("http://commerce.test")

    with pytest.raises(ValueError, match="/api/"):
        await client.request("GET", "//attacker.test/path", authorization="Bearer token")

