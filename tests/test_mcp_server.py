"""Connectivity and credential-boundary tests for the MCP foundation."""

import asyncio
import json
from pathlib import Path
import time
from uuid import uuid4

import jwt
import pytest
import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from mcp_server.commerce_client import (
    CommerceAPIClient,
    MissingBearerCredentialsError,
    extract_bearer_authorization,
)
from mcp_server.server import app, create_app
import mcp_server.server as server_module
from mcp_server.config import Settings as MCPSettings
from backend.app.services.execution_grants import (
    EXECUTION_GRANT_AUDIENCE,
    EXECUTION_GRANT_ISSUER,
    EXECUTION_GRANT_VERSION,
)


_GRANT_TEST_DIR = Path(__file__).parent / "fixtures" / "execution_grant_test_keys"
_GRANT_PRIVATE = (_GRANT_TEST_DIR / "signer_a_private.pem").read_text(encoding="ascii")
_GRANT_PUBLIC = (_GRANT_TEST_DIR / "signer_a_public.pem").read_text(encoding="ascii")
_GRANT_KID = "mcp-test-signer"
_GRANT_HEADER = "X-Twiggy-Execution-Grant"


def _test_grant(*, audience: str = EXECUTION_GRANT_AUDIENCE, expired: bool = False) -> str:
    now = int(time.time())
    turn_id = uuid4()
    return jwt.encode(
        {
            "iss": EXECUTION_GRANT_ISSUER,
            "aud": audience,
            "iat": now - (120 if expired else 0),
            "exp": now - 1 if expired else now + 120,
            "token_version": EXECUTION_GRANT_VERSION,
            "jti": str(uuid4()),
            "execution_id": str(uuid4()),
            "turn_id": str(turn_id),
            "user_id": str(uuid4()),
            "session_id": None,
            "scope": {"kind": "TURN", "id": str(turn_id)},
            "generation": 1,
        },
        _GRANT_PRIVATE,
        algorithm="RS256",
        headers={"typ": "JWT", "kid": _GRANT_KID},
    )


def _configure_grant_verifier(monkeypatch) -> None:
    monkeypatch.setenv("COMMERCE_API_BASE_URL", "http://127.0.0.1:8000")
    monkeypatch.setenv("EXECUTION_GRANT_ACTIVE_KID", _GRANT_KID)
    monkeypatch.setenv("EXECUTION_GRANT_PUBLIC_KEYS", json.dumps({_GRANT_KID: _GRANT_PUBLIC}))
    monkeypatch.delenv("EXECUTION_GRANT_RETIRED_AT", raising=False)
    monkeypatch.setenv("EXECUTION_GRANT_LIFETIME_SECONDS", "120")


def test_mcp_configuration_contains_only_trusted_public_grant_keys(monkeypatch):
    _configure_grant_verifier(monkeypatch)
    settings = MCPSettings.from_environment()
    assert settings.execution_grant_active_kid == _GRANT_KID
    assert settings.execution_grant_public_keys == {_GRANT_KID: _GRANT_PUBLIC}
    assert settings.execution_grant_retired_at == {}
    assert not hasattr(settings, "execution_grant_private_key")


def test_mcp_rejects_malformed_public_key_configuration_safely(monkeypatch):
    monkeypatch.setenv("COMMERCE_API_BASE_URL", "http://127.0.0.1:8000")
    monkeypatch.setenv("EXECUTION_GRANT_PUBLIC_KEYS", "not-json-secret-sentinel")
    with pytest.raises(ValueError, match="EXECUTION_GRANT_PUBLIC_KEYS must be a JSON object"):
        MCPSettings.from_environment()


@pytest.mark.parametrize(
    "configured_hosts,expected",
    [
        ('["twiggy-genie-mcp-xnzc.onrender.com"]', "twiggy-genie-mcp-xnzc.onrender.com"),
        ('["local-mcp.test"]', "local-mcp.test"),
    ],
)
def test_mcp_allowed_hosts_include_configured_exact_names(monkeypatch, configured_hosts, expected):
    monkeypatch.setenv("MCP_ALLOWED_HOSTS", configured_hosts)
    settings = MCPSettings.from_environment()
    assert expected in settings.allowed_hosts
    assert "attacker.example" not in settings.allowed_hosts


@pytest.mark.parametrize(
    "raw",
    [
        "not-json",
        "{}",
        "[]",
        '["*"]',
        '["https://mcp.example"]',
        '["mcp.example/path"]',
        '["user@mcp.example"]',
        '["mcp.example:invalid"]',
        '["bad host.example"]',
    ],
)
def test_mcp_allowed_hosts_reject_malformed_or_wildcard_configuration(monkeypatch, raw):
    monkeypatch.setenv("MCP_ALLOWED_HOSTS", raw)
    with pytest.raises(ValueError, match="MCP_ALLOWED_HOSTS"):
        MCPSettings.from_environment()


async def _host_validation_response(host: str, monkeypatch, *, configured_hosts=None):
    if configured_hosts is not None:
        monkeypatch.setenv("MCP_ALLOWED_HOSTS", json.dumps(configured_hosts))
    else:
        monkeypatch.delenv("MCP_ALLOWED_HOSTS", raising=False)
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)
    base_host = host if ":" not in host or host.rsplit(":", 1)[-1].isdigit() else "unused.test"
    async with test_app.router.lifespan_context(test_app):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url=f"http://{base_host}",
        ) as client:
            headers = {"host": host} if base_host != host else None
            return await client.get("/mcp", headers=headers)


@pytest.mark.anyio
async def test_mcp_accepts_exact_configured_render_and_local_hosts(monkeypatch):
    render_response = await _host_validation_response(
        "twiggy-genie-mcp-xnzc.onrender.com",
        monkeypatch,
        configured_hosts=["twiggy-genie-mcp-xnzc.onrender.com"],
    )
    local_response = await _host_validation_response("127.0.0.1:8001", monkeypatch)
    test_response = await _host_validation_response(
        "local-mcp.test",
        monkeypatch,
        configured_hosts=["local-mcp.test"],
    )

    assert render_response.status_code != 421
    assert local_response.status_code != 421
    assert test_response.status_code != 421


@pytest.mark.anyio
async def test_mcp_rejects_unknown_and_malformed_host_headers(monkeypatch):
    unknown = await _host_validation_response(
        "attacker.example",
        monkeypatch,
        configured_hosts=["twiggy-genie-mcp-xnzc.onrender.com"],
    )
    suffix_attack = await _host_validation_response(
        "twiggy-genie-mcp-xnzc.onrender.com.attacker.example",
        monkeypatch,
        configured_hosts=["twiggy-genie-mcp-xnzc.onrender.com"],
    )
    malformed_port = await _host_validation_response(
        "twiggy-genie-mcp-xnzc.onrender.com:invalid",
        monkeypatch,
        configured_hosts=["twiggy-genie-mcp-xnzc.onrender.com"],
    )

    assert unknown.status_code == 421
    assert suffix_attack.status_code == 421
    assert malformed_port.status_code == 421


@pytest.mark.anyio
async def test_health_is_public_and_returns_ok() -> None:
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://mcp.test") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.anyio
async def test_official_client_initializes_over_streamable_http() -> None:
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)
    async with test_app.router.lifespan_context(test_app):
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
    assert [tool.name for tool in tools.tools] == [
        "search_restaurants",
        "get_menu",
        "add_to_cart",
        "view_cart",
        "preview_order",
        "place_order",
        "track_order",
        "cancel_order",
    ]
    assert all("user_id" not in tool.input_schema["properties"] for tool in tools.tools)


async def _call_search_tool(
    *,
    authorization: str | None,
    arguments: dict[str, object] | None = None,
    execution_grant: str | None = None,
):
    """Call the real MCP tool over Streamable HTTP with one request's headers."""
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)
    headers = {"Authorization": authorization} if authorization is not None else {}
    if execution_grant is not None:
        headers[_GRANT_HEADER] = execution_grant
    async with test_app.router.lifespan_context(test_app):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            headers=headers,
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await session.call_tool("search_restaurants", arguments or {})


@pytest.mark.anyio
async def test_mcp_verifies_signed_grant_but_forwards_only_customer_auth(monkeypatch, caplog):
    _configure_grant_verifier(monkeypatch)
    grant = _test_grant()
    commerce_calls = []

    class FakeCommerce:
        async def request(self, method, path, **kwargs):
            commerce_calls.append((method, path, kwargs))
            return httpx2.Response(200, json=[{"id": "R001"}])

    monkeypatch.setattr(server_module, "get_commerce_client", lambda: FakeCommerce())
    result = await _call_search_tool(
        authorization="Bearer customer-auth-stays-separate",
        execution_grant=grant,
    )

    assert result.is_error is False
    assert result.structured_content == {"result": [{"id": "R001"}]}
    assert len(commerce_calls) == 1
    method, path, kwargs = commerce_calls[0]
    assert method == "GET" and path == "/api/restaurants"
    assert kwargs == {
        "authorization": "Bearer customer-auth-stays-separate",
        "execution_grant": grant,
        "params": {"skip": 0, "limit": 20},
    }
    assert grant not in repr(result)
    assert grant not in caplog.text


@pytest.mark.anyio
async def test_commerce_client_forwards_grant_only_as_dedicated_non_redirecting_header():
    grant = "test-commerce-grant-sentinel"
    requests = []

    async def commerce_handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            307,
            headers={"Location": "https://third-party.example/api/cart/items"},
            request=request,
        )

    client = CommerceAPIClient(
        "https://commerce.internal",
        transport=httpx2.MockTransport(commerce_handler),
    )
    response = await client.request(
        "POST",
        "/api/cart/items",
        authorization="Bearer customer-auth-sentinel",
        execution_grant=grant,
        json={"dish_id": "D0001", "quantity": 1},
    )

    assert response.status_code == 307
    assert len(requests) == 1
    request = requests[0]
    assert request.url.host == "commerce.internal"
    assert request.headers["authorization"] == "Bearer customer-auth-sentinel"
    assert request.headers[_GRANT_HEADER.lower()] == grant
    assert grant not in str(request.url)
    assert grant.encode() not in request.content


@pytest.mark.anyio
@pytest.mark.parametrize("grant_kind", ["tampered", "expired", "wrong-audience", "unconfigured"])
async def test_invalid_or_unconfigured_grant_fails_before_commerce(
    monkeypatch, grant_kind: str
):
    _configure_grant_verifier(monkeypatch)
    grant = _test_grant()
    if grant_kind == "tampered":
        grant = grant[:-1] + ("A" if grant[-1] != "A" else "B")
    elif grant_kind == "expired":
        grant = _test_grant(expired=True)
    elif grant_kind == "wrong-audience":
        grant = _test_grant(audience="wrong-worker")
    elif grant_kind == "unconfigured":
        monkeypatch.delenv("EXECUTION_GRANT_ACTIVE_KID", raising=False)
        monkeypatch.delenv("EXECUTION_GRANT_PUBLIC_KEYS", raising=False)

    commerce_calls = []

    class FakeCommerce:
        async def request(self, *_args, **_kwargs):
            commerce_calls.append(True)
            return httpx2.Response(200, json=[])

    monkeypatch.setattr(server_module, "get_commerce_client", lambda: FakeCommerce())
    result = await _call_search_tool(
        authorization="Bearer customer-auth",
        execution_grant=grant,
    )

    assert result.is_error is True
    assert "Execution authorization" in str(result.content)
    assert grant not in repr(result)
    assert commerce_calls == []


@pytest.mark.anyio
async def test_valid_grant_does_not_replace_customer_authentication(monkeypatch):
    _configure_grant_verifier(monkeypatch)
    commerce_calls = []

    class FakeCommerce:
        async def request(self, *_args, **_kwargs):
            commerce_calls.append(True)
            return httpx2.Response(200, json=[])

    monkeypatch.setattr(server_module, "get_commerce_client", lambda: FakeCommerce())
    result = await _call_search_tool(authorization=None, execution_grant=_test_grant())
    assert result.is_error is True
    assert commerce_calls == []


@pytest.mark.anyio
async def test_valid_grant_alone_cannot_authorize_cart_mutation(monkeypatch):
    _configure_grant_verifier(monkeypatch)
    commerce_calls = []

    class FakeCommerce:
        async def request(self, *_args, **_kwargs):
            commerce_calls.append(True)
            return httpx2.Response(200, json={})

    monkeypatch.setattr(server_module, "get_commerce_client", lambda: FakeCommerce())
    result = await _call_cart_tool(
        authorization=None,
        execution_grant=_test_grant(),
        arguments={"dish_id": "D0001", "quantity": 1},
    )
    assert result.is_error is True
    assert commerce_calls == []


@pytest.mark.anyio
async def test_invalid_grant_cannot_downgrade_to_legacy_cart_mutation(monkeypatch):
    _configure_grant_verifier(monkeypatch)
    grant = _test_grant()
    grant = grant[:-1] + ("A" if grant[-1] != "A" else "B")
    commerce_calls = []

    class FakeCommerce:
        async def request(self, *_args, **_kwargs):
            commerce_calls.append(True)
            return httpx2.Response(200, json={})

    monkeypatch.setattr(server_module, "get_commerce_client", lambda: FakeCommerce())
    result = await _call_cart_tool(
        authorization="Bearer customer-auth",
        execution_grant=grant,
        arguments={"dish_id": "D0001", "quantity": 1},
    )

    assert result.is_error is True
    assert "Execution authorization" in str(result.content)
    assert grant not in repr(result)
    assert commerce_calls == []


@pytest.mark.anyio
async def test_grantless_legacy_bearer_path_can_mutate_cart(monkeypatch):
    # This compatibility path is deliberately not fence-authorized and must be
    # removed or blocked by the future Commerce enforcement milestone.
    monkeypatch.delenv("EXECUTION_GRANT_ACTIVE_KID", raising=False)
    monkeypatch.delenv("EXECUTION_GRANT_PUBLIC_KEYS", raising=False)
    commerce_calls = []

    class FakeCommerce:
        async def request(self, method, path, **kwargs):
            commerce_calls.append((method, path, kwargs))
            return httpx2.Response(200, json={"cart_id": "test-cart"})

    monkeypatch.setattr(server_module, "get_commerce_client", lambda: FakeCommerce())
    result = await _call_cart_tool(
        authorization="Bearer legacy-customer",
        arguments={"dish_id": "D0001", "quantity": 1},
    )

    assert result.is_error is False
    assert len(commerce_calls) == 1
    method, path, kwargs = commerce_calls[0]
    assert method == "POST" and path == "/api/cart/items"
    assert kwargs == {
        "authorization": "Bearer legacy-customer",
        "json": {"dish_id": "D0001", "quantity": 1},
    }


@pytest.mark.anyio
async def test_missing_grant_keeps_explicit_legacy_bearer_path(monkeypatch):
    # No grant is accepted only as the documented pre-Phase-5D.4 legacy path.
    monkeypatch.delenv("EXECUTION_GRANT_ACTIVE_KID", raising=False)
    monkeypatch.delenv("EXECUTION_GRANT_PUBLIC_KEYS", raising=False)
    commerce_calls = []

    class FakeCommerce:
        async def request(self, _method, _path, **kwargs):
            commerce_calls.append(kwargs)
            return httpx2.Response(200, json=[])

    monkeypatch.setattr(server_module, "get_commerce_client", lambda: FakeCommerce())
    result = await _call_search_tool(authorization="Bearer legacy-customer", execution_grant=None)
    assert result.is_error is False
    assert commerce_calls == [{"authorization": "Bearer legacy-customer", "params": {
        "skip": 0, "limit": 20,
    }}]


async def _call_menu_tool(
    *,
    authorization: str | None,
    arguments: dict[str, object] | None = None,
):
    """Call the real get_menu tool over Streamable HTTP with request headers."""
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)
    headers = {"Authorization": authorization} if authorization is not None else {}
    async with test_app.router.lifespan_context(test_app):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            headers=headers,
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await session.call_tool("get_menu", arguments or {})


async def _call_cart_tool(
    *,
    authorization: str | None,
    arguments: dict[str, object] | None = None,
    execution_grant: str | None = None,
):
    """Call the real add_to_cart tool over Streamable HTTP."""
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)
    headers = {"Authorization": authorization} if authorization is not None else {}
    if execution_grant is not None:
        headers[_GRANT_HEADER] = execution_grant
    async with test_app.router.lifespan_context(test_app):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            headers=headers,
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await session.call_tool("add_to_cart", arguments or {})


async def _call_view_cart_tool(
    *,
    authorization: str | None,
    arguments: dict[str, object] | None = None,
):
    """Call the zero-argument view_cart tool over Streamable HTTP."""
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)
    headers = {"Authorization": authorization} if authorization is not None else {}
    async with test_app.router.lifespan_context(test_app):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            headers=headers,
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await session.call_tool("view_cart", arguments or {})


async def _call_preview_order_tool(
    *,
    authorization: str | None,
    arguments: dict[str, object] | None = None,
):
    """Call the real preview_order tool over Streamable HTTP."""
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)
    headers = {"Authorization": authorization} if authorization is not None else {}
    async with test_app.router.lifespan_context(test_app):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            headers=headers,
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await session.call_tool("preview_order", arguments or {})


async def _call_place_order_tool(
    *,
    authorization: str | None,
    arguments: dict[str, object] | None = None,
    execution_grant: str | None = None,
):
    """Call the real place_order tool over Streamable HTTP."""
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)
    headers = {"Authorization": authorization} if authorization is not None else {}
    if execution_grant is not None:
        headers["X-Twiggy-Execution-Grant"] = execution_grant
    async with test_app.router.lifespan_context(test_app):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            headers=headers,
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await session.call_tool("place_order", arguments or {})


async def _call_track_order_tool(
    *,
    authorization: str | None,
    arguments: dict[str, object] | None = None,
):
    """Call the real track_order tool over Streamable HTTP."""
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)
    headers = {"Authorization": authorization} if authorization is not None else {}
    async with test_app.router.lifespan_context(test_app):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            headers=headers,
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await session.call_tool("track_order", arguments or {})


async def _call_cancel_order_tool(
    *,
    authorization: str | None,
    arguments: dict[str, object] | None = None,
):
    """Call the registered cancel_order tool over Streamable HTTP."""
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)
    headers = {"Authorization": authorization} if authorization is not None else {}
    async with test_app.router.lifespan_context(test_app):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            headers=headers,
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await session.call_tool("cancel_order", arguments or {})


@pytest.mark.anyio
async def test_search_restaurants_forwards_filters_and_returns_results(monkeypatch) -> None:
    from mcp_server import server as server_module

    received: list[httpx2.Request] = []

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        received.append(request)
        return httpx2.Response(
            200,
            json=[
                {
                    "id": "R001",
                    "name": "Bengaluru Veg",
                    "city": "Bengaluru",
                    "cuisine": "South Indian",
                    "description": "Vegetarian choices",
                    "lat": "13.042210",
                    "lng": "77.613550",
                    "rating": "4.7",
                    "open_hours": "10:00-23:00",
                    "is_open": True,
                    "price_band": 2,
                }
            ],
        )

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test",
            transport=httpx2.MockTransport(commerce_api),
        ),
    )
    authorization = "Bearer request-scoped.jwt"
    result = await _call_search_tool(
        authorization=authorization,
        arguments={
            "city": "Bengaluru",
            "cuisine": "South Indian",
            "veg_available": True,
            "min_rating": 4.5,
            "skip": 2,
            "limit": 7,
        },
    )

    assert result.is_error is False
    assert "R001" in result.content[0].text
    assert len(received) == 1
    assert received[0].url.path == "/api/restaurants"
    assert dict(received[0].url.params) == {
        "skip": "2",
        "limit": "7",
        "city": "Bengaluru",
        "cuisine": "South Indian",
        "veg_available": "true",
        "min_rating": "4.5",
    }
    assert received[0].headers["authorization"] == authorization


@pytest.mark.anyio
async def test_search_restaurants_isolates_concurrent_bearer_tokens(monkeypatch) -> None:
    from mcp_server import server as server_module
    _configure_grant_verifier(monkeypatch)

    first_token = "Bearer first.user.jwt"
    second_token = "Bearer second.user.jwt"
    received: list[str] = []

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        authorization = request.headers["authorization"]
        received.append(authorization)
        await asyncio.sleep(0.01)
        return httpx2.Response(200, json=[{"id": authorization.split()[1]}])

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test",
            transport=httpx2.MockTransport(commerce_api),
        ),
    )
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)

    async def call_with_token(token: str):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            headers={"Authorization": token,
                     "X-Twiggy-Execution-Grant": _test_grant()},
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await session.call_tool("search_restaurants", {})

    async with test_app.router.lifespan_context(test_app):
        first_result, second_result = await asyncio.gather(
            call_with_token(first_token),
            call_with_token(second_token),
        )

    assert set(received) == {first_token, second_token}
    assert first_result.is_error is False
    assert second_result.is_error is False
    assert "first.user.jwt" in first_result.content[0].text
    assert "second.user.jwt" in second_result.content[0].text


@pytest.mark.anyio
async def test_search_restaurants_omits_unsupplied_optional_filters(monkeypatch) -> None:
    from mcp_server import server as server_module

    captured_params: list[dict[str, str]] = []

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        captured_params.append(dict(request.url.params))
        return httpx2.Response(200, json=[])

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    result = await _call_search_tool(authorization="Bearer valid.jwt")

    assert result.is_error is False
    assert captured_params == [{"skip": "0", "limit": "20"}]


@pytest.mark.anyio
async def test_search_restaurants_missing_credentials_fails_before_commerce_call(
    monkeypatch,
) -> None:
    from mcp_server import server as server_module

    def unexpected_client():
        pytest.fail("Commerce API must not be called without bearer credentials")

    monkeypatch.setattr(server_module, "get_commerce_client", unexpected_client)
    result = await _call_search_tool(authorization=None)

    assert result.is_error is True
    assert "Authentication required" in result.content[0].text


@pytest.mark.anyio
@pytest.mark.parametrize(
    "authorization",
    ["Basic abc", "Bearer", "Bearer token with-space"],
)
async def test_search_restaurants_rejects_malformed_authorization(
    monkeypatch,
    authorization: str,
) -> None:
    from mcp_server import server as server_module

    def unexpected_client():
        pytest.fail("Malformed credentials must not be forwarded to Commerce API")

    monkeypatch.setattr(server_module, "get_commerce_client", unexpected_client)
    result = await _call_search_tool(authorization=authorization)

    assert result.is_error is True
    assert "bearer token" in result.content[0].text.lower()


@pytest.mark.anyio
async def test_search_restaurants_rejects_invalid_pagination(monkeypatch) -> None:
    from mcp_server import server as server_module

    def unexpected_client():
        pytest.fail("Invalid tool arguments must be rejected before calling Commerce API")

    monkeypatch.setattr(server_module, "get_commerce_client", unexpected_client)
    result = await _call_search_tool(
        authorization="Bearer valid.jwt",
        arguments={"skip": -1, "limit": 101},
    )

    assert result.is_error is True
    assert "skip" in result.content[0].text or "limit" in result.content[0].text


@pytest.mark.anyio
async def test_search_restaurants_invalid_token_returns_safe_auth_error(monkeypatch) -> None:
    from mcp_server import server as server_module

    async def commerce_api(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, json={"detail": "private token validation details"})

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    token = "invalid-sensitive-token"
    result = await _call_search_tool(authorization=f"Bearer {token}")
    text = result.content[0].text

    assert result.is_error is True
    assert "Authentication failed" in text
    assert "private token validation details" not in text
    assert token not in text


@pytest.mark.anyio
async def test_search_restaurants_hides_commerce_api_errors(monkeypatch) -> None:
    from mcp_server import server as server_module

    async def commerce_api(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(500, text="database password=do-not-show")

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    result = await _call_search_tool(authorization="Bearer secret-token")
    text = result.content[0].text

    assert result.is_error is True
    assert "temporarily unavailable" in text
    assert "database password" not in text
    assert "secret-token" not in text


@pytest.mark.anyio
async def test_search_restaurants_hides_upstream_connection_failure(monkeypatch) -> None:
    from mcp_server import server as server_module

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("internal host and token details", request=request)

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    result = await _call_search_tool(authorization="Bearer connection-secret")
    text = result.content[0].text

    assert result.is_error is True
    assert "temporarily unavailable" in text
    assert "internal host" not in text
    assert "connection-secret" not in text


@pytest.mark.anyio
async def test_get_menu_forwards_filters_pagination_and_bearer(monkeypatch) -> None:
    from mcp_server import server as server_module

    received: list[httpx2.Request] = []
    menu = {
        "restaurant": {"id": "R001", "name": "Bengaluru Veg"},
        "dishes": [{"id": "D0001", "name": "Dosa", "veg_type": "veg"}],
    }

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        received.append(request)
        return httpx2.Response(200, json=menu)

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    authorization = "bEaReR user.menu.token"
    result = await _call_menu_tool(
        authorization=authorization,
        arguments={
            "restaurant_id": "R001",
            "veg_type": "veg",
            "jain_friendly": False,
            "max_price": "250.25",
            "max_spice_level": 0,
            "skip": 3,
            "limit": 9,
        },
    )

    assert result.is_error is False
    assert "D0001" in result.content[0].text
    assert len(received) == 1
    assert received[0].url.path == "/api/restaurants/R001/menu"
    assert dict(received[0].url.params) == {
        "skip": "3",
        "limit": "9",
        "veg_type": "veg",
        "jain_friendly": "false",
        "max_price": "250.25",
        "max_spice_level": "0",
    }
    assert received[0].headers["authorization"] == authorization


@pytest.mark.anyio
async def test_get_menu_missing_and_malformed_auth_fail_closed(monkeypatch) -> None:
    from mcp_server import server as server_module

    def unexpected_client():
        pytest.fail("Menu API must not be called without a valid bearer header")

    monkeypatch.setattr(server_module, "get_commerce_client", unexpected_client)
    for authorization in (None, "Basic abc", "Bearer", "Bearer token with-space"):
        result = await _call_menu_tool(
            authorization=authorization,
            arguments={"restaurant_id": "R001"},
        )
        assert result.is_error is True
        assert "bearer token" in result.content[0].text.lower()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "arguments",
    [
        {"restaurant_id": "bad"},
        {"restaurant_id": "R001", "veg_type": "pescatarian"},
        {"restaurant_id": "R001", "jain_friendly": "sometimes"},
        {"restaurant_id": "R001", "max_price": -0.01},
        {"restaurant_id": "R001", "max_spice_level": 6},
        {"restaurant_id": "R001", "skip": -1},
        {"restaurant_id": "R001", "limit": 101},
    ],
)
async def test_get_menu_rejects_invalid_arguments_before_commerce_call(
    monkeypatch,
    arguments: dict[str, object],
) -> None:
    from mcp_server import server as server_module

    def unexpected_client():
        pytest.fail("Invalid tool arguments must not reach Commerce API")

    monkeypatch.setattr(server_module, "get_commerce_client", unexpected_client)
    result = await _call_menu_tool(
        authorization="Bearer valid.menu.token",
        arguments=arguments,
    )

    assert result.is_error is True


@pytest.mark.anyio
async def test_get_menu_invalid_token_and_missing_restaurant_are_safe(monkeypatch) -> None:
    from mcp_server import server as server_module

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        if request.headers["authorization"] == "Bearer invalid.menu.token":
            return httpx2.Response(401, json={"detail": "private JWT detail"})
        return httpx2.Response(404, json={"detail": "private restaurant lookup detail"})

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    invalid_token = "Bearer invalid.menu.token"
    unauthorized = await _call_menu_tool(
        authorization=invalid_token,
        arguments={"restaurant_id": "R001"},
    )
    missing_restaurant = await _call_menu_tool(
        authorization="Bearer valid.menu.token",
        arguments={"restaurant_id": "R999"},
    )

    assert unauthorized.is_error is True
    assert "Authentication failed" in unauthorized.content[0].text
    assert "private JWT detail" not in unauthorized.content[0].text
    assert invalid_token not in unauthorized.content[0].text
    assert missing_restaurant.is_error is True
    assert "Restaurant not found" in missing_restaurant.content[0].text
    assert "private restaurant lookup detail" not in missing_restaurant.content[0].text


@pytest.mark.anyio
async def test_get_menu_hides_upstream_http_and_connection_errors(monkeypatch) -> None:
    from mcp_server import server as server_module

    async def failing_commerce_api(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/R500/menu"):
            return httpx2.Response(500, text="private body and password")
        raise httpx2.ConnectError("private host and token", request=request)

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(failing_commerce_api)
        ),
    )
    upstream_error = await _call_menu_tool(
        authorization="Bearer menu-secret",
        arguments={"restaurant_id": "R500"},
    )
    connection_error = await _call_menu_tool(
        authorization="Bearer menu-secret",
        arguments={"restaurant_id": "R001"},
    )

    for result in (upstream_error, connection_error):
        assert result.is_error is True
        assert "private body" not in result.content[0].text
        assert "private host" not in result.content[0].text
        assert "menu-secret" not in result.content[0].text


@pytest.mark.anyio
async def test_get_menu_isolates_concurrent_request_tokens(monkeypatch) -> None:
    from mcp_server import server as server_module
    _configure_grant_verifier(monkeypatch)

    first_token = "Bearer menu.user.one"
    second_token = "Bearer menu.user.two"
    received: list[str] = []

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        authorization = request.headers["authorization"]
        received.append(authorization)
        await asyncio.sleep(0.01)
        return httpx2.Response(
            200,
            json={
                "restaurant": {"id": "R001"},
                "dishes": [{"id": authorization.split()[1]}],
            },
        )

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)

    async def call_with_token(token: str):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            headers={"Authorization": token,
                     "X-Twiggy-Execution-Grant": _test_grant()},
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await session.call_tool("get_menu", {"restaurant_id": "R001"})

    async with test_app.router.lifespan_context(test_app):
        first_result, second_result = await asyncio.gather(
            call_with_token(first_token),
            call_with_token(second_token),
        )

    assert set(received) == {first_token, second_token}
    assert first_result.is_error is False
    assert second_result.is_error is False
    assert "menu.user.one" in first_result.content[0].text
    assert "menu.user.two" in second_result.content[0].text


@pytest.mark.anyio
async def test_add_to_cart_forwards_only_endpoint_fields_and_bearer(monkeypatch) -> None:
    from mcp_server import server as server_module

    received: list[httpx2.Request] = []
    cart = {"id": "cart-1", "status": "active", "items": [], "subtotal": "0.00"}

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        received.append(request)
        return httpx2.Response(200, json=cart)

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    authorization = "bEaReR cart.user.token"
    result = await _call_cart_tool(
        authorization=authorization,
        arguments={"dish_id": "D0001", "quantity": 2},
    )

    assert result.is_error is False
    assert "cart-1" in result.content[0].text
    assert len(received) == 1
    assert received[0].method == "POST"
    assert received[0].url.path == "/api/cart/items"
    assert received[0].read() == b'{"dish_id":"D0001","quantity":2}'
    assert received[0].headers["authorization"] == authorization


@pytest.mark.anyio
@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"dish_id": "bad", "quantity": 1},
        {"dish_id": "D0001", "quantity": 0},
        {"dish_id": "D0001", "quantity": -1},
        {"dish_id": "D0001", "quantity": True},
        {"dish_id": "D0001", "quantity": 1, "user_id": "someone-else"},
    ],
)
async def test_add_to_cart_rejects_invalid_or_extra_arguments(
    monkeypatch,
    arguments: dict[str, object],
) -> None:
    from mcp_server import server as server_module

    def unexpected_client():
        pytest.fail("Invalid or extra tool arguments must not reach Commerce API")

    monkeypatch.setattr(server_module, "get_commerce_client", unexpected_client)
    result = await _call_cart_tool(
        authorization="Bearer valid.cart.token",
        arguments=arguments,
    )

    assert result.is_error is True


@pytest.mark.anyio
async def test_add_to_cart_missing_or_malformed_auth_fails_closed(monkeypatch) -> None:
    from mcp_server import server as server_module

    def unexpected_client():
        pytest.fail("Cart API must not be called without a valid bearer header")

    monkeypatch.setattr(server_module, "get_commerce_client", unexpected_client)
    for authorization in (None, "Basic abc", "Bearer", "Bearer token with-space"):
        result = await _call_cart_tool(
            authorization=authorization,
            arguments={"dish_id": "D0001", "quantity": 1},
        )
        assert result.is_error is True
        assert "bearer token" in result.content[0].text.lower()


@pytest.mark.anyio
async def test_add_to_cart_invalid_token_and_upstream_http_errors_are_safe(monkeypatch) -> None:
    from mcp_server import server as server_module

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        if request.headers["authorization"] == "Bearer invalid.cart.token":
            return httpx2.Response(401, json={"detail": "private JWT detail"})
        return httpx2.Response(422, text="private dietary and allergen details")

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    unauthorized = await _call_cart_tool(
        authorization="Bearer invalid.cart.token",
        arguments={"dish_id": "D0001", "quantity": 1},
    )
    rejected = await _call_cart_tool(
        authorization="Bearer valid.cart.token",
        arguments={"dish_id": "D0001", "quantity": 1},
    )

    assert unauthorized.is_error is True
    assert "Authentication failed" in unauthorized.content[0].text
    assert "private JWT detail" not in unauthorized.content[0].text
    assert "invalid.cart.token" not in unauthorized.content[0].text
    assert rejected.is_error is True
    assert "cart rejected" in rejected.content[0].text.lower()
    assert "private dietary" not in rejected.content[0].text


@pytest.mark.anyio
async def test_add_to_cart_hides_invalid_json_and_connection_failures(monkeypatch) -> None:
    from mcp_server import server as server_module

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        if request.headers["authorization"] == "Bearer invalid-json.token":
            return httpx2.Response(200, text="private response body")
        raise httpx2.ConnectError("private host and token details", request=request)

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    invalid_json = await _call_cart_tool(
        authorization="Bearer invalid-json.token",
        arguments={"dish_id": "D0001", "quantity": 1},
    )
    connection_error = await _call_cart_tool(
        authorization="Bearer connection-secret",
        arguments={"dish_id": "D0001", "quantity": 1},
    )

    assert invalid_json.is_error is True
    assert "invalid cart response" in invalid_json.content[0].text.lower()
    assert "private response body" not in invalid_json.content[0].text
    assert connection_error.is_error is True
    assert "temporarily unavailable" in connection_error.content[0].text
    assert "private host" not in connection_error.content[0].text
    assert "connection-secret" not in connection_error.content[0].text


@pytest.mark.anyio
async def test_add_to_cart_isolates_concurrent_request_tokens(monkeypatch) -> None:
    from mcp_server import server as server_module

    first_token = "Bearer cart.user.one"
    second_token = "Bearer cart.user.two"
    received: list[str] = []

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        authorization = request.headers["authorization"]
        received.append(authorization)
        await asyncio.sleep(0.01)
        return httpx2.Response(
            200,
            json={"id": authorization.split()[1], "status": "active", "items": []},
        )

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)

    async def call_with_token(token: str):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            headers={"Authorization": token},
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await session.call_tool(
                        "add_to_cart", {"dish_id": "D0001", "quantity": 1}
                    )

    async with test_app.router.lifespan_context(test_app):
        first_result, second_result = await asyncio.gather(
            call_with_token(first_token),
            call_with_token(second_token),
        )

    assert set(received) == {first_token, second_token}
    assert first_result.is_error is False
    assert second_result.is_error is False
    assert "cart.user.one" in first_result.content[0].text
    assert "cart.user.two" in second_result.content[0].text


@pytest.mark.anyio
async def test_view_cart_retrieves_full_cart_response(monkeypatch) -> None:
    from mcp_server import server as server_module

    received: list[httpx2.Request] = []
    cart = {
        "id": "cart-1",
        "user_id": "user-1",
        "restaurant_id": "R001",
        "status": "active",
        "version": 3,
        "items": [
            {"id": "item-1", "dish_id": "D0001", "quantity": 2, "unit_price": "125.00"}
        ],
        "created_at": "2026-12-24T10:00:00Z",
        "updated_at": "2026-12-24T10:05:00Z",
        "subtotal": "250.00",
        "validation_warnings": [],
    }

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        received.append(request)
        return httpx2.Response(200, json=cart)

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    authorization = "bEaReR cart.view.token"
    result = await _call_view_cart_tool(authorization=authorization)

    assert result.is_error is False
    assert "cart-1" in result.content[0].text
    assert "250.00" in result.content[0].text
    assert len(received) == 1
    assert received[0].method == "GET"
    assert received[0].url.path == "/api/cart"
    assert received[0].content == b""
    assert received[0].headers["authorization"] == authorization


@pytest.mark.anyio
async def test_view_cart_returns_empty_cart_unchanged(monkeypatch) -> None:
    from mcp_server import server as server_module

    empty_cart = {
        "id": "cart-empty",
        "user_id": "user-empty",
        "restaurant_id": None,
        "status": "active",
        "version": 1,
        "items": [],
        "created_at": "2026-12-24T10:00:00Z",
        "updated_at": "2026-12-24T10:00:00Z",
        "subtotal": "0.00",
        "validation_warnings": [],
    }

    async def commerce_api(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=empty_cart)

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    result = await _call_view_cart_tool(authorization="Bearer empty.cart.token")

    assert result.is_error is False
    assert '"items":[]' in result.content[0].text
    assert '"subtotal":"0.00"' in result.content[0].text


@pytest.mark.anyio
async def test_view_cart_missing_or_malformed_auth_fails_closed(monkeypatch) -> None:
    from mcp_server import server as server_module

    def unexpected_client():
        pytest.fail("Cart retrieval must not reach Commerce without a valid bearer header")

    monkeypatch.setattr(server_module, "get_commerce_client", unexpected_client)
    for authorization in (None, "Basic abc", "Bearer", "Bearer token with-space"):
        result = await _call_view_cart_tool(authorization=authorization)
        assert result.is_error is True
        assert "bearer token" in result.content[0].text.lower()


@pytest.mark.anyio
async def test_view_cart_rejects_extra_arguments_before_commerce_call(monkeypatch) -> None:
    from mcp_server import server as server_module

    def unexpected_client():
        pytest.fail("view_cart must reject all arguments before calling Commerce")

    monkeypatch.setattr(server_module, "get_commerce_client", unexpected_client)
    result = await _call_view_cart_tool(
        authorization="Bearer valid.cart.token",
        arguments={"user_id": "someone-else"},
    )

    assert result.is_error is True
    assert "Unexpected tool argument" in result.content[0].text


@pytest.mark.anyio
async def test_view_cart_invalid_token_and_upstream_http_failure_are_safe(monkeypatch) -> None:
    from mcp_server import server as server_module

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        if request.headers["authorization"] == "Bearer invalid.cart.token":
            return httpx2.Response(401, json={"detail": "private JWT detail"})
        return httpx2.Response(500, text="private database failure")

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    unauthorized = await _call_view_cart_tool(authorization="Bearer invalid.cart.token")
    upstream_error = await _call_view_cart_tool(authorization="Bearer valid.cart.token")

    assert unauthorized.is_error is True
    assert "Authentication failed" in unauthorized.content[0].text
    assert "private JWT detail" not in unauthorized.content[0].text
    assert "invalid.cart.token" not in unauthorized.content[0].text
    assert upstream_error.is_error is True
    assert "temporarily unavailable" in upstream_error.content[0].text
    assert "private database failure" not in upstream_error.content[0].text


@pytest.mark.anyio
async def test_view_cart_hides_invalid_json_and_connection_failures(monkeypatch) -> None:
    from mcp_server import server as server_module

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        if request.headers["authorization"] == "Bearer invalid-json.cart":
            return httpx2.Response(200, text="private response body")
        raise httpx2.ConnectError("private host and token details", request=request)

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    invalid_json = await _call_view_cart_tool(authorization="Bearer invalid-json.cart")
    connection_error = await _call_view_cart_tool(authorization="Bearer connection-secret")

    assert invalid_json.is_error is True
    assert "invalid cart response" in invalid_json.content[0].text.lower()
    assert "private response body" not in invalid_json.content[0].text
    assert connection_error.is_error is True
    assert "temporarily unavailable" in connection_error.content[0].text
    assert "private host" not in connection_error.content[0].text
    assert "connection-secret" not in connection_error.content[0].text


@pytest.mark.anyio
async def test_view_cart_isolates_concurrent_request_tokens(monkeypatch) -> None:
    from mcp_server import server as server_module

    first_token = "Bearer cart.view.user.one"
    second_token = "Bearer cart.view.user.two"
    received: list[str] = []

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        authorization = request.headers["authorization"]
        received.append(authorization)
        await asyncio.sleep(0.01)
        return httpx2.Response(
            200,
            json={"id": authorization.split()[1], "items": [], "subtotal": "0.00"},
        )

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)

    async def call_with_token(token: str):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            headers={"Authorization": token},
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await session.call_tool("view_cart", {})

    async with test_app.router.lifespan_context(test_app):
        first_result, second_result = await asyncio.gather(
            call_with_token(first_token),
            call_with_token(second_token),
        )

    assert set(received) == {first_token, second_token}
    assert first_result.is_error is False
    assert second_result.is_error is False
    assert "cart.view.user.one" in first_result.content[0].text
    assert "cart.view.user.two" in second_result.content[0].text


@pytest.mark.anyio
async def test_preview_order_forwards_exact_request_and_backend_confirmation(monkeypatch) -> None:
    from mcp_server import server as server_module

    received: list[httpx2.Request] = []
    confirmation_id = "d5b109ce-ea89-4b08-ae6a-46a2fbe0c233"
    preview = {
        "restaurant": {"id": "R001", "name": "Bengaluru Veg"},
        "items": [{"dish_id": "D0001", "dish_name": "Dosa", "quantity": 1}],
        "subtotal": "250.00",
        "currency": "INR",
        "requires_explicit_confirmation": False,
        "delivery_latitude": "12.345678901234567",
        "delivery_longitude": "77.123456789012345",
        "confirmation_id": confirmation_id,
        "confirmation_expires_at": "2026-12-24T10:05:00Z",
    }

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        received.append(request)
        return httpx2.Response(200, json=preview)

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    authorization = "bEaReR preview.user.token"
    result = await _call_preview_order_tool(
        authorization=authorization,
        arguments={
            "delivery_latitude": "12.345678901234567",
            "delivery_longitude": "77.123456789012345",
            "high_value_confirmed": True,
        },
    )

    assert result.is_error is False
    assert confirmation_id in result.content[0].text
    assert len(received) == 1
    request = received[0]
    assert request.method == "POST"
    assert request.url.path == "/api/orders/preview"
    assert json.loads(request.read()) == {
        "high_value_confirmed": True,
        "delivery_latitude": "12.345678901234567",
        "delivery_longitude": "77.123456789012345",
    }
    assert request.headers["authorization"] == authorization


@pytest.mark.anyio
async def test_preview_order_rejects_invalid_or_extra_arguments_before_commerce(
    monkeypatch,
) -> None:
    from mcp_server import server as server_module

    def unexpected_client():
        pytest.fail("Invalid or extra preview arguments must not reach Commerce")

    monkeypatch.setattr(server_module, "get_commerce_client", unexpected_client)
    invalid_arguments = [
        {"delivery_latitude": 10},
        {
            "delivery_latitude": 90.01,
            "delivery_longitude": 70,
        },
        {
            "delivery_latitude": 10,
            "delivery_longitude": -180.01,
        },
        {
            "delivery_latitude": 10,
            "delivery_longitude": 70,
            "high_value_confirmed": "maybe",
        },
        {
            "delivery_latitude": 10,
            "delivery_longitude": 70,
            "user_id": "someone-else",
        },
    ]
    for arguments in invalid_arguments:
        result = await _call_preview_order_tool(
            authorization="Bearer valid.preview.token",
            arguments=arguments,
        )
        assert result.is_error is True


@pytest.mark.anyio
async def test_preview_order_missing_malformed_and_invalid_auth_are_safe(monkeypatch) -> None:
    from mcp_server import server as server_module

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        assert request.headers["authorization"] == "Bearer invalid.preview.token"
        return httpx2.Response(401, json={"detail": "private JWT validation details"})

    def unexpected_client():
        pytest.fail("Missing or malformed credentials must fail before Commerce")

    monkeypatch.setattr(server_module, "get_commerce_client", unexpected_client)
    required_body = {"delivery_latitude": 10, "delivery_longitude": 70}
    for authorization in (None, "Basic abc", "Bearer", "Bearer token with-space"):
        result = await _call_preview_order_tool(
            authorization=authorization,
            arguments=required_body,
        )
        assert result.is_error is True
        assert "bearer token" in result.content[0].text.lower()

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    result = await _call_preview_order_tool(
        authorization="Bearer invalid.preview.token",
        arguments=required_body,
    )
    assert result.is_error is True
    assert "Authentication failed" in result.content[0].text
    assert "private JWT validation details" not in result.content[0].text
    assert "invalid.preview.token" not in result.content[0].text


@pytest.mark.anyio
async def test_preview_order_hides_upstream_http_json_and_connection_errors(monkeypatch) -> None:
    from mcp_server import server as server_module

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        authorization = request.headers["authorization"]
        if authorization == "Bearer preview-http-error":
            return httpx2.Response(422, text="private cart and dietary details")
        if authorization == "Bearer preview-invalid-json":
            return httpx2.Response(200, text="private response body")
        raise httpx2.ConnectError("private host and token details", request=request)

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    arguments = {"delivery_latitude": 10, "delivery_longitude": 70}
    http_error = await _call_preview_order_tool(
        authorization="Bearer preview-http-error",
        arguments=arguments,
    )
    invalid_json = await _call_preview_order_tool(
        authorization="Bearer preview-invalid-json",
        arguments=arguments,
    )
    connection_error = await _call_preview_order_tool(
        authorization="Bearer preview-connection-secret",
        arguments=arguments,
    )

    assert http_error.is_error is True
    assert "validation failed" in http_error.content[0].text.lower()
    assert "private cart" not in http_error.content[0].text
    assert invalid_json.is_error is True
    assert "invalid order preview response" in invalid_json.content[0].text.lower()
    assert "private response body" not in invalid_json.content[0].text
    assert connection_error.is_error is True
    assert "temporarily unavailable" in connection_error.content[0].text
    assert "private host" not in connection_error.content[0].text
    assert "preview-connection-secret" not in connection_error.content[0].text


@pytest.mark.anyio
async def test_preview_order_isolates_concurrent_tokens_and_confirmations(monkeypatch) -> None:
    from mcp_server import server as server_module

    first_token = "Bearer preview.user.one"
    second_token = "Bearer preview.user.two"
    received: list[str] = []

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        authorization = request.headers["authorization"]
        received.append(authorization)
        await asyncio.sleep(0.01)
        confirmation_id = (
            "11111111-1111-4111-8111-111111111111"
            if authorization == first_token
            else "22222222-2222-4222-8222-222222222222"
        )
        return httpx2.Response(
            200,
            json={
                "confirmation_id": confirmation_id,
                "restaurant": {"id": "R001"},
                "items": [],
            },
        )

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)

    async def call_with_token(token: str):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            headers={"Authorization": token},
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await session.call_tool(
                        "preview_order",
                        {"delivery_latitude": 10, "delivery_longitude": 70},
                    )

    async with test_app.router.lifespan_context(test_app):
        first_result, second_result = await asyncio.gather(
            call_with_token(first_token),
            call_with_token(second_token),
        )

    assert set(received) == {first_token, second_token}
    assert first_result.is_error is False
    assert second_result.is_error is False
    assert "11111111-1111-4111-8111-111111111111" in first_result.content[0].text
    assert "22222222-2222-4222-8222-222222222222" in second_result.content[0].text


@pytest.mark.anyio
async def test_place_order_forwards_preview_confirmation_unchanged(monkeypatch) -> None:
    from mcp_server import server as server_module
    _configure_grant_verifier(monkeypatch)
    grant = _test_grant()

    confirmation_id = "d5b109ce-ea89-4b08-ae6a-46a2fbe0c233"
    order_id = "fbb0c1a2-1c63-4c1a-830d-4cdb9b3dadcf"
    requests: list[httpx2.Request] = []
    preview_response = {"confirmation_id": confirmation_id, "requires_explicit_confirmation": False}
    order_response = {
        "id": order_id,
        "status": "PLACED",
        "restaurant": {"id": "R001"},
        "items": [],
        "subtotal": "250.00",
        "total": "250.00",
        "currency": "INR",
        "created_at": "2026-12-24T10:00:00Z",
        "eta_minutes": 25,
    }

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if request.url.path == "/api/orders/preview":
            return httpx2.Response(200, json=preview_response)
        return httpx2.Response(201, json=order_response)

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    authorization = "bEaReR place.user.token"
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)
    async with test_app.router.lifespan_context(test_app):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            headers={"Authorization": authorization,
                     "X-Twiggy-Execution-Grant": grant},
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    preview_result = await session.call_tool(
                        "preview_order",
                        {
                            "delivery_latitude": 12.25,
                            "delivery_longitude": 77.5,
                        },
                    )
                    preview_payload = json.loads(preview_result.content[0].text)
                    assert preview_payload["confirmation_id"] == confirmation_id
                    place_result = await session.call_tool(
                        "place_order",
                        {"confirmation_id": preview_payload["confirmation_id"]},
                    )

    assert place_result.is_error is False
    assert order_id in place_result.content[0].text
    assert len(requests) == 2
    assert requests[0].url.path == "/api/orders/preview"
    assert requests[1].method == "POST"
    assert requests[1].url.path == "/api/orders"
    assert json.loads(requests[1].read()) == {"confirmation_id": confirmation_id}
    assert all(request.headers["authorization"] == authorization for request in requests)
    assert requests[1].headers["x-twiggy-execution-grant"] == grant


@pytest.mark.anyio
@pytest.mark.parametrize(
    "arguments",
    [
        {"confirmation_id": "not-a-uuid"},
        {
            "confirmation_id": "d5b109ce-ea89-4b08-ae6a-46a2fbe0c233",
            "user_id": "someone-else",
        },
    ],
)
async def test_place_order_rejects_missing_invalid_or_extra_arguments(
    monkeypatch,
    arguments: dict[str, object],
) -> None:
    from mcp_server import server as server_module
    _configure_grant_verifier(monkeypatch)

    def unexpected_client():
        pytest.fail("Invalid or extra placement arguments must not reach Commerce")

    monkeypatch.setattr(server_module, "get_commerce_client", unexpected_client)
    result = await _call_place_order_tool(
        authorization="Bearer valid.place.token",
        arguments=arguments,
        execution_grant=_test_grant(),
    )

    assert result.is_error is True


@pytest.mark.anyio
async def test_place_order_missing_malformed_and_invalid_auth_are_safe(monkeypatch) -> None:
    from mcp_server import server as server_module
    _configure_grant_verifier(monkeypatch)

    confirmation_id = "d5b109ce-ea89-4b08-ae6a-46a2fbe0c233"

    def unexpected_client():
        pytest.fail("Missing or malformed credentials must fail before Commerce")

    monkeypatch.setattr(server_module, "get_commerce_client", unexpected_client)
    for authorization in (None, "Basic abc", "Bearer", "Bearer token with-space"):
        result = await _call_place_order_tool(
            authorization=authorization,
            arguments={"confirmation_id": confirmation_id},
        )
        assert result.is_error is True
        assert "bearer token" in result.content[0].text.lower()

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, json={"detail": "private JWT detail"})

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    result = await _call_place_order_tool(
        authorization="Bearer invalid.place.token",
        arguments={"confirmation_id": confirmation_id},
        execution_grant=_test_grant(),
    )
    assert result.is_error is True
    assert "Authentication failed" in result.content[0].text
    assert "private JWT detail" not in result.content[0].text
    assert "invalid.place.token" not in result.content[0].text


@pytest.mark.anyio
async def test_place_order_handles_confirmation_and_upstream_errors_safely(monkeypatch) -> None:
    from mcp_server import server as server_module
    _configure_grant_verifier(monkeypatch)

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        confirmation_id = json.loads(request.read())["confirmation_id"]
        if confirmation_id == "00000000-0000-4000-8000-000000000000":
            return httpx2.Response(409, text="private expired confirmation details")
        return httpx2.Response(500, text="private transaction details")

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    invalid_confirmation = await _call_place_order_tool(
        authorization="Bearer valid.place.token",
        arguments={"confirmation_id": "00000000-0000-4000-8000-000000000000"},
        execution_grant=_test_grant(),
    )
    upstream_error = await _call_place_order_tool(
        authorization="Bearer valid.place.token",
        arguments={"confirmation_id": "d5b109ce-ea89-4b08-ae6a-46a2fbe0c233"},
        execution_grant=_test_grant(),
    )

    assert invalid_confirmation.is_error is True
    assert "invalid, expired, used" in invalid_confirmation.content[0].text
    assert "private expired confirmation details" not in invalid_confirmation.content[0].text
    assert upstream_error.is_error is True
    assert "could not be confirmed" in upstream_error.content[0].text
    assert "private transaction details" not in upstream_error.content[0].text


@pytest.mark.anyio
async def test_place_order_hides_invalid_json_and_connection_failure_without_retry(
    monkeypatch,
) -> None:
    from mcp_server import server as server_module
    _configure_grant_verifier(monkeypatch)

    requests: list[httpx2.Request] = []

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if request.headers["authorization"] == "Bearer invalid-json.place":
            return httpx2.Response(201, text="private order response body")
        raise httpx2.ConnectError("private host and token details", request=request)

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    arguments = {"confirmation_id": "d5b109ce-ea89-4b08-ae6a-46a2fbe0c233"}
    invalid_json = await _call_place_order_tool(
        authorization="Bearer invalid-json.place",
        arguments=arguments,
        execution_grant=_test_grant(),
    )
    connection_error = await _call_place_order_tool(
        authorization="Bearer connection-secret",
        arguments=arguments,
        execution_grant=_test_grant(),
    )

    assert invalid_json.is_error is True
    assert "invalid order response" in invalid_json.content[0].text.lower()
    assert "private order response body" not in invalid_json.content[0].text
    assert connection_error.is_error is True
    assert "could not be confirmed" in connection_error.content[0].text
    assert "private host" not in connection_error.content[0].text
    assert "connection-secret" not in connection_error.content[0].text
    assert len(requests) == 2


@pytest.mark.anyio
async def test_place_order_isolates_concurrent_request_tokens(monkeypatch) -> None:
    from mcp_server import server as server_module
    _configure_grant_verifier(monkeypatch)

    first_token = "Bearer place.user.one"
    second_token = "Bearer place.user.two"
    received: list[tuple[str, str]] = []

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        authorization = request.headers["authorization"]
        confirmation_id = json.loads(request.read())["confirmation_id"]
        received.append((authorization, confirmation_id))
        await asyncio.sleep(0.01)
        order_id = (
            "11111111-1111-4111-8111-111111111111"
            if authorization == first_token
            else "22222222-2222-4222-8222-222222222222"
        )
        return httpx2.Response(201, json={"id": order_id, "confirmation_seen": confirmation_id})

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)

    async def call_with_token(token: str, confirmation_id: str):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            headers={"Authorization": token, "X-Twiggy-Execution-Grant": _test_grant()},
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await session.call_tool("place_order", {"confirmation_id": confirmation_id})

    first_confirmation = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    second_confirmation = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    async with test_app.router.lifespan_context(test_app):
        first_result, second_result = await asyncio.gather(
            call_with_token(first_token, first_confirmation),
            call_with_token(second_token, second_confirmation),
        )

    assert set(received) == {
        (first_token, first_confirmation),
        (second_token, second_confirmation),
    }
    assert first_result.is_error is False
    assert second_result.is_error is False
    assert "11111111-1111-4111-8111-111111111111" in first_result.content[0].text
    assert "22222222-2222-4222-8222-222222222222" in second_result.content[0].text


@pytest.mark.anyio
async def test_track_order_forwards_exact_endpoint_and_returns_response(monkeypatch) -> None:
    from mcp_server import server as server_module

    order_id = "d5b109ce-ea89-4b08-ae6a-46a2fbe0c233"
    tracking = {
        "id": order_id,
        "status": "PREPARING",
        "restaurant": {"id": "R001", "name": "Bengaluru Veg"},
        "items": [{"dish_id": "D0001", "dish_name_snapshot": "Dosa", "quantity": 1}],
        "subtotal": "250.00",
        "delivery_fee": "0.00",
        "tax": "0.00",
        "total": "250.00",
        "currency": "INR",
        "created_at": "2026-12-24T10:00:00Z",
        "updated_at": "2026-12-24T10:02:00Z",
        "eta_minutes": 18,
    }
    received: list[httpx2.Request] = []

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        received.append(request)
        return httpx2.Response(200, json=tracking)

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    authorization = "bEaReR tracking.user.token"
    result = await _call_track_order_tool(
        authorization=authorization,
        arguments={"order_id": order_id},
    )

    assert result.is_error is False
    assert order_id in result.content[0].text
    assert "PREPARING" in result.content[0].text
    assert "18" in result.content[0].text
    assert len(received) == 1
    assert received[0].method == "GET"
    assert received[0].url.path == f"/api/orders/{order_id}"
    assert received[0].headers["authorization"] == authorization


@pytest.mark.anyio
@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"order_id": "not-a-uuid"},
        {"order_id": "d5b109ce-ea89-4b08-ae6a-46a2fbe0c233", "user_id": "someone-else"},
    ],
)
async def test_track_order_rejects_invalid_or_extra_arguments_before_commerce(
    monkeypatch,
    arguments: dict[str, object],
) -> None:
    from mcp_server import server as server_module

    def unexpected_client():
        pytest.fail("Invalid or extra tracking arguments must not reach Commerce")

    monkeypatch.setattr(server_module, "get_commerce_client", unexpected_client)
    result = await _call_track_order_tool(
        authorization="Bearer valid.tracking.token",
        arguments=arguments,
    )

    assert result.is_error is True


@pytest.mark.anyio
async def test_track_order_missing_malformed_and_invalid_auth_are_safe(monkeypatch) -> None:
    from mcp_server import server as server_module

    order_id = "d5b109ce-ea89-4b08-ae6a-46a2fbe0c233"

    def unexpected_client():
        pytest.fail("Missing or malformed credentials must fail before Commerce")

    monkeypatch.setattr(server_module, "get_commerce_client", unexpected_client)
    for authorization in (None, "Basic abc", "Bearer", "Bearer token with-space"):
        result = await _call_track_order_tool(
            authorization=authorization,
            arguments={"order_id": order_id},
        )
        assert result.is_error is True
        assert "bearer token" in result.content[0].text.lower()

    async def commerce_api(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, json={"detail": "private JWT details"})

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    result = await _call_track_order_tool(
        authorization="Bearer invalid.tracking.token",
        arguments={"order_id": order_id},
    )
    assert result.is_error is True
    assert "Authentication failed" in result.content[0].text
    assert "private JWT details" not in result.content[0].text
    assert "invalid.tracking.token" not in result.content[0].text


@pytest.mark.anyio
async def test_track_order_hides_upstream_http_json_and_connection_errors(monkeypatch) -> None:
    from mcp_server import server as server_module

    requests: list[httpx2.Request] = []

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if request.url.path.endswith("/404"):
            return httpx2.Response(404, text="private order ownership details")
        if request.url.path.endswith("/500"):
            return httpx2.Response(500, text="private database details")
        if request.url.path.endswith("/201"):
            return httpx2.Response(200, text="private response body")
        raise httpx2.ConnectError("private host and token details", request=request)

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    error_results = []
    for order_id in ("404", "500", "201", "001"):
        error_results.append(
            await _call_track_order_tool(
                authorization="Bearer tracking-secret",
                arguments={"order_id": f"00000000-0000-4000-8000-000000000{order_id}"},
            )
        )

    assert all(result.is_error for result in error_results)
    combined = " ".join(result.content[0].text for result in error_results)
    assert "private order ownership details" not in combined
    assert "private database details" not in combined
    assert "private response body" not in combined
    assert "private host" not in combined
    assert "tracking-secret" not in combined
    assert len(requests) == 4


@pytest.mark.anyio
async def test_track_order_isolates_concurrent_tokens_and_responses(monkeypatch) -> None:
    from mcp_server import server as server_module

    first_token = "Bearer tracking.user.one"
    second_token = "Bearer tracking.user.two"
    first_id = "11111111-1111-4111-8111-111111111111"
    second_id = "22222222-2222-4222-8222-222222222222"
    received: list[tuple[str, str]] = []

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        authorization = request.headers["authorization"]
        order_id = request.url.path.rsplit("/", 1)[-1]
        received.append((authorization, order_id))
        await asyncio.sleep(0.01)
        return httpx2.Response(200, json={"id": order_id, "status": "ACCEPTED"})

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)

    async def call_with_token(token: str, order_id: str):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            headers={"Authorization": token},
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await session.call_tool("track_order", {"order_id": order_id})

    async with test_app.router.lifespan_context(test_app):
        first_result, second_result = await asyncio.gather(
            call_with_token(first_token, first_id),
            call_with_token(second_token, second_id),
        )

    assert set(received) == {(first_token, first_id), (second_token, second_id)}
    assert first_result.is_error is False
    assert second_result.is_error is False
    assert first_id in first_result.content[0].text
    assert second_id in second_result.content[0].text


@pytest.mark.anyio
async def test_cancel_order_forwards_exact_endpoint_and_returns_response_unchanged(monkeypatch) -> None:
    from mcp_server import server as server_module

    order_id = "d5b109ce-ea89-4b08-ae6a-46a2fbe0c233"
    cancellation = {
        "id": order_id,
        "status": "CANCELLED",
        "restaurant": {"id": "R001", "name": "Bengaluru Veg"},
        "items": [{"dish_id": "D0001", "dish_name_snapshot": "Dosa", "quantity": 1}],
        "subtotal": "250.00",
        "delivery_fee": "0.00",
        "tax": "0.00",
        "total": "250.00",
        "currency": "INR",
        "created_at": "2026-12-24T10:00:00Z",
        "updated_at": "2026-12-24T10:02:00Z",
        "eta_minutes": None,
    }
    received: list[httpx2.Request] = []

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        received.append(request)
        return httpx2.Response(200, json=cancellation)

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    authorization = "bEaReR cancel.user.token"
    result = await _call_cancel_order_tool(
        authorization=authorization,
        arguments={"order_id": order_id},
    )

    assert result.is_error is False
    assert json.loads(result.content[0].text) == cancellation
    assert len(received) == 1
    assert received[0].method == "POST"
    assert received[0].url.path == f"/api/orders/{order_id}/cancel"
    assert received[0].headers["authorization"] == authorization
    assert received[0].content == b""


@pytest.mark.anyio
@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"order_id": "not-a-uuid"},
        {"order_id": "d5b109ce-ea89-4b08-ae6a-46a2fbe0c233", "user_id": "someone-else"},
        {"order_id": "d5b109ce-ea89-4b08-ae6a-46a2fbe0c233", "reason": "changed mind"},
    ],
)
async def test_cancel_order_rejects_invalid_or_extra_arguments_before_commerce(
    monkeypatch,
    arguments: dict[str, object],
) -> None:
    from mcp_server import server as server_module

    def unexpected_client():
        pytest.fail("Invalid or extra cancellation arguments must not reach Commerce")

    monkeypatch.setattr(server_module, "get_commerce_client", unexpected_client)
    result = await _call_cancel_order_tool(
        authorization="Bearer valid.cancel.token",
        arguments=arguments,
    )

    assert result.is_error is True


@pytest.mark.anyio
async def test_cancel_order_authentication_fails_closed_and_hides_invalid_token_details(
    monkeypatch,
) -> None:
    from mcp_server import server as server_module

    order_id = "d5b109ce-ea89-4b08-ae6a-46a2fbe0c233"

    def unexpected_client():
        pytest.fail("Missing or malformed credentials must fail before Commerce")

    monkeypatch.setattr(server_module, "get_commerce_client", unexpected_client)
    for authorization in (None, "Basic abc", "Bearer", "Bearer token with-space"):
        result = await _call_cancel_order_tool(
            authorization=authorization,
            arguments={"order_id": order_id},
        )
        assert result.is_error is True
        assert "bearer token" in result.content[0].text.lower()

    async def unauthorized(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, json={"detail": "private expired JWT"})

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(unauthorized)
        ),
    )
    result = await _call_cancel_order_tool(
        authorization="Bearer invalid.expired.cancel.token",
        arguments={"order_id": order_id},
    )
    assert result.is_error is True
    assert "Authentication failed" in result.content[0].text
    assert "private expired JWT" not in result.content[0].text
    assert "invalid.expired.cancel.token" not in result.content[0].text


@pytest.mark.anyio
async def test_cancel_order_safely_handles_business_http_json_and_connection_failures(
    monkeypatch,
) -> None:
    from mcp_server import server as server_module

    requests: list[httpx2.Request] = []

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        order_path_id = request.url.path.split("/")[-2]
        if order_path_id.endswith("409"):
            return httpx2.Response(409, json={"detail": {
                "code": "order_cannot_be_cancelled",
                "message": "Orders can only be cancelled while status is PLACED",
                "current_status": "PREPARING",
            }})
        if order_path_id.endswith("500"):
            return httpx2.Response(500, text="private database traceback")
        if order_path_id.endswith("201"):
            return httpx2.Response(200, text="private invalid response body")
        raise httpx2.ConnectError("private host and bearer token details", request=request)

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    results = []
    for suffix in ("409", "500", "201", "001"):
        order_id = f"00000000-0000-4000-8000-000000000{suffix}"
        results.append(
            await _call_cancel_order_tool(
                authorization="Bearer cancel-secret",
                arguments={"order_id": order_id},
            )
        )

    assert results[0].is_error is False
    assert results[0].structured_content == {
        "error_code": "cancellation_ineligible", "status": "PREPARING"
    }
    assert all(result.is_error for result in results[1:])
    combined = " ".join(result.content[0].text for result in results)
    for private_detail in (
        "private current order status",
        "private database traceback",
        "private invalid response body",
        "private host",
        "cancel-secret",
    ):
        assert private_detail not in combined
    assert len(requests) == 4  # One attempt per invocation; cancellation is never retried.


@pytest.mark.anyio
async def test_cancel_order_only_returns_typed_ineligibility_for_exact_commerce_contract(monkeypatch) -> None:
    from mcp_server import server as server_module

    responses = [
        httpx2.Response(409, json={"detail": {
            "code": "order_cannot_be_cancelled", "current_status": "ACCEPTED",
            "message": "Orders can only be cancelled while status is PLACED",
        }}),
        httpx2.Response(409, json={"detail": {
            "code": "other_conflict", "current_status": "ACCEPTED",
        }}),
        httpx2.Response(409, json={"detail": {
            "code": "order_cannot_be_cancelled", "current_status": "private status",
        }}),
        httpx2.Response(409, text="private Commerce detail"),
    ]

    async def commerce_api(_request: httpx2.Request) -> httpx2.Response:
        return responses.pop(0)

    monkeypatch.setattr(
        server_module, "get_commerce_client",
        lambda: CommerceAPIClient("http://commerce.test", transport=httpx2.MockTransport(commerce_api)),
    )
    results = [await _call_cancel_order_tool(
        authorization="Bearer cancel-secret",
        arguments={"order_id": "d5b109ce-ea89-4b08-ae6a-46a2fbe0c233"},
    ) for _ in range(4)]
    assert results[0].is_error is False
    assert results[0].structured_content == {"error_code": "cancellation_ineligible", "status": "ACCEPTED"}
    assert all(result.is_error for result in results[1:])
    assert "private" not in " ".join(block.text for result in results for block in result.content)


@pytest.mark.anyio
async def test_cancel_order_unknown_and_forbidden_responses_do_not_disclose_order_details(monkeypatch) -> None:
    from mcp_server import server as server_module

    responses = [
        httpx2.Response(404, json={"detail": "private owner/order metadata"}),
        httpx2.Response(403, json={"detail": "private grant and owner metadata"}),
    ]

    async def commerce_api(_request: httpx2.Request) -> httpx2.Response:
        return responses.pop(0)

    monkeypatch.setattr(
        server_module, "get_commerce_client",
        lambda: CommerceAPIClient("http://commerce.test", transport=httpx2.MockTransport(commerce_api)),
    )
    results = [await _call_cancel_order_tool(
        authorization="Bearer cancel-secret",
        arguments={"order_id": "d5b109ce-ea89-4b08-ae6a-46a2fbe0c233"},
    ) for _ in range(2)]
    assert all(result.is_error for result in results)
    joined = " ".join(block.text for result in results for block in result.content)
    assert "private" not in joined
    assert "cancel-secret" not in joined


@pytest.mark.anyio
async def test_cancel_order_isolates_concurrent_tokens_and_responses(monkeypatch) -> None:
    from mcp_server import server as server_module

    first_token = "Bearer cancel.user.one"
    second_token = "Bearer cancel.user.two"
    first_id = "11111111-1111-4111-8111-111111111111"
    second_id = "22222222-2222-4222-8222-222222222222"
    received: list[tuple[str, str]] = []

    async def commerce_api(request: httpx2.Request) -> httpx2.Response:
        authorization = request.headers["authorization"]
        order_id = request.url.path.split("/")[-2]
        received.append((authorization, order_id))
        await asyncio.sleep(0.01)
        return httpx2.Response(200, json={"id": order_id, "status": "CANCELLED"})

    monkeypatch.setattr(
        server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient(
            "http://commerce.test", transport=httpx2.MockTransport(commerce_api)
        ),
    )
    test_app = create_app()
    transport = httpx2.ASGITransport(app=test_app)

    async def call_with_token(token: str, order_id: str):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            headers={"Authorization": token},
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await session.call_tool("cancel_order", {"order_id": order_id})

    async with test_app.router.lifespan_context(test_app):
        first_result, second_result = await asyncio.gather(
            call_with_token(first_token, first_id),
            call_with_token(second_token, second_id),
        )

    assert set(received) == {(first_token, first_id), (second_token, second_id)}
    assert first_result.is_error is False
    assert second_result.is_error is False
    assert json.loads(first_result.content[0].text) == {"id": first_id, "status": "CANCELLED"}
    assert json.loads(second_result.content[0].text) == {"id": second_id, "status": "CANCELLED"}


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



@pytest.mark.anyio
async def test_place_order_requires_execution_grant_even_with_valid_customer_auth(monkeypatch) -> None:
    from mcp_server import server as server_module

    def unexpected_client():
        pytest.fail("Placement without an execution grant must not reach Commerce")

    monkeypatch.setattr(server_module, "get_commerce_client", unexpected_client)
    result = await _call_place_order_tool(
        authorization="Bearer valid.place.token",
        arguments={"confirmation_id": "d5b109ce-ea89-4b08-ae6a-46a2fbe0c233"},
    )
    assert result.is_error is True
    assert "execution authorization" in result.content[0].text.lower()
