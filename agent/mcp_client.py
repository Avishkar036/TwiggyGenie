"""Request-scoped MCP client helpers for authenticated tool invocations."""

from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult

from agent.execution_grant_context import (
    EXECUTION_GRANT_HEADER,
    execution_grant_for_mcp_url,
)
from agent.logging_security import install_mcp_streamable_http_log_filter


install_mcp_streamable_http_log_filter()


class MCPClientError(RuntimeError):
    """Safe error raised when an MCP invocation cannot be completed."""


class MCPClientArgumentError(ValueError):
    """Raised when the agent client receives an unsafe tool argument."""


def _validate_authorization(authorization: str) -> None:
    if not isinstance(authorization, str):
        raise MCPClientArgumentError("A valid bearer Authorization header is required.")
    scheme, separator, token = authorization.partition(" ")
    if (
        not separator
        or scheme.lower() != "bearer"
        or not token
        or token.strip() != token
        or any(character.isspace() for character in token)
    ):
        raise MCPClientArgumentError("A valid bearer Authorization header is required.")


def validate_mcp_url(mcp_url: str) -> None:
    """Reject endpoint URLs that could carry credentials or malformed hosts."""
    if not isinstance(mcp_url, str) or not mcp_url or any(char.isspace() for char in mcp_url):
        raise MCPClientArgumentError("A valid MCP HTTP or HTTPS URL is required.")
    try:
        parsed = urlsplit(mcp_url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        raise MCPClientArgumentError("A valid MCP HTTP or HTTPS URL is required.") from None

    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not parsed.netloc
        or not hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.netloc.endswith(":")
        or parsed.query
        or parsed.fragment
        or "?" in mcp_url
        or "#" in mcp_url
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise MCPClientArgumentError("A valid MCP HTTP or HTTPS URL is required.")

    try:
        hostname.encode("idna").decode("ascii")
    except UnicodeError:
        raise MCPClientArgumentError("A valid MCP HTTP or HTTPS URL is required.") from None

    if ":" in hostname:
        # A colon in a parsed hostname indicates IPv6; urlsplit validates its brackets,
        # and ipaddress rejects malformed IPv6 literals.
        import ipaddress

        try:
            ipaddress.IPv6Address(hostname)
        except ipaddress.AddressValueError:
            raise MCPClientArgumentError("A valid MCP HTTP or HTTPS URL is required.") from None

    else:
        ascii_hostname = hostname.encode("idna").decode("ascii").rstrip(".")
        labels = ascii_hostname.split(".")
        if (
            not ascii_hostname
            or len(ascii_hostname) > 253
            or any(
                not label
                or len(label) > 63
                or not label[0].isalnum()
                or not label[-1].isalnum()
                or any(not (character.isalnum() or character == "-") for character in label)
                for label in labels
            )
        ):
            raise MCPClientArgumentError("A valid MCP HTTP or HTTPS URL is required.")


# Backwards-compatible private name retained for existing tests and callers.
_validate_mcp_url = validate_mcp_url


async def call_mcp_tool(
    mcp_url: str,
    authorization: str,
    tool_name: str,
    arguments: Mapping[str, Any] | None = None,
    *,
    transport: httpx2.AsyncBaseTransport | None = None,
) -> CallToolResult:
    """Initialize a fresh authenticated MCP session and invoke one tool once.

    The optional transport is intended for tests. The bearer value is attached only
    to this invocation's HTTP client and is never stored on module or client state.
    """
    validate_mcp_url(mcp_url)
    _validate_authorization(authorization)
    tool_arguments = dict(arguments or {})
    if "user_id" in tool_arguments:
        raise MCPClientArgumentError("user_id cannot be supplied as an identity argument.")

    request_headers = {"Authorization": authorization}
    execution_grant = execution_grant_for_mcp_url(mcp_url)
    if execution_grant is not None:
        request_headers[EXECUTION_GRANT_HEADER] = execution_grant

    try:
        async with httpx2.AsyncClient(
            headers=request_headers,
            timeout=10,
            transport=transport,
            follow_redirects=False,
        ) as http_client:
            async with streamable_http_client(
                mcp_url,
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await session.call_tool(tool_name, tool_arguments)
    except Exception:
        # Transport/SDK errors can contain request metadata. Suppress their details.
        raise MCPClientError("MCP tool invocation failed.") from None
