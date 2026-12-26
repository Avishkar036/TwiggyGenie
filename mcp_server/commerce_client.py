"""Request-scoped HTTP boundary to the authenticated Commerce API.

This module deliberately has no database access and does not retain bearer tokens.
Future MCP tools must pass the Authorization header from their current request to
``request``; the Commerce API remains responsible for validating identity.
"""

from collections.abc import Mapping
from typing import Any

import httpx2


class MissingBearerCredentialsError(PermissionError):
    """Raised when a Commerce API call has no valid incoming bearer credential."""


def extract_bearer_authorization(headers: Mapping[str, str]) -> str:
    """Return the unchanged Authorization header value if it is a bearer token."""
    authorization = headers.get("authorization")
    if authorization is None:
        authorization = headers.get("Authorization")
    if not isinstance(authorization, str):
        raise MissingBearerCredentialsError("A bearer token is required")

    scheme, separator, token = authorization.partition(" ")
    if (
        not separator
        or scheme.lower() != "bearer"
        or not token
        or token.strip() != token
        or any(character.isspace() for character in token)
    ):
        raise MissingBearerCredentialsError("A valid bearer token is required")
    return authorization


class CommerceAPIClient:
    """Small stateless client for authenticated Commerce API requests."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 10.0,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._transport = transport

    async def request(
        self,
        method: str,
        path: str,
        *,
        authorization: str | None,
        execution_grant: str | None = None,
        params: Mapping[str, Any] | None = None,
        json: Any = None,
    ) -> httpx2.Response:
        """Call one fixed Commerce API path with this request's bearer header."""
        bearer = extract_bearer_authorization(
            {"authorization": authorization} if authorization is not None else {}
        )
        if not path.startswith("/api/") or path.startswith("//"):
            raise ValueError("Commerce API paths must be absolute /api/ paths")

        # A new request carries the credential; it is never installed as a client
        # default or retained in a shared mutable header collection.
        async with httpx2.AsyncClient(
            timeout=self._timeout_seconds,
            transport=self._transport,
            follow_redirects=False,
        ) as client:
            headers = {"Authorization": bearer}
            if execution_grant is not None:
                if (
                    not isinstance(execution_grant, str)
                    or not execution_grant
                    or any(character.isspace() for character in execution_grant)
                ):
                    raise ValueError("Execution authorization is invalid")
                headers["X-Twiggy-Execution-Grant"] = execution_grant
            return await client.request(
                method,
                f"{self._base_url}{path}",
                headers=headers,
                params=params,
                json=json,
            )

