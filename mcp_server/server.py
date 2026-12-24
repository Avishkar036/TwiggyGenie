"""Official MCP SDK server over Streamable HTTP."""

from decimal import Decimal
from typing import Any, Annotated

import httpx2
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field
from starlette.requests import Request
from starlette.responses import JSONResponse

from mcp_server.commerce_client import (
    CommerceAPIClient,
    MissingBearerCredentialsError,
    extract_bearer_authorization,
)
from mcp_server.config import Settings


def get_commerce_client() -> CommerceAPIClient:
    """Build a client without storing request credentials in server state."""
    settings = Settings.from_environment()
    return CommerceAPIClient(settings.commerce_api_base_url)


def create_app():
    """Build an MCP ASGI app; a fresh server instance supports isolated tests."""
    mcp_server = MCPServer(name="Twiggy Genie MCP", version="0.1.0")

    @mcp_server.tool(
        name="search_restaurants",
        description=(
            "Search restaurants through Twiggy Genie's authenticated Commerce API. "
            "Optional filters are city, cuisine, vegetarian availability, and minimum "
            "rating. Use skip and limit for pagination; limit is at most 100. "
            "Authentication comes from the caller's bearer token, never from a user ID."
        ),
    )
    async def search_restaurants(
        ctx: Context,
        city: Annotated[
            str | None,
            Field(min_length=1, max_length=80, pattern=r".*\S.*"),
        ] = None,
        cuisine: Annotated[
            str | None,
            Field(min_length=1, max_length=80, pattern=r".*\S.*"),
        ] = None,
        veg_available: bool | None = None,
        min_rating: Annotated[Decimal | None, Field(ge=0, le=5, allow_inf_nan=False)] = None,
        skip: Annotated[int, Field(ge=0)] = 0,
        limit: Annotated[int, Field(ge=1, le=100)] = 20,
    ) -> list[dict[str, Any]]:
        """Return restaurants matching supported Commerce API filters."""
        try:
            authorization = extract_bearer_authorization(ctx.headers or {})
        except MissingBearerCredentialsError:
            raise ToolError("Authentication required. Provide a valid bearer token.") from None

        params: dict[str, str | int | float | Decimal | bool] = {
            "skip": skip,
            "limit": limit,
        }
        for key, value in (
            ("city", city),
            ("cuisine", cuisine),
            ("veg_available", veg_available),
            ("min_rating", min_rating),
        ):
            if value is not None:
                params[key] = value

        try:
            response = await get_commerce_client().request(
                "GET",
                "/api/restaurants",
                authorization=authorization,
                params=params,
            )
        except httpx2.HTTPError:
            raise ToolError("Restaurant search is temporarily unavailable.") from None

        if response.status_code == 401:
            raise ToolError("Authentication failed. Provide a valid bearer token.")
        if response.status_code == 403:
            raise ToolError("You are not authorized to search restaurants.")
        if response.status_code == 422:
            raise ToolError("One or more restaurant search filters are invalid.")
        if response.status_code >= 500:
            raise ToolError("Restaurant search is temporarily unavailable.")
        if response.status_code >= 400:
            raise ToolError(f"Restaurant search was rejected (HTTP {response.status_code}).")

        try:
            payload = response.json()
        except (ValueError, TypeError) as exc:
            raise ToolError("Commerce API returned an invalid restaurant response.") from exc
        if not isinstance(payload, list) or any(not isinstance(item, dict) for item in payload):
            raise ToolError("Commerce API returned an invalid restaurant response.")
        return payload

    @mcp_server.custom_route("/health", methods=["GET"], name="health")
    async def health_check(_request: Request) -> JSONResponse:
        """Public process health endpoint; no authentication is required."""
        return JSONResponse({"status": "ok"})

    return mcp_server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
    )


app = create_app()

