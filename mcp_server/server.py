"""Official MCP SDK server over Streamable HTTP."""

from decimal import Decimal
from typing import Any, Annotated, Literal
from uuid import UUID

import httpx2
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import Field
from starlette.requests import Request
from starlette.responses import JSONResponse

from agent.execution_grant_context import EXECUTION_GRANT_HEADER
from backend.app.services.execution_grants import (
    ExecutionGrantError,
    verify_execution_grant,
)
from mcp_server.commerce_client import (
    CommerceAPIClient,
    MissingBearerCredentialsError,
    extract_bearer_authorization,
)
from mcp_server.config import Settings


_TOOL_ARGUMENTS = {
    "search_restaurants": {
        "city",
        "cuisine",
        "veg_available",
        "min_rating",
        "skip",
        "limit",
    },
    "get_menu": {
        "restaurant_id",
        "veg_type",
        "jain_friendly",
        "max_price",
        "max_spice_level",
        "skip",
        "limit",
    },
    "add_to_cart": {"dish_id", "quantity"},
    "view_cart": set(),
    "preview_order": {
        "delivery_latitude",
        "delivery_longitude",
        "high_value_confirmed",
    },
    "place_order": {"confirmation_id"},
    "track_order": {"order_id"},
    "cancel_order": {"order_id"},
}


class StrictMCPServer(MCPServer):
    """Reject unknown tool arguments instead of letting schema parsing ignore them."""

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        context: Context | None = None,
    ):
        if context is not None:
            _verify_optional_execution_grant(context.headers or {})
        allowed = _TOOL_ARGUMENTS.get(name)
        if allowed is not None and set(arguments) - allowed:
            raise ToolError("Unexpected tool argument.")
        return await super().call_tool(name, arguments, context)


def _verify_optional_execution_grant(headers: Any) -> None:
    """Validate a supplied grant; absent grants keep the documented legacy path."""
    matches = [
        value
        for key, value in headers.items()
        if isinstance(key, str) and key.lower() == EXECUTION_GRANT_HEADER.lower()
    ]
    if not matches:
        return
    if len(matches) != 1 or not isinstance(matches[0], str) or not matches[0]:
        raise ToolError("Execution authorization is invalid.")
    try:
        verify_execution_grant(matches[0], settings=Settings.from_environment())
    except (ExecutionGrantError, ValueError):
        raise ToolError("Execution authorization is invalid or expired.") from None
    except Exception:
        # Keep malformed configuration and decoder failures out of MCP responses.
        raise ToolError("Execution authorization is unavailable.") from None


def _execution_grant_request_kwargs(context: Context) -> dict[str, str]:
    """Forward only the current MCP request's verified grant to Commerce."""
    matches = [
        value
        for key, value in (context.headers or {}).items()
        if isinstance(key, str) and key.lower() == EXECUTION_GRANT_HEADER.lower()
    ]
    if not matches:
        return {}
    if len(matches) != 1 or not isinstance(matches[0], str) or not matches[0]:
        raise ToolError("Execution authorization is invalid.")
    return {"execution_grant": matches[0]}


def get_commerce_client() -> CommerceAPIClient:
    """Build a client without storing request credentials in server state."""
    settings = Settings.from_environment()
    return CommerceAPIClient(settings.commerce_api_base_url)


def create_app():
    """Build an MCP ASGI app; a fresh server instance supports isolated tests."""
    mcp_server = StrictMCPServer(name="Twiggy Genie MCP", version="0.1.0")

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
                **_execution_grant_request_kwargs(ctx),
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

    @mcp_server.tool(
        name="get_menu",
        description=(
            "Get one restaurant's menu through Twiggy Genie's authenticated Commerce API. "
            "You may filter by dish type, Jain-friendly flag, maximum price, or maximum "
            "spice level, and paginate with skip and limit. This tool only forwards menu "
            "filters; the Commerce API remains authoritative for dietary and allergen rules."
        ),
    )
    async def get_menu(
        ctx: Context,
        restaurant_id: Annotated[str, Field(min_length=4, max_length=4, pattern=r"^R[0-9]{3}$")],
        veg_type: Literal["veg", "egg", "nonveg"] | None = None,
        jain_friendly: bool | None = None,
        max_price: Annotated[Decimal | None, Field(ge=0)] = None,
        max_spice_level: Annotated[int | None, Field(ge=0, le=5)] = None,
        skip: Annotated[int, Field(ge=0)] = 0,
        limit: Annotated[int, Field(ge=1, le=100)] = 20,
    ) -> dict[str, Any]:
        """Return a restaurant summary with a filtered and paginated menu page."""
        try:
            authorization = extract_bearer_authorization(ctx.headers or {})
        except MissingBearerCredentialsError:
            raise ToolError("Authentication required. Provide a valid bearer token.") from None

        params: dict[str, str | int | Decimal | bool] = {"skip": skip, "limit": limit}
        for key, value in (
            ("veg_type", veg_type),
            ("jain_friendly", jain_friendly),
            ("max_price", max_price),
            ("max_spice_level", max_spice_level),
        ):
            if value is not None:
                params[key] = value

        try:
            response = await get_commerce_client().request(
                "GET",
                f"/api/restaurants/{restaurant_id}/menu",
                authorization=authorization,
                **_execution_grant_request_kwargs(ctx),
                params=params,
            )
        except httpx2.HTTPError:
            raise ToolError("Menu retrieval is temporarily unavailable.") from None

        if response.status_code == 401:
            raise ToolError("Authentication failed. Provide a valid bearer token.")
        if response.status_code == 403:
            raise ToolError("You are not authorized to view this menu.")
        if response.status_code == 404:
            raise ToolError("Restaurant not found.")
        if response.status_code == 422:
            raise ToolError("One or more menu filters are invalid.")
        if response.status_code >= 500:
            raise ToolError("Menu retrieval is temporarily unavailable.")
        if response.status_code >= 400:
            raise ToolError(f"Menu retrieval was rejected (HTTP {response.status_code}).")

        try:
            payload = response.json()
        except (ValueError, TypeError):
            raise ToolError("Commerce API returned an invalid menu response.") from None
        if (
            not isinstance(payload, dict)
            or not isinstance(payload.get("restaurant"), dict)
            or not isinstance(payload.get("dishes"), list)
            or any(not isinstance(dish, dict) for dish in payload["dishes"])
        ):
            raise ToolError("Commerce API returned an invalid menu response.")
        return payload

    @mcp_server.tool(
        name="add_to_cart",
        description=(
            "Add a dish to the authenticated user's active cart through the Commerce API. "
            "Provide only the catalog dish_id and a positive integer quantity. The API "
            "determines the user from the bearer token and enforces cart, price, dietary, "
            "allergen, and restaurant consistency rules."
        ),
    )
    async def add_to_cart(
        ctx: Context,
        dish_id: Annotated[str, Field(min_length=5, max_length=5, pattern=r"^D[0-9]{4}$")],
        quantity: Annotated[int, Field(gt=0, strict=True)],
    ) -> dict[str, Any]:
        """Add a catalog dish using server-side price and cart validation."""
        try:
            authorization = extract_bearer_authorization(ctx.headers or {})
        except MissingBearerCredentialsError:
            raise ToolError("Authentication required. Provide a valid bearer token.") from None

        try:
            response = await get_commerce_client().request(
                "POST",
                "/api/cart/items",
                authorization=authorization,
                **_execution_grant_request_kwargs(ctx),
                json={"dish_id": dish_id, "quantity": quantity},
            )
        except httpx2.HTTPError:
            raise ToolError("Cart update is temporarily unavailable.") from None

        if response.status_code == 401:
            raise ToolError("Authentication failed. Provide a valid bearer token.")
        if response.status_code == 403:
            raise ToolError("You are not authorized to update this cart.")
        if response.status_code == 404:
            raise ToolError("Dish not found.")
        if response.status_code == 409:
            raise ToolError("The cart changed or is unavailable; retrieve it and try again.")
        if response.status_code == 422:
            raise ToolError("The cart rejected this dish or quantity.")
        if response.status_code >= 500:
            raise ToolError("Cart update is temporarily unavailable.")
        if response.status_code >= 300:
            raise ToolError(f"Cart update was rejected (HTTP {response.status_code}).")

        try:
            payload = response.json()
        except (ValueError, TypeError):
            raise ToolError("Commerce API returned an invalid cart response.") from None
        if not isinstance(payload, dict):
            raise ToolError("Commerce API returned an invalid cart response.")
        return payload

    @mcp_server.tool(
        name="view_cart",
        description=(
            "Retrieve the authenticated user's active cart through the Commerce API. "
            "This tool takes no arguments. Commerce determines cart ownership from the "
            "bearer token and returns its cart items, trusted price snapshots, subtotal, "
            "and validation warnings."
        ),
    )
    async def view_cart(ctx: Context) -> dict[str, Any]:
        """Return the authenticated user's active CartResponse unchanged."""
        try:
            authorization = extract_bearer_authorization(ctx.headers or {})
        except MissingBearerCredentialsError:
            raise ToolError("Authentication required. Provide a valid bearer token.") from None

        try:
            response = await get_commerce_client().request(
                "GET",
                "/api/cart",
                authorization=authorization,
                **_execution_grant_request_kwargs(ctx),
            )
        except httpx2.HTTPError:
            raise ToolError("Cart retrieval is temporarily unavailable.") from None

        if response.status_code == 401:
            raise ToolError("Authentication failed. Provide a valid bearer token.")
        if response.status_code == 403:
            raise ToolError("You are not authorized to view this cart.")
        if response.status_code == 409:
            raise ToolError("The cart cannot be retrieved until its conflict is resolved.")
        if response.status_code == 422:
            raise ToolError("The cart failed Commerce dietary or allergen validation.")
        if response.status_code >= 500:
            raise ToolError("Cart retrieval is temporarily unavailable.")
        if response.status_code >= 300:
            raise ToolError(f"Cart retrieval was rejected (HTTP {response.status_code}).")

        try:
            payload = response.json()
        except (ValueError, TypeError):
            raise ToolError("Commerce API returned an invalid cart response.") from None
        if not isinstance(payload, dict):
            raise ToolError("Commerce API returned an invalid cart response.")
        return payload

    @mcp_server.tool(
        name="preview_order",
        description=(
            "Request an order preview from the authenticated Commerce API. Supply the "
            "delivery latitude and longitude, and set high_value_confirmed only when the "
            "customer explicitly confirms a high-value order. Commerce validates the cart, "
            "coordinates, dietary and allergen restrictions, and issues any confirmation ID."
        ),
    )
    async def preview_order(
        ctx: Context,
        delivery_latitude: Annotated[
            Decimal,
            Field(ge=-90, le=90, allow_inf_nan=False),
        ],
        delivery_longitude: Annotated[
            Decimal,
            Field(ge=-180, le=180, allow_inf_nan=False),
        ],
        high_value_confirmed: bool = False,
    ) -> dict[str, Any]:
        """Forward preview details and return Commerce's response unchanged."""
        try:
            authorization = extract_bearer_authorization(ctx.headers or {})
        except MissingBearerCredentialsError:
            raise ToolError("Authentication required. Provide a valid bearer token.") from None

        # Decimal coordinates are encoded as decimal strings to preserve precision;
        # Pydantic's Decimal request fields accept these lossless JSON values.
        request_body = {
            "high_value_confirmed": high_value_confirmed,
            "delivery_latitude": str(delivery_latitude),
            "delivery_longitude": str(delivery_longitude),
        }
        try:
            response = await get_commerce_client().request(
                "POST",
                "/api/orders/preview",
                authorization=authorization,
                **_execution_grant_request_kwargs(ctx),
                json=request_body,
            )
        except httpx2.HTTPError:
            raise ToolError("Order preview is temporarily unavailable.") from None

        if response.status_code == 401:
            raise ToolError("Authentication failed. Provide a valid bearer token.")
        if response.status_code == 403:
            raise ToolError("You are not authorized to preview this order.")
        if response.status_code == 409:
            raise ToolError("The cart cannot be previewed in its current state.")
        if response.status_code == 422:
            raise ToolError("Order preview validation failed.")
        if response.status_code >= 500:
            raise ToolError("Order preview is temporarily unavailable.")
        if response.status_code >= 300:
            raise ToolError(f"Order preview was rejected (HTTP {response.status_code}).")

        try:
            payload = response.json()
        except (ValueError, TypeError):
            raise ToolError("Commerce API returned an invalid order preview response.") from None
        if not isinstance(payload, dict):
            raise ToolError("Commerce API returned an invalid order preview response.")
        return payload

    @mcp_server.tool(
        name="place_order",
        description=(
            "Place an order using a backend-issued confirmation ID from a successful "
            "Commerce order preview. Commerce validates ownership, expiry, cart version "
            "and snapshot, consumes the confirmation once, and atomically places the order."
        ),
    )
    async def place_order(
        ctx: Context,
        confirmation_id: UUID,
    ) -> dict[str, Any]:
        """Forward a backend confirmation ID to Commerce for atomic order placement."""
        try:
            authorization = extract_bearer_authorization(ctx.headers or {})
        except MissingBearerCredentialsError:
            raise ToolError("Authentication required. Provide a valid bearer token.") from None

        grant_kwargs = _execution_grant_request_kwargs(ctx)
        if not grant_kwargs:
            raise ToolError("A current execution authorization is required to place an order.")

        try:
            response = await get_commerce_client().request(
                "POST",
                "/api/orders",
                authorization=authorization,
                **grant_kwargs,
                json={"confirmation_id": str(confirmation_id)},
            )
        except httpx2.HTTPError:
            # Do not retry: after a network failure, placement may have succeeded.
            raise ToolError("Order placement could not be confirmed; check order status before retrying.") from None

        if response.status_code == 401:
            raise ToolError("Authentication failed. Provide a valid bearer token.")
        if response.status_code == 403:
            raise ToolError("You are not authorized to place this order.")
        if response.status_code == 409:
            raise ToolError("The confirmation is invalid, expired, used, or no longer matches the cart.")
        if response.status_code == 422:
            raise ToolError("The order confirmation is invalid.")
        if response.status_code >= 500:
            raise ToolError("Order placement could not be confirmed; check order status before retrying.")
        if response.status_code >= 300:
            raise ToolError(f"Order placement was rejected (HTTP {response.status_code}).")

        try:
            payload = response.json()
        except (ValueError, TypeError):
            raise ToolError("Commerce API returned an invalid order response.") from None
        if not isinstance(payload, dict):
            raise ToolError("Commerce API returned an invalid order response.")
        return payload

    @mcp_server.tool(
        name="track_order",
        description=(
            "Retrieve and track one order through the authenticated Commerce API. "
            "Provide the UUID order_id. Commerce checks ownership and calculates order "
            "status transitions and ETA; this tool only forwards the request and response."
        ),
    )
    async def track_order(
        ctx: Context,
        order_id: UUID,
    ) -> dict[str, Any]:
        """Return Commerce's tracking response without local status or ETA logic."""
        try:
            authorization = extract_bearer_authorization(ctx.headers or {})
        except MissingBearerCredentialsError:
            raise ToolError("Authentication required. Provide a valid bearer token.") from None

        try:
            response = await get_commerce_client().request(
                "GET",
                f"/api/orders/{order_id}",
                authorization=authorization,
                **_execution_grant_request_kwargs(ctx),
            )
        except httpx2.HTTPError:
            raise ToolError("Order tracking is temporarily unavailable.") from None

        if response.status_code == 401:
            raise ToolError("Authentication failed. Provide a valid bearer token.")
        if response.status_code == 403:
            raise ToolError("You are not authorized to view this order.")
        if response.status_code == 404:
            raise ToolError("Order not found.")
        if response.status_code >= 500:
            raise ToolError("Order tracking is temporarily unavailable.")
        if response.status_code >= 300:
            raise ToolError(f"Order tracking was rejected (HTTP {response.status_code}).")

        try:
            payload = response.json()
        except (ValueError, TypeError):
            raise ToolError("Commerce API returned an invalid order tracking response.") from None
        if not isinstance(payload, dict):
            raise ToolError("Commerce API returned an invalid order tracking response.")
        return payload

    @mcp_server.tool(
        name="cancel_order",
        description=(
            "Request cancellation of one order through the authenticated Commerce API. "
            "Provide its UUID order_id. Commerce checks ownership and whether the order "
            "is still eligible for cancellation; this tool only forwards the request and response."
        ),
    )
    async def cancel_order(
        ctx: Context,
        order_id: UUID,
    ) -> dict[str, Any]:
        """Return Commerce's cancellation response without local cancellation rules."""
        try:
            authorization = extract_bearer_authorization(ctx.headers or {})
        except MissingBearerCredentialsError:
            raise ToolError("Authentication required. Provide a valid bearer token.") from None

        try:
            response = await get_commerce_client().request(
                "POST",
                f"/api/orders/{order_id}/cancel",
                authorization=authorization,
                **_execution_grant_request_kwargs(ctx),
            )
        except httpx2.HTTPError:
            raise ToolError("Order cancellation is temporarily unavailable.") from None

        if response.status_code == 401:
            raise ToolError("Authentication failed. Provide a valid bearer token.")
        if response.status_code == 403:
            raise ToolError("You are not authorized to cancel this order.")
        if response.status_code == 404:
            raise ToolError("Order not found.")
        if response.status_code == 409:
            try:
                payload = response.json()
                detail = payload.get("detail") if isinstance(payload, dict) else None
                if isinstance(detail, dict) and detail.get("code") == "order_cannot_be_cancelled":
                    candidate = detail.get("current_status")
                    if candidate in {
                        "PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED", "CANCELLED"
                    }:
                        # This narrowly typed result distinguishes Commerce's
                        # definitive business-rule rejection from a transport
                        # failure. Never expose or parse arbitrary error text.
                        return {"error_code": "cancellation_ineligible", "status": candidate}
            except (ValueError, TypeError):
                pass
            raise ToolError("Commerce rejected cancellation because this order cannot be cancelled.")
        if response.status_code >= 500:
            raise ToolError("Order cancellation is temporarily unavailable.")
        if response.status_code >= 300:
            raise ToolError(f"Order cancellation was rejected (HTTP {response.status_code}).")

        try:
            payload = response.json()
        except (ValueError, TypeError):
            raise ToolError("Commerce API returned an invalid order cancellation response.") from None
        if not isinstance(payload, dict):
            raise ToolError("Commerce API returned an invalid order cancellation response.")
        return payload

    @mcp_server.custom_route("/health", methods=["GET"], name="health")
    async def health_check(_request: Request) -> JSONResponse:
        """Public process health endpoint; no authentication is required."""
        return JSONResponse({"status": "ok"})

    settings = Settings.from_environment()
    transport_security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(settings.allowed_hosts),
    )
    return mcp_server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        transport_security=transport_security,
    )


app = create_app()

