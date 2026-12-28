"""Validated persistence helpers for server-owned conversational state.

The application may persist only conversation content it is permitted to retain.
Stored messages remain untrusted and are never evidence of identity, location,
authorization, or confirmation. Pattern checks reject recognizable sensitive values,
but cannot guarantee detection of unlabelled secrets or arbitrary address formats;
that requires a separate privacy and data-handling policy.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal, InvalidOperation
from json import JSONDecodeError
from typing import Any, Literal
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from agent.tools import AGENT_TOOLS
from backend.app.config import Settings
from backend.app.models import ConversationSession

MAX_MESSAGES = 100
MAX_MESSAGE_CHARS = 20_000
MAX_STATE_BYTES = 256_000
_EXECUTABLE_TOOL_NAMES = frozenset(tool.name for tool in AGENT_TOOLS)
_TOOL_ARGUMENT_SCHEMAS = {
    tool.name: tool.args_schema
    for tool in AGENT_TOOLS
    if tool.name in _EXECUTABLE_TOOL_NAMES
}
_FORBIDDEN_KEYS = frozenset({
    "authorization", "accesstoken", "refreshtoken", "token", "jwt", "jwtsecretkey",
    "mcpurl", "api_key", "apikey", "groq_api_key", "secret", "password",
    "user_id", "cart_id", "confirmation_id", "version",
    "high_value_acknowledged", "high_value_confirmed", "trusted_delivery_location",
    "trusted_selected_dish_ids", "delivery_latitude", "delivery_longitude",
    "selected_dish_ids", "configurable", "callbacks", "metadata", "tags",
})
_SENSITIVE_TEXT = re.compile(
    r"(?i)(?:\bbearer\s+\S+|\beyJ[\w-]*\.[\w-]+\.[\w-]+\b|https?://\S+|"
    r"(?<!\w)[+-]?\d{1,2}\.\d{4,}\s*,\s*[+-]?\d{1,3}\.\d{4,}(?!\w)|"
    r"\b(?:lat(?:itude)?)\s*[:=]?\s*[+-]?\d{1,2}(?:\.\d+)?\s*[,;]?\s*"
    r"(?:and\s+)?(?:lon(?:gitude)?|lng)\s*[:=]?\s*[+-]?\d{1,3}(?:\.\d+)?\b|"
    r"\b\d{1,6}\s+[\w.'-]+(?:\s+[\w.'-]+){0,4}\s+(?:street|st|road|rd|avenue|ave|lane|ln|drive|dr|boulevard|blvd)\b|"
    r"[\"']?(?:user_?id|cart_?id|order_?id|confirmation_?id|mcp_(?:server_)?url|authorization|"
    r"access_?token|refresh_?token|api_?key|groq_?api_?key|secret|password|"
    r"high_?value_?acknowledged|high_?value_?confirmed|"
    r"trusted_[\w-]*|trusted_?delivery_?location|trusted_?selected_?dish_?ids|"
    r"delivery_?latitude|delivery_?longitude|selected_?dish_?ids|"
    r"latitude|longitude|coordinates?|delivery_?address|address|high_?value_?ack(?:nowledged|nowledgement)?|"
    r"confirmation_?(?:accepted|acknowledged|acknowledgement))[\"']?\s*[:=])"
)
_NAMED_COORDINATE_INPUT = re.compile(
    r"(?i)\b(?:lat(?:itude)?)\s*[:=]?\s*[+-]?\d{1,2}(?:\.\d+)?\s*[,;]?\s*"
    r"(?:and\s+)?(?:lon(?:gitude)?|lng)\s*[:=]?\s*[+-]?\d{1,3}(?:\.\d+)?\b"
)
_COORDINATE_PAIR_INPUT = re.compile(
    r"(?i)(?<![\w.])(?:\b(?:lat(?:itude)?)\s*[:=]?\s*)?"
    r"[+-]?\d{1,2}\.\d{4,}\s*[,;]\s*"
    r"(?:\b(?:lon(?:gitude)?|lng)\s*[:=]?\s*)?[+-]?\d{1,3}\.\d{4,}(?!\w)"
)


_ADDRESS_TEXT = re.compile(
    r"(?i)\b\d{1,6}\s+[\w.'-]+(?:\s+[\w.'-]+){0,4}\s+"
    r"(?:street|st|road|rd|avenue|ave|lane|ln|drive|dr|boulevard|blvd)\b"
)
_CREDENTIAL_TEXT = re.compile(r"(?i)(?:\bbearer\s+\S+|\beyJ[\w-]*\.[\w-]*\.[\w-]+\b|https?://\S+)")


def _sensitive_text_reason(value: str) -> str:
    if _NAMED_COORDINATE_INPUT.search(value) or _COORDINATE_PAIR_INPUT.search(value):
        return "coordinate_pattern"
    if _ADDRESS_TEXT.search(value):
        return "address_pattern"
    if _CREDENTIAL_TEXT.search(value):
        return "credential_pattern"
    return "sensitive_field"


def sanitize_conversation_message(message: str) -> str:
    """Remove user-supplied coordinate values before graph input or persistence.

    Delivery coordinates are never trusted from chat text. The graph receives only
    the authenticated profile location through private server configuration.
    """
    if not isinstance(message, str) or len(message) > MAX_MESSAGE_CHARS:
        raise InvalidConversationState("Conversation message is invalid or too large.")
    sanitized = _NAMED_COORDINATE_INPUT.sub("[delivery coordinates omitted]", message)
    return _COORDINATE_PAIR_INPUT.sub("[delivery coordinates omitted]", sanitized)


class ConversationSessionError(RuntimeError):
    """Base exception for safe conversation-session failures."""


class ConversationSessionNotFound(ConversationSessionError):
    """The session does not exist or belongs to another user."""


class ConversationSessionVersionConflict(ConversationSessionError):
    """Another request saved a newer session version first."""


class InvalidConversationState(ConversationSessionError):
    """Conversation state is malformed or contains data that must not persist."""

    def __init__(self, message: str, *, reason_code: str = "state_invariant") -> None:
        super().__init__(message)
        self.diagnostic_reason = reason_code


class StoredConversationState(BaseModel):
    """JSON-only allowlisted state shape persisted for a single conversation."""

    model_config = ConfigDict(extra="forbid", strict=True)

    messages: list[dict[str, Any]] = Field(max_length=MAX_MESSAGES)
    current_user_intent: str | None = None
    known_request_details: dict[str, str] = Field(default_factory=dict)
    missing_required_information: list[str] = Field(default_factory=list)
    pending_clarification_question: str | None = None
    conversation_stage: Literal["gathering", "clarification", "tool_use", "responding"] | None = None


class StoredRequestDetails(BaseModel):
    """Small allowlist of conversational details; authorization data has no slot."""

    model_config = ConfigDict(extra="forbid", strict=True)

    city: str | None = Field(default=None, min_length=1, max_length=80)
    cuisine: str | None = Field(default=None, min_length=1, max_length=80)
    dish_preference: str | None = Field(default=None, min_length=1, max_length=120)


def _supported_city_map(cities: Any = None) -> dict[str, str]:
    """Validate the supplied server city list, defaulting to Settings' safe default."""
    if cities is None:
        cities = Settings.model_fields["supported_cities"].default
    if not isinstance(cities, (tuple, list)) or not cities:
        raise InvalidConversationState("Supported city configuration is invalid.")
    if any(not isinstance(city, str) or not city.strip() or len(city) > 80 for city in cities):
        raise InvalidConversationState("Supported city configuration is invalid.")
    normalized = [city.strip().casefold() for city in cities]
    if len(normalized) != len(set(normalized)):
        raise InvalidConversationState("Supported city configuration is invalid.")
    return {city.strip().casefold(): city.strip() for city in cities}


def _validate_known_request_details(value: Any, *, supported_cities: Any = None) -> dict[str, str]:
    """Validate only the small, non-sensitive request-detail schema."""
    if not isinstance(value, dict):
        raise InvalidConversationState("Conversation details are invalid.")
    try:
        details = StoredRequestDetails.model_validate(value)
    except ValidationError:
        raise InvalidConversationState("Conversation details are invalid.") from None
    result = details.model_dump(exclude_none=True)
    for key, item in result.items():
        if not item.strip() or _SENSITIVE_TEXT.search(item):
            raise InvalidConversationState("Conversation details are invalid.")
        if key == "city":
            city = _supported_city_map(supported_cities).get(item.strip().casefold())
            if city is None:
                raise InvalidConversationState("Conversation city is unsupported.")
            result[key] = city
    return result


def _safe_key(key: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", key.casefold())
    compact_forbidden = {
        "userid", "cartid", "confirmationid", "deliverylatitude", "deliverylongitude",
        "latitude", "longitude", "lat", "lng", "lon", "coordinates", "coordinate",
        "address", "deliveryaddress", "deliverylocation", "location", "selecteddishids",
        "highvalueacknowledged", "highvalueconfirmed", "highvalueack", "confirmationacknowledged",
    }
    return not (
        normalized.startswith("trusted")
        or normalized in {re.sub(r"[^a-z0-9]", "", field.casefold()) for field in _FORBIDDEN_KEYS}
        or normalized in compact_forbidden
        or any(marker in normalized for marker in (
            "authorization", "accesstoken", "refreshtoken", "token", "secret", "credential", "apikey", "mcp"
        ))
    )


def _validate_tool_call_args(tool_name: str, args: Any, *, supported_cities: Any = None) -> None:
    """Validate persisted tool arguments against the actual tool surface."""
    if not isinstance(args, dict):
        raise InvalidConversationState("Tool arguments are malformed.")
    if tool_name == "preview_order":
        if args:
            raise InvalidConversationState("Order preview arguments contain private location data.")
        return
    schema = _TOOL_ARGUMENT_SCHEMAS.get(tool_name)
    if schema is None:
        raise InvalidConversationState("Tool arguments contain unsupported fields.")
    try:
        # Reuse the exact Pydantic schema bound to each executable LangChain tool.
        schema.model_validate(args)
    except (ValidationError, TypeError, ValueError):
        raise InvalidConversationState("Tool arguments are malformed.") from None

    # JSON tool-call values remain type-strict even if a schema allows Pydantic
    # coercion. Null is preserved only for fields whose actual schema is optional.
    bool_fields = {
        "search_restaurants": {"veg_available"},
        "get_menu": {"jain_friendly"},
    }.get(tool_name, set())
    integer_fields = {
        "search_restaurants": {"skip", "limit"},
        "get_menu": {"max_spice_level", "skip", "limit"},
        "add_to_cart": {"quantity"},
    }.get(tool_name, set())
    decimal_fields = {
        "search_restaurants": {"min_rating"},
        "get_menu": {"max_price"},
    }.get(tool_name, set())
    for name in bool_fields:
        if name in args and args[name] is not None and not isinstance(args[name], bool):
            raise InvalidConversationState("Tool arguments are malformed.")
    for name in integer_fields:
        if name in args and args[name] is not None and (
            isinstance(args[name], bool) or not isinstance(args[name], int)
        ):
            raise InvalidConversationState("Tool arguments are malformed.")
    for name in decimal_fields:
        value = args.get(name)
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                raise InvalidConversationState("Tool arguments are malformed.")
            try:
                amount = Decimal(str(value))
            except (InvalidOperation, ValueError):
                raise InvalidConversationState("Tool arguments are malformed.") from None
            if not amount.is_finite():
                raise InvalidConversationState("Tool arguments are malformed.")
    if tool_name == "search_restaurants" and isinstance(args.get("city"), str):
        canonical_city = _supported_city_map(supported_cities).get(args["city"].strip().casefold())
        if canonical_city is None:
            raise InvalidConversationState("Tool arguments contain an unsupported city.")
    _validate_json_value(args)


def _validate_json_value(value: Any, *, depth: int = 0) -> None:
    if depth > 20:
        raise InvalidConversationState("Conversation state is too deeply nested.")
    if value is None or isinstance(value, bool) or isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidConversationState("Conversation state contains a non-finite number.")
        return
    if isinstance(value, str):
        if len(value) > MAX_MESSAGE_CHARS:
            raise InvalidConversationState("Conversation state contains disallowed text.", reason_code="content_too_large")
        if _SENSITIVE_TEXT.search(value):
            raise InvalidConversationState(
                "Conversation state contains disallowed text.", reason_code=_sensitive_text_reason(value)
            )
        return
    if isinstance(value, list):
        if len(value) > 2_000:
            raise InvalidConversationState("Conversation state contains an oversized list.")
        for item in value:
            _validate_json_value(item, depth=depth + 1)
        return
    if isinstance(value, dict):
        if len(value) > 2_000:
            raise InvalidConversationState("Conversation state contains a disallowed field.", reason_code="state_too_large")
        if any(not isinstance(key, str) or not _safe_key(key) for key in value):
            raise InvalidConversationState("Conversation state contains a disallowed field.", reason_code="sensitive_field")
        for item in value.values():
            _validate_json_value(item, depth=depth + 1)
        return
    raise InvalidConversationState("Conversation state must contain JSON-compatible values.")


def _message_content(value: Any) -> str:
    if not isinstance(value, str):
        raise InvalidConversationState("Conversation message is invalid or contains disallowed text.", reason_code="invalid_content_type")
    if len(value) > MAX_MESSAGE_CHARS:
        raise InvalidConversationState("Conversation message is invalid or contains disallowed text.", reason_code="content_too_large")
    if _SENSITIVE_TEXT.search(value):
        raise InvalidConversationState(
            "Conversation message is invalid or contains disallowed text.", reason_code=_sensitive_text_reason(value)
        )
    return value


def _message_identity(value: Any) -> str:
    """Accept bounded opaque message IDs without persisting recognizable secrets."""
    if not isinstance(value, str) or not value or len(value) > 256:
        raise InvalidConversationState("Conversation message identity is invalid.", reason_code="invalid_message_identity")
    if _SENSITIVE_TEXT.search(value):
        raise InvalidConversationState(
            "Conversation message identity is invalid.", reason_code=_sensitive_text_reason(value)
        )
    return value


def _tool_message_content(tool_name: str, value: Any) -> Any:
    """Validate and preserve string or JSON-shaped ToolNode result content."""
    if isinstance(value, str):
        _message_content(value)
    elif isinstance(value, (dict, list)):
        _validate_json_value(value)
        encoded = json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        if len(encoded) > MAX_MESSAGE_CHARS:
            raise InvalidConversationState("Tool result is too large.")
    else:
        raise InvalidConversationState("Tool result content is invalid.")
    try:
        _validate_tool_summary(tool_name, value)
    except InvalidConversationState as exc:
        if exc.diagnostic_reason != "state_invariant":
            raise
        raise InvalidConversationState("Tool result summary is invalid.", reason_code="tool_summary_invalid") from None
    return value


def _require_fields(value: Any, fields: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != fields:
        raise InvalidConversationState("Tool result summary has an unexpected shape.")
    return value


def _require_strings(value: dict[str, Any], fields: set[str]) -> None:
    if any(not isinstance(value[field], str) for field in fields):
        raise InvalidConversationState("Tool result summary has invalid scalar values.")


def _require_number(value: Any, *, nonnegative: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise InvalidConversationState("Tool result summary has an invalid number.")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise InvalidConversationState("Tool result summary has an invalid number.") from None
    if not number.is_finite() or (nonnegative and number < 0):
        raise InvalidConversationState("Tool result summary has an invalid number.")


def _validate_tool_summary(tool_name: str, content: Any) -> None:
    """Accept only the existing agent tools' customer-facing response projections."""
    if isinstance(content, str):
        try:
            payload = json.loads(content)
        except JSONDecodeError:
            if content.lstrip().startswith(("{", "[")):
                raise InvalidConversationState("Tool result is not valid JSON.") from None
            return
    elif isinstance(content, (dict, list)):
        payload = content
    else:
        raise InvalidConversationState("Tool result summary has an invalid content type.")
    if not isinstance(payload, (dict, list)):
        return

    restaurant_fields = {"id", "name", "city", "cuisine", "rating", "price_band", "is_open", "open_hours"}
    dish_fields = {"id", "restaurant_id", "name", "veg_type", "jain_friendly", "spice_level", "allergens", "price", "prep_minutes", "rating"}
    cart_fields = {"restaurant_id", "status", "items", "subtotal", "validation_warnings"}
    cart_item_fields = {"dish_id", "quantity", "unit_price"}
    warning_fields = {"dish_id", "dish_name", "code", "message"}

    if tool_name == "search_restaurants":
        if not isinstance(payload, list):
            raise InvalidConversationState("Restaurant tool result is not a safe summary.")
        for row in payload:
            restaurant = _require_fields(row, restaurant_fields)
            _require_strings(restaurant, {"id", "name", "city", "cuisine", "open_hours"})
            _require_number(restaurant["rating"])
            if isinstance(restaurant["price_band"], bool) or not isinstance(restaurant["price_band"], int):
                raise InvalidConversationState("Restaurant tool result is not a safe summary.")
            if not isinstance(restaurant["is_open"], bool):
                raise InvalidConversationState("Restaurant tool result is not a safe summary.")
    elif tool_name == "get_menu":
        if (
            not isinstance(payload, dict)
            or set(payload) != {"restaurant", "dishes"}
            or not isinstance(payload["dishes"], list)
        ):
            raise InvalidConversationState("Menu tool result is not a safe summary.")
        restaurant = _require_fields(payload["restaurant"], restaurant_fields)
        _require_strings(restaurant, {"id", "name", "city", "cuisine", "open_hours"})
        _require_number(restaurant["rating"])
        if isinstance(restaurant["price_band"], bool) or not isinstance(restaurant["price_band"], int):
            raise InvalidConversationState("Menu tool result is not a safe summary.")
        if not isinstance(restaurant["is_open"], bool):
            raise InvalidConversationState("Menu tool result is not a safe summary.")
        for raw_dish in payload["dishes"]:
            dish = _require_fields(raw_dish, dish_fields)
            _require_strings(dish, {"id", "restaurant_id", "name", "veg_type"})
            if dish["veg_type"] not in {"veg", "egg", "nonveg"}:
                raise InvalidConversationState("Menu tool result is not a safe summary.")
            if not isinstance(dish["jain_friendly"], bool) or isinstance(dish["spice_level"], bool) or not isinstance(dish["spice_level"], int):
                raise InvalidConversationState("Menu tool result is not a safe summary.")
            if not 0 <= dish["spice_level"] <= 5:
                raise InvalidConversationState("Menu tool result is not a safe summary.")
            if not isinstance(dish["allergens"], list) or any(not isinstance(item, str) for item in dish["allergens"]):
                raise InvalidConversationState("Menu tool result is not a safe summary.")
            if isinstance(dish["prep_minutes"], bool) or not isinstance(dish["prep_minutes"], int):
                raise InvalidConversationState("Menu tool result is not a safe summary.")
            _require_number(dish["price"], nonnegative=True)
            _require_number(dish["rating"], nonnegative=True)
            if Decimal(str(dish["rating"])) > 5:
                raise InvalidConversationState("Menu tool result is not a safe summary.")
    elif tool_name in {"add_to_cart", "view_cart"}:
        if (
            not isinstance(payload, dict)
            or set(payload) != cart_fields
            or not isinstance(payload.get("items"), list)
            or not isinstance(payload.get("validation_warnings", []), list)
        ):
            raise InvalidConversationState("Cart tool result is not a safe summary.")
        if payload["restaurant_id"] is not None and not isinstance(payload["restaurant_id"], str):
            raise InvalidConversationState("Cart tool result is not a safe summary.")
        if payload["status"] not in {"active", "checked_out", "abandoned"}:
            raise InvalidConversationState("Cart tool result is not a safe summary.")
        _require_number(payload["subtotal"], nonnegative=True)
        for raw_item in payload["items"]:
            item = _require_fields(raw_item, cart_item_fields)
            _require_strings(item, {"dish_id"})
            if isinstance(item["quantity"], bool) or not isinstance(item["quantity"], int) or item["quantity"] <= 0:
                raise InvalidConversationState("Cart tool result is not a safe summary.")
            _require_number(item["unit_price"], nonnegative=True)
        for raw_warning in payload["validation_warnings"]:
            warning = _require_fields(raw_warning, warning_fields)
            _require_strings(warning, warning_fields)
    elif tool_name == "preview_order":
        preview_fields = {"restaurant", "items", "subtotal", "currency", "requires_explicit_confirmation"}
        preview_item_fields = {"dish_id", "dish_name", "quantity", "unit_price", "line_total"}
        if not isinstance(payload, dict) or set(payload) != preview_fields or not isinstance(payload["items"], list):
            raise InvalidConversationState("Order preview result is not a safe summary.")
        restaurant = _require_fields(payload["restaurant"], restaurant_fields)
        _require_strings(restaurant, {"id", "name", "city", "cuisine", "open_hours"})
        _require_number(restaurant["rating"])
        if isinstance(restaurant["price_band"], bool) or not isinstance(restaurant["price_band"], int):
            raise InvalidConversationState("Order preview result is not a safe summary.")
        if not isinstance(restaurant["is_open"], bool):
            raise InvalidConversationState("Order preview result is not a safe summary.")
        if payload["currency"] != "INR" or not isinstance(payload["requires_explicit_confirmation"], bool):
            raise InvalidConversationState("Order preview result is not a safe summary.")
        _require_number(payload["subtotal"], nonnegative=True)
        for raw_item in payload["items"]:
            item = _require_fields(raw_item, preview_item_fields)
            _require_strings(item, {"dish_id", "dish_name"})
            if isinstance(item["quantity"], bool) or not isinstance(item["quantity"], int) or item["quantity"] <= 0:
                raise InvalidConversationState("Order preview result is not a safe summary.")
            _require_number(item["unit_price"], nonnegative=True)
            _require_number(item["line_total"], nonnegative=True)
    elif tool_name in {"track_order", "cancel_order"}:
        if tool_name == "cancel_order" and isinstance(payload, dict):
            if (
                set(payload) == {"error_code", "status"}
                and payload.get("error_code") == "cancellation_ineligible"
                and isinstance(payload.get("status"), str)
                and payload["status"] in {
                    "PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED", "CANCELLED"
                }
            ):
                _validate_json_value(payload)
                return
        order_fields = {
            "id", "status", "restaurant", "items", "subtotal", "delivery_fee", "tax", "total",
            "currency", "created_at", "updated_at", "eta_minutes",
        }
        item_fields = {"dish_id", "quantity", "unit_price", "dish_name_snapshot"}
        if not isinstance(payload, dict) or set(payload) != order_fields or not isinstance(payload["items"], list):
            raise InvalidConversationState("Order lifecycle result is not a safe summary.")
        restaurant = _require_fields(payload["restaurant"], restaurant_fields)
        _require_strings(restaurant, {"id", "name", "city", "cuisine", "open_hours"})
        _require_number(restaurant["rating"])
        if isinstance(restaurant["price_band"], bool) or not isinstance(restaurant["price_band"], int):
            raise InvalidConversationState("Order lifecycle result is not a safe summary.")
        if not isinstance(restaurant["is_open"], bool):
            raise InvalidConversationState("Order lifecycle result is not a safe summary.")
        for amount in ("subtotal", "delivery_fee", "tax", "total"):
            _require_number(payload[amount], nonnegative=True)
        if payload["currency"] != "INR" or not isinstance(payload["status"], str) or payload["status"] not in {
            "PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED", "CANCELLED"
        }:
            raise InvalidConversationState("Order lifecycle result is not a safe summary.")
        if not isinstance(payload["id"], str):
            raise InvalidConversationState("Order lifecycle result is not a safe summary.")
        try:
            UUID(payload["id"])
            created = datetime.fromisoformat(payload["created_at"].replace("Z", "+00:00"))
            updated = datetime.fromisoformat(payload["updated_at"].replace("Z", "+00:00"))
        except (AttributeError, TypeError, ValueError):
            raise InvalidConversationState("Order lifecycle result is not a safe summary.") from None
        if created.tzinfo is None or updated.tzinfo is None:
            raise InvalidConversationState("Order lifecycle result is not a safe summary.")
        if payload["eta_minutes"] is not None and (
            isinstance(payload["eta_minutes"], bool) or not isinstance(payload["eta_minutes"], int)
        ):
            raise InvalidConversationState("Order lifecycle result is not a safe summary.")
        for raw_item in payload["items"]:
            item = _require_fields(raw_item, item_fields)
            _require_strings(item, {"dish_id", "dish_name_snapshot"})
            if isinstance(item["quantity"], bool) or not isinstance(item["quantity"], int) or item["quantity"] <= 0:
                raise InvalidConversationState("Order lifecycle result is not a safe summary.")
            _require_number(item["unit_price"], nonnegative=True)
    elif tool_name == "place_order":
        placement_fields = {"status", "total", "currency"}
        if not isinstance(payload, dict) or set(payload) != placement_fields:
            raise InvalidConversationState("Order placement result is not a safe summary.")
        if payload["status"] not in {
            "PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED", "CANCELLED"
        } or payload["currency"] != "INR":
            raise InvalidConversationState("Order placement result is not a safe summary.")
        _require_number(payload["total"], nonnegative=True)
    else:
        # Tools without a reviewed customer-facing projection remain unpersistable.
        raise InvalidConversationState("This tool result cannot be persisted.")
    _validate_json_value(payload)


def _encode_messages(messages: Any, *, supported_cities: Any = None) -> list[dict[str, Any]]:
    if not isinstance(messages, (list, tuple)) or len(messages) > MAX_MESSAGES:
        raise InvalidConversationState("Conversation messages are invalid.")
    encoded: list[dict[str, Any]] = []
    calls: dict[str, str] = {}
    replies: set[str] = set()
    message_ids: set[str] = set()
    for message in messages:
        if not isinstance(message, (HumanMessage, AIMessage, ToolMessage)):
            raise InvalidConversationState("Only HumanMessage, AIMessage, and ToolMessage are supported.", reason_code="invalid_message_role")
        message_id = getattr(message, "id", None)
        if message_id is None:
            message_id = str(uuid4())
            message.id = message_id
        try:
            message_id = _message_identity(message_id)
        except InvalidConversationState:
            raise InvalidConversationState("Conversation message identity is invalid.") from None
        if message_id in message_ids:
            raise InvalidConversationState("Conversation message identity is invalid.")
        message_ids.add(message_id)
        if isinstance(message, HumanMessage):
            encoded.append({"type": "human", "id": message_id, "content": _message_content(message.content)})
        elif isinstance(message, AIMessage):
            if message.invalid_tool_calls:
                raise InvalidConversationState("Malformed tool calls cannot be stored.", reason_code="invalid_tool_sequence")
            content = _message_content(message.content)
            tool_calls: list[dict[str, Any]] = []
            for call in message.tool_calls:
                if (
                    not isinstance(call, dict)
                    or call.get("type") != "tool_call"
                    or not isinstance(call.get("id"), str)
                    or not call["id"]
                    or call["id"] in calls
                    or not isinstance(call.get("name"), str)
                    or call["name"] not in _EXECUTABLE_TOOL_NAMES
                    or not isinstance(call.get("args"), dict)
                ):
                    raise InvalidConversationState("Malformed or disallowed tool call cannot be stored.", reason_code="invalid_tool_sequence")
                _validate_tool_call_args(call["name"], call["args"], supported_cities=supported_cities)
                calls[call["id"]] = call["name"]
                tool_calls.append({
                    "type": "tool_call", "id": call["id"], "name": call["name"], "args": call["args"]
                })
            encoded.append({"type": "ai", "id": message_id, "content": content, "tool_calls": tool_calls})
        elif isinstance(message, ToolMessage):
            call_id = message.tool_call_id
            if not isinstance(call_id, str) or call_id not in calls or call_id in replies:
                raise InvalidConversationState("Tool result has no unique matching tool call.", reason_code="invalid_tool_sequence")
            if message.name is not None and message.name != calls[call_id]:
                raise InvalidConversationState("Tool result name does not match its tool call.", reason_code="invalid_tool_sequence")
            content = _tool_message_content(calls[call_id], message.content)
            replies.add(call_id)
            encoded.append({"type": "tool", "id": message_id, "content": content, "tool_call_id": call_id,
                            "name": message.name})
        else:
            raise InvalidConversationState("Only HumanMessage, AIMessage, and ToolMessage are supported.")
    if set(calls) != replies:
        raise InvalidConversationState("Every stored tool call must have exactly one linked result.", reason_code="invalid_tool_sequence")
    return encoded


def serialize_conversation_state(
    state: Mapping[str, Any], *, supported_cities: Any = None
) -> dict[str, Any]:
    """Validate and encode graph state without persisting invocation credentials."""
    if not isinstance(state, Mapping):
        raise InvalidConversationState("Conversation state must be a mapping.")
    allowed = {
        "messages", "current_user_intent", "known_request_details", "missing_required_information",
        "pending_clarification_question", "conversation_stage",
    }
    if set(state) - allowed or "messages" not in state:
        raise InvalidConversationState("Conversation state contains unsupported fields.")
    intent = state.get("current_user_intent")
    allowed_intents = {"restaurant_discovery", *_EXECUTABLE_TOOL_NAMES}
    if intent is not None and (not isinstance(intent, str) or intent not in allowed_intents):
        raise InvalidConversationState("Conversation intent is unsupported.")
    details = _validate_known_request_details(
        state.get("known_request_details", {}), supported_cities=supported_cities
    )
    missing = state.get("missing_required_information", [])
    if not isinstance(missing, list) or any(not isinstance(item, str) or not item for item in missing):
        raise InvalidConversationState("Missing-information list is invalid.")
    for item in missing:
        _message_content(item)
    pending = state.get("pending_clarification_question")
    if pending is not None:
        pending = _message_content(pending)
    payload = {
        "messages": _encode_messages(state["messages"], supported_cities=supported_cities),
        "current_user_intent": intent,
        "known_request_details": details,
        "missing_required_information": missing,
        "pending_clarification_question": pending,
        "conversation_stage": state.get("conversation_stage"),
    }
    try:
        validated = StoredConversationState.model_validate(payload).model_dump(mode="json")
        encoded = json.dumps(validated, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValidationError, TypeError, ValueError):
        raise InvalidConversationState("Conversation state is invalid.") from None
    if len(encoded) > MAX_STATE_BYTES:
        raise InvalidConversationState("Conversation state is too large.")
    return validated


def _deserialize_conversation_state(payload: Any, *, supported_cities: Any = None) -> dict[str, Any]:
    """Validate stored JSON and restore supported LangChain message objects."""
    try:
        validated = StoredConversationState.model_validate(payload)
        if len(json.dumps(validated.model_dump(mode="json"), ensure_ascii=False, allow_nan=False).encode("utf-8")) > MAX_STATE_BYTES:
            raise InvalidConversationState("Conversation state is too large.")
    except InvalidConversationState:
        raise
    except Exception:
        raise InvalidConversationState("Stored conversation state is malformed.") from None

    allowed_intents = {"restaurant_discovery", *_EXECUTABLE_TOOL_NAMES}
    if validated.current_user_intent is not None and validated.current_user_intent not in allowed_intents:
        raise InvalidConversationState("Stored conversation intent is unsupported.")
    safe_details = _validate_known_request_details(
        validated.known_request_details, supported_cities=supported_cities
    )
    for item in validated.missing_required_information:
        _message_content(item)
    if validated.pending_clarification_question is not None:
        _message_content(validated.pending_clarification_question)

    messages: list[Any] = []
    calls: dict[str, str] = {}
    replies: set[str] = set()
    message_ids: set[str] = set()
    for raw in validated.messages:
        if not isinstance(raw, dict) or not isinstance(raw.get("type"), str):
            raise InvalidConversationState("Stored conversation message is malformed.")
        kind = raw["type"]
        has_id = "id" in raw
        message_id = raw.get("id")
        if has_id:
            try:
                message_id = _message_identity(message_id)
            except InvalidConversationState:
                raise InvalidConversationState("Stored conversation message identity is invalid.") from None
        if not has_id:
            # Backward compatibility for rows written before message IDs were
            # persisted. The assigned ID is saved on the next successful turn.
            message_id = str(uuid4())
        if message_id in message_ids:
            raise InvalidConversationState("Stored conversation message identity is duplicated.")
        message_ids.add(message_id)
        if kind == "human" and set(raw) in ({"type", "content"}, {"type", "id", "content"}):
            messages.append(HumanMessage(content=_message_content(raw["content"]), id=message_id))
        elif kind == "ai" and set(raw) in ({"type", "content", "tool_calls"}, {"type", "id", "content", "tool_calls"}):
            content = _message_content(raw["content"])
            calls_raw = raw["tool_calls"]
            if not isinstance(calls_raw, list):
                raise InvalidConversationState("Stored tool calls are malformed.")
            tool_calls = []
            for call in calls_raw:
                if (
                    not isinstance(call, dict)
                    or set(call) != {"type", "id", "name", "args"}
                    or call.get("type") != "tool_call"
                    or not isinstance(call.get("id"), str)
                    or not call["id"]
                    or call["id"] in calls
                    or not isinstance(call.get("name"), str)
                    or call["name"] not in _EXECUTABLE_TOOL_NAMES
                    or not isinstance(call.get("args"), dict)
                ):
                    raise InvalidConversationState("Stored tool calls are malformed or disallowed.")
                _validate_tool_call_args(call["name"], call["args"], supported_cities=supported_cities)
                calls[call["id"]] = call["name"]
                tool_calls.append({"type": "tool_call", "id": call["id"],
                                   "name": call["name"], "args": call["args"]})
            messages.append(AIMessage(content=content, tool_calls=tool_calls, id=message_id))
        elif kind == "tool" and set(raw) in (
            {"type", "content", "tool_call_id", "name"},
            {"type", "id", "content", "tool_call_id", "name"},
        ):
            call_id = raw["tool_call_id"]
            name = raw["name"]
            if not isinstance(call_id, str) or call_id not in calls or call_id in replies:
                raise InvalidConversationState("Stored tool result linkage is invalid.")
            if name is not None and (not isinstance(name, str) or name != calls[call_id]):
                raise InvalidConversationState("Stored tool result name is invalid.")
            content = _tool_message_content(calls[call_id], raw["content"])
            replies.add(call_id)
            messages.append(ToolMessage(content=content, tool_call_id=call_id, name=name, id=message_id))
        else:
            raise InvalidConversationState("Stored conversation message type is unsupported.")
    if set(calls) != replies:
        raise InvalidConversationState("Stored tool-call linkage is incomplete.")
    state = validated.model_dump(mode="python", exclude={"messages", "known_request_details"})
    state["known_request_details"] = safe_details
    state["messages"] = messages
    return state


def deserialize_conversation_state(payload: Any, *, supported_cities: Any = None) -> dict[str, Any]:
    """Restore state while normalizing malformed persistence into a safe error."""
    try:
        return _deserialize_conversation_state(payload, supported_cities=supported_cities)
    except InvalidConversationState:
        raise
    except Exception:
        raise InvalidConversationState("Stored conversation state is malformed.") from None


def create_conversation_session(
    db: Session, *, user_id: UUID, state: Mapping[str, Any], supported_cities: Any = None
) -> ConversationSession:
    """Create a version-one session owned by the authenticated user."""
    row = ConversationSession(
        user_id=user_id,
        conversation_state=serialize_conversation_state(state, supported_cities=supported_cities),
        version=1,
    )
    db.add(row)
    db.flush()
    return row


def load_conversation_session(
    db: Session, *, session_id: UUID, user_id: UUID, supported_cities: Any = None
) -> ConversationSession:
    """Load and validate a session only if its owner matches the caller."""
    row = db.scalar(select(ConversationSession).where(
        ConversationSession.id == session_id, ConversationSession.user_id == user_id
    ))
    if row is None:
        raise ConversationSessionNotFound("Conversation session was not found.")
    deserialize_conversation_state(row.conversation_state, supported_cities=supported_cities)
    return row


def save_conversation_state(
    db: Session,
    *,
    session_id: UUID,
    user_id: UUID,
    expected_version: int,
    state: Mapping[str, Any],
    supported_cities: Any = None,
) -> ConversationSession:
    """Save state with an atomic owner-and-version conditional update."""
    if isinstance(expected_version, bool) or not isinstance(expected_version, int) or expected_version < 1:
        raise ValueError("expected_version must be a positive integer")
    encoded = serialize_conversation_state(state, supported_cities=supported_cities)
    result = db.execute(
        update(ConversationSession)
        .where(
            ConversationSession.id == session_id,
            ConversationSession.user_id == user_id,
            ConversationSession.version == expected_version,
        )
        .values(
            conversation_state=encoded,
            version=ConversationSession.version + 1,
            updated_at=func.now(),
        )
        .execution_options(synchronize_session=False)
    )
    if result.rowcount != 1:
        owned = db.scalar(select(ConversationSession.id).where(
            ConversationSession.id == session_id, ConversationSession.user_id == user_id
        ))
        if owned is None:
            raise ConversationSessionNotFound("Conversation session was not found.")
        raise ConversationSessionVersionConflict("Conversation session has a newer version.")
    row = db.scalar(
        select(ConversationSession)
        .where(ConversationSession.id == session_id, ConversationSession.user_id == user_id)
        .execution_options(populate_existing=True)
    )
    if row is None:
        raise ConversationSessionNotFound("Conversation session was not found.")
    return row
