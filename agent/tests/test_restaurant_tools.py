from __future__ import annotations

import asyncio
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from agent.tools import AGENT_TOOLS, restaurants as restaurant_tools
from agent.tools.restaurants import RestaurantSearchError, search_restaurants


def _result(payload: Any = None, *, is_error: bool = False):
    return SimpleNamespace(
        is_error=is_error,
        structured_content=payload,
        content=[],
    )


def _config(authorization: str = "bEaReR request-token"):
    return {
        "configurable": {
            "mcp_url": "http://127.0.0.1:8001/mcp",
            "authorization": authorization,
        }
    }


def _restaurant(**overrides):
    row = {
        "id": "R001",
        "name": "Leaf Kitchen",
        "city": "Bengaluru",
        "cuisine": "South Indian",
        "description": "Fresh meals",
        "lat": 13.04221,
        "lng": 77.61355,
        "rating": 4.7,
        "open_hours": "10:00-23:00",
        "is_open": True,
        "price_band": 2,
    }
    row.update(overrides)
    return row


def test_search_restaurants_has_exact_model_visible_schema() -> None:
    schema = search_restaurants.tool_call_schema.model_json_schema()

    assert search_restaurants.name == "search_restaurants"
    assert set(schema["properties"]) == {
        "city",
        "cuisine",
        "veg_available",
        "min_rating",
        "skip",
        "limit",
    }
    assert "user_id" not in schema["properties"]
    assert "authorization" not in schema["properties"]
    assert "mcp_url" not in schema["properties"]


@pytest.mark.anyio
async def test_search_forwards_supported_arguments_and_invocation_authorization(monkeypatch) -> None:
    calls: list[tuple[Any, ...]] = []

    async def fake_call(mcp_url, authorization, tool_name, arguments):
        calls.append((mcp_url, authorization, tool_name, arguments))
        return _result([_restaurant(user_id="private")])

    monkeypatch.setattr(restaurant_tools, "call_mcp_tool", fake_call)
    output = await search_restaurants.ainvoke(
        {
            "city": "Bengaluru",
            "cuisine": "South Indian",
            "veg_available": True,
            "min_rating": Decimal("4.25"),
            "skip": 3,
            "limit": 9,
        },
        config=_config(),
    )

    assert calls == [
        (
            "http://127.0.0.1:8001/mcp",
            "bEaReR request-token",
            "search_restaurants",
            {
                "city": "Bengaluru",
                "cuisine": "South Indian",
                "veg_available": True,
                "min_rating": "4.25",
                "skip": 3,
                "limit": 9,
            },
        )
    ]
    assert output == [
        {
            "id": "R001",
            "name": "Leaf Kitchen",
            "city": "Bengaluru",
            "cuisine": "South Indian",
            "rating": Decimal("4.7"),
            "price_band": 2,
            "is_open": True,
            "open_hours": "10:00-23:00",
        }
    ]


@pytest.mark.anyio
async def test_missing_authorization_fails_before_mcp_call(monkeypatch) -> None:
    called = False

    async def fake_call(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(restaurant_tools, "call_mcp_tool", fake_call)
    with pytest.raises(RestaurantSearchError, match="Authentication context is required"):
        await search_restaurants.ainvoke({}, config={"configurable": {"mcp_url": "http://localhost/mcp"}})
    assert called is False


@pytest.mark.anyio
async def test_user_id_is_rejected_before_mcp_call(monkeypatch) -> None:
    called = False

    async def fake_call(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(restaurant_tools, "call_mcp_tool", fake_call)
    with pytest.raises(Exception):
        await search_restaurants.ainvoke({"user_id": "attacker"}, config=_config())
    assert called is False


@pytest.mark.anyio
async def test_mcp_error_is_returned_as_safe_error(monkeypatch) -> None:
    async def fake_call(*args, **kwargs):
        return _result(is_error=True)

    monkeypatch.setattr(restaurant_tools, "call_mcp_tool", fake_call)
    with pytest.raises(RestaurantSearchError, match="Restaurant search failed") as error:
        await search_restaurants.ainvoke({}, config=_config())
    assert "request-token" not in str(error.value)


@pytest.mark.anyio
async def test_transport_error_is_sanitized(monkeypatch) -> None:
    async def fake_call(*args, **kwargs):
        raise RuntimeError("Bearer secret-token private upstream body")

    monkeypatch.setattr(restaurant_tools, "call_mcp_tool", fake_call)
    with pytest.raises(RestaurantSearchError) as error:
        await search_restaurants.ainvoke({}, config=_config("Bearer secret-token"))
    assert str(error.value) == "Restaurant search is unavailable."
    assert "secret-token" not in str(error.value)
    assert "private upstream body" not in str(error.value)


@pytest.mark.anyio
async def test_valid_response_is_sanitized_and_preserves_schema_values(monkeypatch) -> None:
    async def fake_call(*args, **kwargs):
        return _result([_restaurant(user_id="private", internal_flag="ignore")])

    monkeypatch.setattr(restaurant_tools, "call_mcp_tool", fake_call)
    output = await search_restaurants.ainvoke({}, config=_config())

    assert output == [
        {
            "id": "R001",
            "name": "Leaf Kitchen",
            "city": "Bengaluru",
            "cuisine": "South Indian",
            "rating": Decimal("4.7"),
            "price_band": 2,
            "is_open": True,
            "open_hours": "10:00-23:00",
        }
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("restaurant_id", "rating"),
    [
        ("restaurant-west", 4.7),
        ("R001", 6.25),
    ],
)
async def test_response_accepts_schema_valid_id_and_decimal_rating(
    monkeypatch, restaurant_id, rating
) -> None:
    async def fake_call(*args, **kwargs):
        return _result([_restaurant(id=restaurant_id, rating=rating)])

    monkeypatch.setattr(restaurant_tools, "call_mcp_tool", fake_call)
    output = await search_restaurants.ainvoke({}, config=_config())

    assert output[0]["id"] == restaurant_id
    assert output[0]["rating"] == Decimal(str(rating))


@pytest.mark.anyio
@pytest.mark.parametrize(
    "overrides",
    [
        {"name": {"nested": "value"}},
        {"id": {"nested": "R001"}},
        {"rating": "high"},
        {"rating": [4.7]},
        {"is_open": "true"},
        {"is_open": [True]},
        {"city": ["Bengaluru"]},
        {"price_band": 2.0},
    ],
)
async def test_invalid_row_is_rejected_without_exposing_payload(monkeypatch, overrides) -> None:
    private = "UPSTREAM_PRIVATE_SENTINEL"

    async def fake_call(*args, **kwargs):
        return _result([_restaurant(**(overrides | {"name": overrides.get("name", private)}))])

    monkeypatch.setattr(restaurant_tools, "call_mcp_tool", fake_call)
    with pytest.raises(RestaurantSearchError) as error:
        await search_restaurants.ainvoke({}, config=_config())
    assert str(error.value) == "Restaurant search returned an invalid response."
    assert private not in str(error.value)
    assert "nested" not in str(error.value)


@pytest.mark.anyio
async def test_malformed_row_and_mixed_valid_invalid_rows_fail_as_a_whole(monkeypatch) -> None:
    async def fake_call(*args, **kwargs):
        return _result([_restaurant(), {"id": "R002", "name": "private malformed row"}])

    monkeypatch.setattr(restaurant_tools, "call_mcp_tool", fake_call)
    with pytest.raises(RestaurantSearchError) as error:
        await search_restaurants.ainvoke({}, config=_config())
    assert str(error.value) == "Restaurant search returned an invalid response."
    assert "private malformed row" not in str(error.value)


@pytest.mark.anyio
async def test_concurrent_invocations_keep_authorization_and_results_isolated(monkeypatch) -> None:
    calls: list[tuple[str, str]] = []

    async def fake_call(mcp_url, authorization, tool_name, arguments):
        calls.append((authorization, arguments["city"]))
        await asyncio.sleep(0.01 if authorization.endswith("first") else 0)
        row = _restaurant(
            id="R001" if authorization.endswith("first") else "R002",
            name="First" if authorization.endswith("first") else "Second",
        )
        return _result([row])

    monkeypatch.setattr(restaurant_tools, "call_mcp_tool", fake_call)
    first, second = await asyncio.gather(
        search_restaurants.ainvoke({"city": "First city"}, config=_config("Bearer first")),
        search_restaurants.ainvoke({"city": "Second city"}, config=_config("Bearer second")),
    )

    assert sorted(calls) == [("Bearer first", "First city"), ("Bearer second", "Second city")]
    assert first[0]["id"] == "R001" and first[0]["name"] == "First"
    assert second[0]["id"] == "R002" and second[0]["name"] == "Second"


@pytest.mark.anyio
async def test_search_accepts_serialized_decimal_strings_without_precision_loss(monkeypatch):
    async def fake_call(*args, **kwargs):
        return _result([_restaurant(
            lat="13.1234567890123456789",
            lng="77.9876543210987654321",
            rating="4.9876543210123456789",
        )])

    monkeypatch.setattr(restaurant_tools, "call_mcp_tool", fake_call)
    output = await search_restaurants.ainvoke({}, config=_config())
    # Coordinates are validated against RestaurantRead, then excluded from the
    # model-facing projection. Rating remains customer-visible and precise.
    assert output[0]["rating"] == Decimal("4.9876543210123456789")


def test_central_registry_has_eight_unique_tools_and_expected_schemas():
    expected = {
        "search_restaurants": {"city", "cuisine", "veg_available", "min_rating", "skip", "limit"},
        "get_menu": {"restaurant_id", "veg_type", "jain_friendly", "max_price", "max_spice_level", "skip", "limit"},
        "add_to_cart": {"dish_id", "quantity"}, "view_cart": set(),
        "preview_order": {"delivery_latitude", "delivery_longitude"},
        "place_order": {"confirmation_id"}, "track_order": {"order_id"}, "cancel_order": {"order_id"},
    }
    assert len(AGENT_TOOLS) == 8
    assert len({item.name for item in AGENT_TOOLS}) == 8
    assert {item.name: set(item.tool_call_schema.model_json_schema()["properties"]) for item in AGENT_TOOLS} == expected


@pytest.mark.anyio
async def test_search_executes_through_compiled_toolnode(monkeypatch):
    from agent.tools import search_restaurants as tool

    calls = []

    async def fake_call(url, token, name, arguments):
        calls.append((token, name, arguments))
        return _result([_restaurant(lat="13.1234567890123456789", lng="77.9876543210987654321", rating="4.9876543210123456789")])

    monkeypatch.setattr(restaurant_tools, "call_mcp_tool", fake_call)
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode([tool], handle_tool_errors=True))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    result = await graph.compile().ainvoke({"messages": [AIMessage(content="", tool_calls=[{
        "type": "tool_call", "name": "search_restaurants", "args": {"city": "Bengaluru"}, "id": "search-call",
    }])]}, config=_config("Bearer graph-search"))
    message = result["messages"][-1]
    assert isinstance(message, ToolMessage) and message.tool_call_id == "search-call"
    assert calls == [("Bearer graph-search", "search_restaurants", {"skip": 0, "limit": 20, "city": "Bengaluru"})]
    assert "4.9876543210123456789" in str(message.content)


@pytest.mark.anyio
async def test_search_toolnode_returns_error_for_invalid_args_and_malformed_response(monkeypatch):
    from agent.tools import search_restaurants as tool

    calls = []
    async def fake_call(*args):
        calls.append(args)
        return _result([_restaurant(rating={"bad": True})])
    monkeypatch.setattr(restaurant_tools, "call_mcp_tool", fake_call)
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode([tool], handle_tool_errors=True))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    app = graph.compile()
    invalid = await app.ainvoke({"messages": [AIMessage(content="", tool_calls=[{
        "type": "tool_call", "name": "search_restaurants", "args": {"user_id": "x"}, "id": "invalid-search",
    }])]}, config=_config())
    assert "error" in invalid["messages"][-1].content.lower() and not calls
    malformed = await app.ainvoke({"messages": [AIMessage(content="", tool_calls=[{
        "type": "tool_call", "name": "search_restaurants", "args": {}, "id": "bad-search",
    }])]}, config=_config())
    assert isinstance(malformed["messages"][-1], ToolMessage)
    assert "error" in malformed["messages"][-1].content.lower() and len(calls) == 1
