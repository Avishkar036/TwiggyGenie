from __future__ import annotations

import asyncio
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest

from agent.tools import menu as menu_tools
from agent.tools.menu import MenuToolError, get_menu


def _result(payload: Any = None, *, is_error: bool = False):
    return SimpleNamespace(is_error=is_error, structured_content=payload, content=[])


def _config(token: str = "Bearer menu-token"):
    return {"configurable": {"mcp_url": "http://localhost:8001/mcp", "authorization": token}}


def _restaurant(**overrides):
    value = {
        "id": "R001", "name": "Leaf", "city": "Bengaluru", "cuisine": "South Indian",
        "description": "untrusted restaurant description", "lat": 13.04, "lng": 77.61,
        "rating": 4.5, "open_hours": "10:00-22:00", "is_open": True, "price_band": 2,
    }
    return value | overrides


def _dish(**overrides):
    value = {
        "id": "D0001", "restaurant_id": "R001", "name": "untrusted dish text",
        "veg_type": "veg", "jain_friendly": True, "spice_level": 0,
        "allergens": ["peanut"], "price": 125.5, "prep_minutes": 15, "rating": 4.4,
    }
    return value | overrides


def test_get_menu_schema_contains_only_mcp_arguments() -> None:
    schema = get_menu.tool_call_schema.model_json_schema()
    assert get_menu.name == "get_menu"
    assert set(schema["properties"]) == {
        "restaurant_id", "veg_type", "jain_friendly", "max_price",
        "max_spice_level", "skip", "limit",
    }
    assert not {"authorization", "mcp_url", "user_id"} & set(schema["properties"])


@pytest.mark.anyio
async def test_menu_forwards_exact_arguments_and_sanitizes_response(monkeypatch) -> None:
    calls = []

    async def fake_call(url, token, name, arguments):
        calls.append((url, token, name, arguments))
        return _result({
            "restaurant": _restaurant(user_id="private"),
            "dishes": [_dish(user_id="private", internal="omit")],
            "private": "omit",
        })

    monkeypatch.setattr(menu_tools, "call_mcp_tool", fake_call)
    result = await get_menu.ainvoke(
        {"restaurant_id": "R001", "veg_type": "veg", "jain_friendly": True,
         "max_price": Decimal("120.50"), "max_spice_level": 3, "skip": 2, "limit": 8},
        config=_config("bEaReR exact-token"),
    )
    assert calls == [("http://localhost:8001/mcp", "bEaReR exact-token", "get_menu", {
        "restaurant_id": "R001", "skip": 2, "limit": 8, "veg_type": "veg",
        "jain_friendly": True, "max_price": "120.50", "max_spice_level": 3,
    })]
    assert result["restaurant"] == {
        "id": "R001", "name": "Leaf", "city": "Bengaluru", "cuisine": "South Indian",
        "rating": Decimal("4.5"), "price_band": 2, "is_open": True, "open_hours": "10:00-22:00",
    }
    assert result["dishes"] == [{
        "id": "D0001", "restaurant_id": "R001", "name": "untrusted dish text",
        "veg_type": "veg", "jain_friendly": True, "spice_level": 0, "allergens": ["peanut"],
        "price": Decimal("125.5"), "prep_minutes": 15, "rating": Decimal("4.4"),
    }]


@pytest.mark.anyio
@pytest.mark.parametrize("arguments", [{"user_id": "x"}, {"extra": True}])
async def test_undeclared_arguments_rejected_before_mcp(monkeypatch, arguments) -> None:
    called = False

    async def fake_call(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(menu_tools, "call_mcp_tool", fake_call)
    with pytest.raises(Exception):
        await get_menu.ainvoke({"restaurant_id": "R001", **arguments}, config=_config())
    assert not called


@pytest.mark.anyio
async def test_invalid_arguments_rejected(monkeypatch) -> None:
    with pytest.raises(Exception):
        await get_menu.ainvoke({"restaurant_id": "bad", "veg_type": "fish"}, config=_config())


@pytest.mark.anyio
async def test_malformed_response_is_generic_and_rejects_whole_batch(monkeypatch) -> None:
    async def fake_call(*args, **kwargs):
        return _result({"restaurant": _restaurant(), "dishes": [_dish(), {"id": {"secret": "payload"}}]})

    monkeypatch.setattr(menu_tools, "call_mcp_tool", fake_call)
    with pytest.raises(MenuToolError) as error:
        await get_menu.ainvoke({"restaurant_id": "R001"}, config=_config())
    assert str(error.value) == "Menu response is invalid."
    assert "secret" not in str(error.value)


@pytest.mark.anyio
async def test_mcp_and_transport_errors_are_safe(monkeypatch) -> None:
    async def fail(*args, **kwargs):
        raise RuntimeError("Bearer top-secret private payload")

    monkeypatch.setattr(menu_tools, "call_mcp_tool", fail)
    with pytest.raises(MenuToolError) as error:
        await get_menu.ainvoke({"restaurant_id": "R001"}, config=_config("Bearer top-secret"))
    assert str(error.value) == "Menu retrieval is unavailable."
    assert "top-secret" not in str(error.value) and "private payload" not in str(error.value)


@pytest.mark.anyio
async def test_concurrent_calls_keep_tokens_and_results_isolated(monkeypatch) -> None:
    calls = []

    async def fake_call(url, token, name, arguments):
        calls.append((token, arguments["restaurant_id"]))
        await asyncio.sleep(0.01 if token.endswith("first") else 0)
        return _result({"restaurant": _restaurant(id=arguments["restaurant_id"]), "dishes": []})

    monkeypatch.setattr(menu_tools, "call_mcp_tool", fake_call)
    first, second = await asyncio.gather(
        get_menu.ainvoke({"restaurant_id": "R001"}, config=_config("Bearer first")),
        get_menu.ainvoke({"restaurant_id": "R002"}, config=_config("Bearer second")),
    )
    assert sorted(calls) == [("Bearer first", "R001"), ("Bearer second", "R002")]
    assert first["restaurant"]["id"] == "R001"
    assert second["restaurant"]["id"] == "R002"

@pytest.mark.anyio
async def test_get_menu_runs_in_compiled_toolnode_with_serialized_decimals(monkeypatch):
    from langchain_core.messages import AIMessage, ToolMessage
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode
    from agent.tools import get_menu as tool

    calls = []
    async def fake_call(url, token, name, arguments):
        calls.append((token, name, arguments))
        return _result({"restaurant": _restaurant(lat="13.1234567890123456789", lng="77.9", rating="4.75"),
                        "dishes": [_dish(price="125.1234567890123456789", rating="4.6")]})
    monkeypatch.setattr(menu_tools, "call_mcp_tool", fake_call)
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode([tool]))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    result = await graph.compile().ainvoke({"messages": [AIMessage(content="", tool_calls=[{
        "type": "tool_call", "name": "get_menu", "args": {"restaurant_id": "R001"}, "id": "menu-call",
    }])]}, config=_config("Bearer graph-menu"))
    message = result["messages"][-1]
    assert isinstance(message, ToolMessage) and message.tool_call_id == "menu-call"
    assert calls == [("Bearer graph-menu", "get_menu", {"restaurant_id": "R001", "skip": 0, "limit": 20})]
    assert "125.1234567890123456789" in str(message.content)
