from __future__ import annotations

import asyncio
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from agent.tools import cart as cart_tools
from agent.tools.cart import CartToolError, add_to_cart, view_cart


def _result(payload: Any = None, *, is_error: bool = False):
    return SimpleNamespace(is_error=is_error, structured_content=payload, content=[])


def _config(token="Bearer cart-token"):
    return {"configurable": {"mcp_url": "http://localhost:8001/mcp", "authorization": token}}


def _cart(**overrides):
    return {
        "id": str(uuid4()), "user_id": str(uuid4()), "restaurant_id": "R001", "status": "active",
        "version": 2, "items": [{"id": str(uuid4()), "dish_id": "D0001", "quantity": 2, "unit_price": 125.5}],
        "created_at": "2026-12-24T10:00:00Z", "updated_at": "2026-12-24T10:01:00Z",
        "subtotal": 251.0, "validation_warnings": [],
    } | overrides


def test_schema_has_exactly_dish_id_and_quantity():
    schema = add_to_cart.tool_call_schema.model_json_schema()
    assert add_to_cart.name == "add_to_cart"
    assert set(schema["properties"]) == {"dish_id", "quantity"}


@pytest.mark.anyio
async def test_add_forwards_token_and_arguments_and_sanitizes_full_cart(monkeypatch):
    calls = []

    async def fake_call(url, token, name, arguments):
        calls.append((url, token, name, arguments))
        return _result(_cart(private="omit", items=[_cart()["items"][0] | {"extra": "omit"}]))

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    result = await add_to_cart.ainvoke({"dish_id": "D0001", "quantity": 2}, config=_config("bEaReR unchanged"))
    assert calls == [("http://localhost:8001/mcp", "bEaReR unchanged", "add_to_cart", {"dish_id": "D0001", "quantity": 2})]
    assert "user_id" not in result and "id" not in result and "version" not in result
    assert result["subtotal"] == Decimal("251.0")
    assert result["items"] == [{"dish_id": "D0001", "quantity": 2, "unit_price": Decimal("125.5")}]


@pytest.mark.anyio
async def test_invalid_and_extra_arguments_rejected_before_call(monkeypatch):
    called = False

    async def fake_call(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    for args in ({"dish_id": "D0001", "quantity": 1, "user_id": "x"}, {"dish_id": "bad", "quantity": 0}):
        with pytest.raises(Exception):
            await add_to_cart.ainvoke(args, config=_config())
    assert not called


@pytest.mark.anyio
async def test_malformed_response_and_transport_error_are_safe(monkeypatch):
    async def malformed(*args, **kwargs):
        return _result(_cart(items=[{"dish_id": {"private": "sentinel"}}]))

    monkeypatch.setattr(cart_tools, "call_mcp_tool", malformed)
    with pytest.raises(CartToolError) as error:
        await add_to_cart.ainvoke({"dish_id": "D0001", "quantity": 1}, config=_config())
    assert str(error.value) == "Cart response is invalid." and "sentinel" not in str(error.value)

    async def broken(*args, **kwargs):
        raise RuntimeError("Bearer secret private response")

    monkeypatch.setattr(cart_tools, "call_mcp_tool", broken)
    with pytest.raises(CartToolError) as error:
        await add_to_cart.ainvoke({"dish_id": "D0001", "quantity": 1}, config=_config("Bearer secret"))
    assert str(error.value) == "Cart update is unavailable."


@pytest.mark.anyio
async def test_concurrent_mutations_keep_tokens_and_results_isolated(monkeypatch):
    received = []

    async def fake_call(url, token, name, arguments):
        received.append((token, arguments["dish_id"]))
        await asyncio.sleep(0.01 if token.endswith("first") else 0)
        return _result(_cart(items=[{"id": str(uuid4()), "dish_id": arguments["dish_id"], "quantity": 1, "unit_price": 10}]))

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    first, second = await asyncio.gather(
        add_to_cart.ainvoke({"dish_id": "D0001", "quantity": 1}, config=_config("Bearer first")),
        add_to_cart.ainvoke({"dish_id": "D0002", "quantity": 1}, config=_config("Bearer second")),
    )
    assert sorted(received) == [("Bearer first", "D0001"), ("Bearer second", "D0002")]
    assert first["items"][0]["dish_id"] == "D0001" and second["items"][0]["dish_id"] == "D0002"


@pytest.mark.anyio
@pytest.mark.parametrize("quantity", [0, -1, "2", {"nested": 2}, None])
async def test_invalid_nested_item_quantity_is_rejected(monkeypatch, quantity):
    async def fake_call(*args, **kwargs):
        return _result(_cart(items=[{"id": str(uuid4()), "dish_id": "D0001", "quantity": quantity, "unit_price": 2}]))

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    with pytest.raises(CartToolError, match="Cart response is invalid"):
        await add_to_cart.ainvoke({"dish_id": "D0001", "quantity": 1}, config=_config())


@pytest.mark.anyio
@pytest.mark.parametrize("price", [-0.01, float("inf"), float("nan"), "not-a-price", {"amount": 10}])
async def test_invalid_item_unit_price_is_rejected(monkeypatch, price):
    async def fake_call(*args, **kwargs):
        return _result(_cart(items=[{"id": str(uuid4()), "dish_id": "D0001", "quantity": 1, "unit_price": price}]))

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    with pytest.raises(CartToolError, match="Cart response is invalid"):
        await add_to_cart.ainvoke({"dish_id": "D0001", "quantity": 1}, config=_config())


@pytest.mark.anyio
@pytest.mark.parametrize("subtotal", [-1, float("inf"), float("nan"), "not-a-subtotal", [251]])
async def test_invalid_cart_subtotal_is_rejected(monkeypatch, subtotal):
    async def fake_call(*args, **kwargs):
        return _result(_cart(subtotal=subtotal))

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    with pytest.raises(CartToolError, match="Cart response is invalid"):
        await add_to_cart.ainvoke({"dish_id": "D0001", "quantity": 1}, config=_config())


@pytest.mark.anyio
@pytest.mark.parametrize(
    "changes",
    [
        {"created_at": "__missing__"},
        {"created_at": None},
        {"created_at": "yesterday-ish"},
        {"updated_at": "__missing__"},
        {"updated_at": None},
        {"updated_at": "not-a-timestamp"},
    ],
)
async def test_required_timestamps_reject_missing_null_and_malformed(monkeypatch, changes):
    payload = _cart()
    for key, value in changes.items():
        if value == "__missing__":
            payload.pop(key)
        else:
            payload[key] = value

    async def fake_call(*args, **kwargs):
        return _result(payload)

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    with pytest.raises(CartToolError, match="Cart response is invalid"):
        await add_to_cart.ainvoke({"dish_id": "D0001", "quantity": 1}, config=_config())


@pytest.mark.anyio
@pytest.mark.parametrize(
    "warnings",
    [
        [{"dish_id": "D0001"}],
        [{"dish_id": {"nested": True}, "dish_name": "Soup", "code": "spice_level_unknown", "message": "unknown"}],
        [{"dish_id": "D0001", "dish_name": ["Soup"], "code": "spice_level_unknown", "message": "unknown"}],
        [{"dish_id": "D0001", "dish_name": "Soup", "code": "other", "message": "unknown"}],
        [None],
    ],
)
async def test_malformed_validation_warnings_are_rejected(monkeypatch, warnings):
    async def fake_call(*args, **kwargs):
        return _result(_cart(validation_warnings=warnings))

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    with pytest.raises(CartToolError, match="Cart response is invalid"):
        await add_to_cart.ainvoke({"dish_id": "D0001", "quantity": 1}, config=_config())


@pytest.mark.anyio
@pytest.mark.parametrize("restaurant_id", [None, "R001"])
async def test_valid_nullable_or_string_restaurant_id_is_preserved(monkeypatch, restaurant_id):
    async def fake_call(*args, **kwargs):
        return _result(_cart(restaurant_id=restaurant_id, items=[]))

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    output = await add_to_cart.ainvoke({"dish_id": "D0001", "quantity": 1}, config=_config())
    assert output["restaurant_id"] == restaurant_id


@pytest.mark.anyio
async def test_invalid_restaurant_id_scalar_is_rejected(monkeypatch):
    async def fake_call(*args, **kwargs):
        return _result(_cart(restaurant_id={"id": "R001"}))

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    with pytest.raises(CartToolError, match="Cart response is invalid"):
        await add_to_cart.ainvoke({"dish_id": "D0001", "quantity": 1}, config=_config())


@pytest.mark.anyio
async def test_valid_and_malformed_items_reject_entire_cart_without_partial_result(monkeypatch):
    async def fake_call(*args, **kwargs):
        return _result(_cart(items=[
            {"id": str(uuid4()), "dish_id": "D0001", "quantity": 1, "unit_price": 10},
            {"id": str(uuid4()), "dish_id": "D0002", "quantity": 0, "unit_price": 20},
        ]))

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    with pytest.raises(CartToolError) as error:
        await add_to_cart.ainvoke({"dish_id": "D0001", "quantity": 1}, config=_config())
    assert str(error.value) == "Cart response is invalid."


def test_view_cart_has_zero_model_visible_arguments():
    schema = view_cart.tool_call_schema.model_json_schema()
    assert view_cart.name == "view_cart"
    assert schema.get("properties", {}) == {}


@pytest.mark.anyio
async def test_view_cart_rejects_all_supplied_arguments_before_call(monkeypatch):
    called = False

    async def fake_call(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    with pytest.raises(Exception):
        await view_cart.ainvoke({"user_id": "attacker"}, config=_config())
    assert not called


def _view_call(*, name="view_cart", args=None, call_id="call-1", **extra):
    return {"type": "tool_call", "name": name, "args": {} if args is None else args, "id": call_id, **extra}


@pytest.mark.anyio
async def test_view_cart_accepts_valid_empty_tool_call_wrapper(monkeypatch):
    async def fake_call(*args, **kwargs):
        return _result(_cart(items=[]))

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    result = await view_cart.ainvoke(_view_call(), config=_config())
    assert result.tool_call_id == "call-1"
    assert "items" in result.content


@pytest.mark.anyio
@pytest.mark.parametrize(
    "tool_call",
    [
        _view_call(args={"user_id": "unexpected"}),
        _view_call(args={"other": "value"}),
        _view_call(name="add_to_cart"),
        _view_call(call_id=""),
        _view_call(id="call-1", malformed=True),
        {"type": "tool_call", "name": "view_cart", "args": {}, "id": 1},
        {"type": "tool_call", "name": "view_cart", "args": [], "id": "call-1"},
    ],
)
async def test_view_cart_rejects_invalid_tool_call_wrappers_before_client(monkeypatch, tool_call):
    calls = 0

    async def fake_call(*args, **kwargs):
        nonlocal calls
        calls += 1

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    with pytest.raises(ValueError):
        await view_cart.ainvoke(tool_call, config=_config())
    assert calls == 0


@pytest.mark.anyio
async def test_view_cart_runs_inside_actual_langgraph_toolnode(monkeypatch):
    calls = 0

    async def fake_call(*args, **kwargs):
        nonlocal calls
        calls += 1
        return _result(_cart(items=[]))

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode([view_cart]))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    app = graph.compile()
    output = await app.ainvoke(
        {"messages": [AIMessage(content="", tool_calls=[_view_call(call_id="graph-call")])]},
        config=_config(),
    )
    assert calls == 1
    tool_message = output["messages"][-1]
    assert tool_message.tool_call_id == "graph-call"
    assert "items" in tool_message.content


@pytest.mark.anyio
async def test_view_cart_empty_and_populated_responses(monkeypatch):
    calls = []

    async def fake_call(url, token, name, arguments):
        calls.append((url, token, name, arguments))
        return _result(_cart(items=[] if len(calls) == 1 else _cart()["items"]))

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    empty = await view_cart.ainvoke({}, config=_config("Bearer view-exact"))
    populated = await view_cart.ainvoke({}, config=_config("Bearer view-exact"))
    assert calls == [
        ("http://localhost:8001/mcp", "Bearer view-exact", "view_cart", {}),
        ("http://localhost:8001/mcp", "Bearer view-exact", "view_cart", {}),
    ]
    assert empty["items"] == []
    assert len(populated["items"]) == 1
    for cart in (empty, populated):
        assert not {"user_id", "id", "version", "created_at", "updated_at"} & set(cart)


@pytest.mark.anyio
async def test_view_cart_nested_response_validation_is_atomic_and_safe(monkeypatch):
    async def fake_call(*args, **kwargs):
        return _result(_cart(items=[
            {"id": str(uuid4()), "dish_id": "D0001", "quantity": 1, "unit_price": 10},
            {"id": str(uuid4()), "dish_id": "D0002", "quantity": {"secret": True}, "unit_price": 20},
        ]))

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    with pytest.raises(CartToolError) as error:
        await view_cart.ainvoke({}, config=_config())
    assert str(error.value) == "Cart response is invalid."
    assert "secret" not in str(error.value)


@pytest.mark.anyio
async def test_view_cart_transport_failure_is_generic(monkeypatch):
    async def fail(*args, **kwargs):
        raise RuntimeError("Bearer private-token internal-detail")

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fail)
    with pytest.raises(CartToolError) as error:
        await view_cart.ainvoke({}, config=_config("Bearer private-token"))
    assert str(error.value) == "Cart retrieval is unavailable."
    assert "private-token" not in str(error.value) and "internal-detail" not in str(error.value)


@pytest.mark.anyio
async def test_view_cart_concurrent_invocations_keep_tokens_and_responses_isolated(monkeypatch):
    calls = []

    async def fake_call(url, token, name, arguments):
        calls.append((token, arguments))
        await asyncio.sleep(0.01 if token.endswith("first") else 0)
        dish_id = "D0001" if token.endswith("first") else "D0002"
        return _result(_cart(items=[{"id": str(uuid4()), "dish_id": dish_id, "quantity": 1, "unit_price": 5}]))

    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    first, second = await asyncio.gather(
        view_cart.ainvoke({}, config=_config("Bearer first")),
        view_cart.ainvoke({}, config=_config("Bearer second")),
    )
    assert sorted(calls) == [("Bearer first", {}), ("Bearer second", {})]
    assert first["items"][0]["dish_id"] == "D0001"
    assert second["items"][0]["dish_id"] == "D0002"

@pytest.mark.anyio
async def test_add_to_cart_runs_in_compiled_toolnode_with_serialized_decimals(monkeypatch):
    from agent.tools import add_to_cart as tool
    calls = []
    async def fake_call(url, token, name, arguments):
        calls.append((token, name, arguments))
        return _result(_cart(subtotal="250.250000000000000001", items=[{
            "id": str(uuid4()), "dish_id": "D0001", "quantity": 2, "unit_price": "125.1250000000000000005",
        }]))
    monkeypatch.setattr(cart_tools, "call_mcp_tool", fake_call)
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode([tool]))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    result = await graph.compile().ainvoke({"messages": [AIMessage(content="", tool_calls=[{
        "type": "tool_call", "name": "add_to_cart", "args": {"dish_id": "D0001", "quantity": 2}, "id": "add-call",
    }])]}, config=_config("Bearer graph-cart"))
    message = result["messages"][-1]
    assert message.tool_call_id == "add-call" and "125.1250000000000000005" in str(message.content)
    assert calls == [("Bearer graph-cart", "add_to_cart", {"dish_id": "D0001", "quantity": 2})]
