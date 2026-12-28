from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from agent.tools import orders as order_tools
from agent.tools.orders import PreviewOrderError, preview_order


def _result(payload: Any = None, *, is_error=False):
    return SimpleNamespace(is_error=is_error, structured_content=payload, content=[])


def _config(token="Bearer order-token", **extra):
    return {"configurable": {"mcp_url": "http://localhost:8001/mcp", "authorization": token, **extra}}


def _response(**overrides):
    return {
        "restaurant": {"id": "R001", "name": "Leaf", "city": "Bengaluru", "cuisine": "South Indian",
                        "description": "untrusted", "lat": 13.0, "lng": 77.0, "rating": 4.5,
                        "open_hours": "10-22", "is_open": True, "price_band": 2},
        "items": [{"dish_id": "D0001", "dish_name": "untrusted dish", "quantity": 2,
                   "unit_price": 10, "line_total": 20}],
        "subtotal": 20, "currency": "INR", "requires_explicit_confirmation": False,
        "delivery_latitude": 13.1, "delivery_longitude": 77.1,
        "confirmation_id": str(uuid4()), "confirmation_expires_at": "2026-12-24T10:10:00Z",
    } | overrides


def test_preview_schema_exposes_only_delivery_coordinates():
    schema = preview_order.tool_call_schema.model_json_schema()
    assert preview_order.name == "preview_order"
    assert set(schema["properties"]) == {"delivery_latitude", "delivery_longitude"}


@pytest.mark.anyio
async def test_preview_forwards_coordinates_token_and_default_false(monkeypatch):
    calls = []

    async def fake_call(url, token, name, arguments):
        calls.append((url, token, name, arguments))
        return _result(_response())

    monkeypatch.setattr(order_tools, "call_mcp_tool", fake_call)
    await preview_order.ainvoke({"delivery_latitude": Decimal("13.123456789"), "delivery_longitude": Decimal("77.987654321")}, config=_config("bEaReR exact"))
    assert calls[0] == ("http://localhost:8001/mcp", "bEaReR exact", "preview_order", {
        "delivery_latitude": "13.123456789", "delivery_longitude": "77.987654321", "high_value_confirmed": False,
    })


@pytest.mark.anyio
async def test_high_value_true_requires_trusted_ack_context(monkeypatch):
    calls = []

    async def fake_call(url, token, name, arguments):
        calls.append(arguments)
        return _result(_response())

    monkeypatch.setattr(order_tools, "call_mcp_tool", fake_call)
    arguments = {"delivery_latitude": 13, "delivery_longitude": 77}
    await preview_order.ainvoke(arguments, config=_config())
    await preview_order.ainvoke(arguments, config=_config(high_value_acknowledged=True))
    await preview_order.ainvoke(arguments, config=_config(high_value_confirmed=True))
    assert [call["high_value_confirmed"] for call in calls] == [False, True, False]


@pytest.mark.anyio
@pytest.mark.parametrize("ack", [None, False, "true", 1, [], {}, 0])
async def test_only_exact_true_acknowledges_high_value_preview(monkeypatch, ack):
    calls = []

    async def fake_call(url, token, name, arguments):
        calls.append(arguments["high_value_confirmed"])
        return _result(_response())

    monkeypatch.setattr(order_tools, "call_mcp_tool", fake_call)
    context = {} if ack is None else {"high_value_acknowledged": ack}
    await preview_order.ainvoke({"delivery_latitude": 1, "delivery_longitude": 2}, config=_config(**context))
    assert calls == [False]


@pytest.mark.anyio
@pytest.mark.parametrize("coordinates", [(90.01, 0), (0, -180.01), (float("nan"), 0), ([], 0)])
async def test_invalid_coordinates_rejected_before_mcp(monkeypatch, coordinates):
    called = False

    async def fake_call(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(order_tools, "call_mcp_tool", fake_call)
    with pytest.raises(Exception):
        await preview_order.ainvoke({"delivery_latitude": coordinates[0], "delivery_longitude": coordinates[1]}, config=_config())
    assert not called


@pytest.mark.anyio
async def test_preview_response_is_validated_and_sanitized(monkeypatch):
    async def fake_call(*args, **kwargs):
        return _result(_response(user_id="private", internal="omit", restaurant={**_response()["restaurant"], "user_id": "private"}))

    monkeypatch.setattr(order_tools, "call_mcp_tool", fake_call)
    output = await preview_order.ainvoke({"delivery_latitude": 13.1, "delivery_longitude": 77.1}, config=_config())
    assert "user_id" not in output and "internal" not in output
    assert "description" not in output["restaurant"] and "lat" not in output["restaurant"]
    assert output["confirmation_id"] is not None
    assert output["items"][0]["line_total"] == "20"


@pytest.mark.anyio
async def test_confirmation_id_and_expiry_are_preserved_exactly(monkeypatch):
    confirmation_id = str(uuid4()).upper()
    expiry = "2027-01-02T03:04:05.123456+05:30"

    async def fake_call(*args, **kwargs):
        return _result(_response(confirmation_id=confirmation_id, confirmation_expires_at=expiry))

    monkeypatch.setattr(order_tools, "call_mcp_tool", fake_call)
    output = await preview_order.ainvoke({"delivery_latitude": 1, "delivery_longitude": 2}, config=_config())
    assert output["confirmation_id"] == confirmation_id
    assert output["confirmation_expires_at"] == expiry


@pytest.mark.anyio
@pytest.mark.parametrize("bad", [{"subtotal": -1}, {"currency": "USD"}, {"confirmation_id": "bad"},
                                   {"confirmation_expires_at": "bad"}, {"delivery_latitude": 91},
                                   {"confirmation_expires_at": "2026-12-24T10:10:00"},
                                   {"confirmation_expires_at": 123},
                                   {"items": [{"dish_id": {"private": 1}}]}])
async def test_malformed_preview_response_is_generic(monkeypatch, bad):
    async def fake_call(*args, **kwargs):
        return _result(_response(**bad))

    monkeypatch.setattr(order_tools, "call_mcp_tool", fake_call)
    with pytest.raises(PreviewOrderError) as error:
        await preview_order.ainvoke({"delivery_latitude": 13, "delivery_longitude": 77}, config=_config())
    assert str(error.value) == "Order preview response is invalid."
    assert "private" not in str(error.value)


@pytest.mark.anyio
async def test_transport_error_is_generic(monkeypatch):
    async def fail(*args, **kwargs):
        raise RuntimeError("Bearer secret internal payload")

    monkeypatch.setattr(order_tools, "call_mcp_tool", fail)
    with pytest.raises(PreviewOrderError) as error:
        await preview_order.ainvoke({"delivery_latitude": 13, "delivery_longitude": 77}, config=_config("Bearer secret"))
    assert str(error.value) == "Order preview is unavailable."


@pytest.mark.anyio
async def test_concurrent_preview_tokens_and_responses_are_isolated(monkeypatch):
    calls = []

    async def fake_call(url, token, name, arguments):
        calls.append((token, arguments["high_value_confirmed"]))
        await asyncio.sleep(0.01 if token.endswith("first") else 0)
        return _result(_response(subtotal=10 if token.endswith("first") else 20))

    monkeypatch.setattr(order_tools, "call_mcp_tool", fake_call)
    first, second = await asyncio.gather(
        preview_order.ainvoke({"delivery_latitude": 1, "delivery_longitude": 2}, config=_config("Bearer first", high_value_acknowledged=True)),
        preview_order.ainvoke({"delivery_latitude": 3, "delivery_longitude": 4}, config=_config("Bearer second")),
    )
    assert sorted(calls) == [("Bearer first", True), ("Bearer second", False)]
    assert first["subtotal"] == "10" and second["subtotal"] == "20"


@pytest.mark.anyio
async def test_preview_runs_in_compiled_toolnode_and_model_args_cannot_set_ack(monkeypatch):
    received = []

    async def fake_call(url, token, name, arguments):
        received.append((token, arguments["high_value_confirmed"]))
        return _result(_response())

    monkeypatch.setattr(order_tools, "call_mcp_tool", fake_call)
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode([preview_order]))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    app = graph.compile()
    clean_output = await app.ainvoke(
        {"messages": [AIMessage(content="", tool_calls=[{
            "type": "tool_call", "name": "preview_order", "args": {
                "delivery_latitude": 13, "delivery_longitude": 77,
            }, "id": "preview-call",
        }])]},
        config=_config("Bearer graph-token", high_value_acknowledged=True),
    )
    assert received == [("Bearer graph-token", True)]
    assert clean_output["messages"][-1].tool_call_id == "preview-call"

    malicious_output = await app.ainvoke(
        {"messages": [AIMessage(content="", tool_calls=[{
            "type": "tool_call", "name": "preview_order", "args": {
                "delivery_latitude": 13, "delivery_longitude": 77, "high_value_confirmed": True,
            }, "id": "malicious-preview-call",
        }])]},
        config=_config("Bearer graph-token", high_value_acknowledged=False),
    )
    assert received == [("Bearer graph-token", True)]
    assert malicious_output["messages"][-1].tool_call_id == "malicious-preview-call"
    assert "error" in malicious_output["messages"][-1].content.lower()


def _placed_response(**overrides):
    return {
        "id": str(uuid4()), "status": "PLACED",
        "restaurant": _response()["restaurant"],
        "items": [{"id": str(uuid4()), "dish_id": "D0001", "quantity": 2,
                    "unit_price": 10, "dish_name_snapshot": "untrusted dish"}],
        "subtotal": 20, "total": 20, "currency": "INR",
        "created_at": "2027-01-02T03:04:05Z", "eta_minutes": 35,
    } | overrides


def test_place_order_schema_has_no_model_controlled_arguments():
    from agent.tools.orders import place_order

    schema = place_order.tool_call_schema.model_json_schema()
    assert place_order.name == "place_order"
    assert schema.get("properties", {}) == {}
    assert not schema.get("properties")


@pytest.mark.anyio
async def test_place_order_validates_and_forwards_confirmation_string_unchanged(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import place_order

    confirmation_id = str(uuid4()).upper()
    received = []

    async def fake_call(url, token, name, arguments):
        received.append((url, token, name, arguments))
        return _result(_placed_response())

    monkeypatch.setattr(module, "call_mcp_tool", fake_call)
    output = await place_order.ainvoke({}, config=_config(
        "Bearer placement-token",
        trusted_order_confirmation_id=confirmation_id,
        trusted_order_placement_approved=True,
    ))
    assert received == [("http://localhost:8001/mcp", "Bearer placement-token", "place_order", {"confirmation_id": str(UUID(confirmation_id))})]
    assert output == {"status": "PLACED", "total": "20", "currency": "INR"}


@pytest.mark.anyio
async def test_place_order_invalid_uuid_never_calls_mcp(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import place_order

    called = False

    async def fake_call(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(module, "call_mcp_tool", fake_call)
    with pytest.raises(Exception):
        await place_order.ainvoke({}, config=_config(trusted_order_placement_approved=True, trusted_order_confirmation_id="not-a-uuid"))
    assert not called


@pytest.mark.anyio
async def test_place_order_malformed_response_and_transport_failure_are_safe(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import PlaceOrderError, place_order

    async def malformed(*args, **kwargs):
        return _result(_placed_response(total=-1, user_id="private"))

    monkeypatch.setattr(module, "call_mcp_tool", malformed)
    with pytest.raises(PlaceOrderError) as error:
        await place_order.ainvoke({}, config=_config(trusted_order_placement_approved=True, trusted_order_confirmation_id=str(uuid4())))
    assert str(error.value) == "Order placement response is invalid."
    assert "private" not in str(error.value)

    calls = 0

    async def uncertain(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise RuntimeError("Bearer secret internal response")

    monkeypatch.setattr(module, "call_mcp_tool", uncertain)
    with pytest.raises(PlaceOrderError) as error:
        await place_order.ainvoke({}, config=_config("Bearer secret", trusted_order_placement_approved=True, trusted_order_confirmation_id=str(uuid4())))
    assert calls == 1
    assert str(error.value) == "Order placement could not be confirmed; check order status before retrying."


@pytest.mark.anyio
async def test_place_order_concurrent_invocations_isolate_tokens(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import place_order

    received = []

    async def fake_call(url, token, name, arguments):
        received.append((token, arguments["confirmation_id"]))
        await asyncio.sleep(0.01 if token.endswith("first") else 0)
        return _result(_placed_response(id=str(uuid4())))

    monkeypatch.setattr(module, "call_mcp_tool", fake_call)
    first_id, second_id = str(uuid4()), str(uuid4())
    await asyncio.gather(
        place_order.ainvoke({}, config=_config(
            "Bearer first", trusted_order_confirmation_id=first_id, trusted_order_placement_approved=True
        )),
        place_order.ainvoke({}, config=_config(
            "Bearer second", trusted_order_confirmation_id=second_id, trusted_order_placement_approved=True
        )),
    )
    assert sorted(received) == sorted([("Bearer first", first_id), ("Bearer second", second_id)])


@pytest.mark.anyio
async def test_place_order_runs_in_compiled_toolnode(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import place_order

    received = []

    async def fake_call(url, token, name, arguments):
        received.append((token, arguments["confirmation_id"]))
        return _result(_placed_response())

    monkeypatch.setattr(module, "call_mcp_tool", fake_call)
    confirmation_id = str(uuid4())
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode([place_order]))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    app = graph.compile()
    output = await app.ainvoke(
        {"messages": [AIMessage(content="", tool_calls=[{
            "type": "tool_call", "name": "place_order", "args": {}, "id": "place-call",
        }])]},
        config=_config("Bearer graph-place", trusted_order_confirmation_id=confirmation_id,
                       trusted_order_placement_approved=True),
    )
    assert received == [("Bearer graph-place", confirmation_id)]
    assert output["messages"][-1].tool_call_id == "place-call"


def _tracking_response(**overrides):
    return {
        "id": str(uuid4()), "status": "PREPARING", "restaurant": _response()["restaurant"],
        "items": [{"id": str(uuid4()), "dish_id": "D0001", "quantity": 2,
                    "unit_price": 10, "dish_name_snapshot": "untrusted dish"}],
        "subtotal": 20, "delivery_fee": 0, "tax": 0, "total": 20, "currency": "INR",
        "created_at": "2027-01-02T03:04:05Z", "updated_at": "2027-01-02T03:05:05Z", "eta_minutes": 25,
    } | overrides


def _serialized_tracking_response(**overrides):
    """Mirror FastAPI/Pydantic JSON encoding for Commerce Decimal fields."""
    payload = _tracking_response(**overrides)
    payload["restaurant"] = {
        **payload["restaurant"], "lat": "13.1234567890123456789",
        "lng": "77.9876543210987654321", "rating": "4.75",
    }
    payload["items"] = [
        {**item, "unit_price": "10.125000000000000001"}
        for item in payload["items"]
    ]
    for field in ("subtotal", "delivery_fee", "tax", "total"):
        payload[field] = str(payload[field])
    return payload


def test_track_order_schema_contains_only_order_id():
    from agent.tools.orders import track_order

    schema = track_order.tool_call_schema.model_json_schema()
    assert track_order.name == "track_order"
    assert set(schema["properties"]) == {"order_id"}


@pytest.mark.anyio
async def test_track_order_validates_and_forwards_uuid_and_token_exactly(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import track_order

    order_id = str(uuid4()).upper()
    calls = []

    async def fake_call(url, token, name, arguments):
        calls.append((url, token, name, arguments))
        return _result(_tracking_response())

    monkeypatch.setattr(module, "call_mcp_tool", fake_call)
    output = await track_order.ainvoke({"order_id": order_id}, config=_config("Bearer exact-track"))
    assert calls == [("http://localhost:8001/mcp", "Bearer exact-track", "track_order", {"order_id": order_id})]
    projection = json.loads(output)
    assert projection["status"] == "PREPARING" and projection["eta_minutes"] == 25
    assert "user_id" not in projection and "id" not in projection["items"][0]
    assert "description" not in projection["restaurant"]


@pytest.mark.anyio
async def test_track_order_invalid_uuid_fails_before_mcp(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import track_order

    called = False

    async def fake_call(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(module, "call_mcp_tool", fake_call)
    with pytest.raises(Exception):
        await track_order.ainvoke({"order_id": "not-uuid"}, config=_config())
    assert not called


@pytest.mark.anyio
async def test_track_order_malformed_response_and_errors_are_safe(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import TrackOrderError, track_order

    async def malformed(*args, **kwargs):
        return _result(_tracking_response(total=-1, user_id="private"))

    monkeypatch.setattr(module, "call_mcp_tool", malformed)
    with pytest.raises(TrackOrderError) as error:
        await track_order.ainvoke({"order_id": str(uuid4())}, config=_config())
    assert str(error.value) == "Order tracking response is invalid."
    assert "private" not in str(error.value)

    calls = 0

    async def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise RuntimeError("Bearer secret private detail")

    monkeypatch.setattr(module, "call_mcp_tool", fail)
    with pytest.raises(TrackOrderError) as error:
        await track_order.ainvoke({"order_id": str(uuid4())}, config=_config("Bearer secret"))
    assert calls == 1
    assert str(error.value) == "Order tracking is unavailable."


@pytest.mark.anyio
async def test_track_order_concurrent_invocations_keep_tokens_isolated(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import track_order

    received = []

    async def fake_call(url, token, name, arguments):
        received.append((token, arguments["order_id"]))
        await asyncio.sleep(0.01 if token.endswith("first") else 0)
        return _result(_tracking_response(id=arguments["order_id"]))

    monkeypatch.setattr(module, "call_mcp_tool", fake_call)
    first_id, second_id = str(uuid4()), str(uuid4())
    first, second = await asyncio.gather(
        track_order.ainvoke({"order_id": first_id}, config=_config("Bearer first")),
        track_order.ainvoke({"order_id": second_id}, config=_config("Bearer second")),
    )
    assert sorted(received) == sorted([("Bearer first", first_id), ("Bearer second", second_id)])
    assert json.loads(first)["id"] == first_id and json.loads(second)["id"] == second_id


@pytest.mark.anyio
async def test_track_order_runs_in_compiled_toolnode(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import track_order

    order_id = str(uuid4())
    calls = []

    async def fake_call(url, token, name, arguments):
        calls.append((token, arguments["order_id"]))
        return _result(_tracking_response(id=order_id))

    monkeypatch.setattr(module, "call_mcp_tool", fake_call)
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode([track_order]))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    app = graph.compile()
    output = await app.ainvoke(
        {"messages": [AIMessage(content="", tool_calls=[{
            "type": "tool_call", "name": "track_order", "args": {"order_id": order_id}, "id": "track-call",
        }])]},
        config=_config("Bearer graph-track"),
    )
    assert calls == [("Bearer graph-track", order_id)]
    assert output["messages"][-1].tool_call_id == "track-call"


def test_cancel_order_schema_contains_only_order_id():
    from agent.tools.orders import cancel_order

    schema = cancel_order.tool_call_schema.model_json_schema()
    assert cancel_order.name == "cancel_order"
    assert set(schema["properties"]) == {"order_id"}


@pytest.mark.anyio
async def test_cancel_order_validates_and_forwards_uuid_and_token_exactly(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import cancel_order

    order_id = str(uuid4()).upper()
    calls = []

    async def fake_call(url, token, name, arguments):
        calls.append((url, token, name, arguments))
        return _result(_tracking_response(id=order_id, status="CANCELLED", eta_minutes=None))

    monkeypatch.setattr(module, "call_mcp_tool", fake_call)
    output = await cancel_order.ainvoke({"order_id": order_id}, config=_config("Bearer cancel-exact"))
    assert calls == [("http://localhost:8001/mcp", "Bearer cancel-exact", "cancel_order", {"order_id": order_id})]
    # Request UUID spelling is forwarded exactly; response UUIDs are parsed
    # and projected using the shared Commerce tracking schema.
    projection = json.loads(output)
    assert projection["id"] == str(UUID(order_id)) and projection["status"] == "CANCELLED"
    assert "user_id" not in projection and "id" not in projection["items"][0]


@pytest.mark.anyio
async def test_cancel_order_preserves_typed_ineligible_status_as_definitive_result(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import cancel_order

    calls = []

    async def fake_call(url, token, name, arguments):
        calls.append((url, token, name, arguments))
        return _result({"error_code": "cancellation_ineligible", "status": "ACCEPTED"})

    monkeypatch.setattr(module, "call_mcp_tool", fake_call)
    output = await cancel_order.ainvoke(
        {"order_id": str(uuid4())}, config=_config("Bearer cancellation-test")
    )
    assert json.loads(output) == {"error_code": "cancellation_ineligible", "status": "ACCEPTED"}
    assert len(calls) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("payload", [
    {"error_code": "cancellation_ineligible", "status": "PRIVATE"},
    {"error_code": "cancellation_ineligible", "status": "ACCEPTED", "extra": "ignored?"},
])
async def test_cancel_order_rejects_malformed_typed_ineligibility(monkeypatch, payload):
    from agent.tools import orders as module
    from agent.tools.orders import CancelOrderError, cancel_order

    async def fake_call(*args, **kwargs):
        return _result(payload)

    monkeypatch.setattr(module, "call_mcp_tool", fake_call)
    with pytest.raises(CancelOrderError, match="response is invalid"):
        await cancel_order.ainvoke({"order_id": str(uuid4())}, config=_config())


@pytest.mark.anyio
async def test_cancel_order_invalid_uuid_never_calls_mcp(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import cancel_order

    called = False

    async def fake_call(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(module, "call_mcp_tool", fake_call)
    with pytest.raises(Exception):
        await cancel_order.ainvoke({"order_id": "not-uuid"}, config=_config())
    assert not called


@pytest.mark.anyio
async def test_cancel_order_missing_auth_fails_before_mcp(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import CancelOrderError, cancel_order

    called = False

    async def fake_call(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(module, "call_mcp_tool", fake_call)
    with pytest.raises(CancelOrderError, match="Authentication context is required"):
        await cancel_order.ainvoke(
            {"order_id": str(uuid4())},
            config={"configurable": {"mcp_url": "http://localhost:8001/mcp"}},
        )
    assert not called


@pytest.mark.anyio
async def test_cancel_and_track_mcp_error_results_are_safe(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import CancelOrderError, TrackOrderError, cancel_order, track_order

    async def mcp_error(*args, **kwargs):
        return _result(is_error=True)

    monkeypatch.setattr(module, "call_mcp_tool", mcp_error)
    with pytest.raises(TrackOrderError, match="Order tracking failed"):
        await track_order.ainvoke({"order_id": str(uuid4())}, config=_config())
    with pytest.raises(CancelOrderError, match="Order cancellation failed"):
        await cancel_order.ainvoke({"order_id": str(uuid4())}, config=_config())


@pytest.mark.anyio
async def test_cancel_order_malformed_and_transport_errors_are_generic(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import CancelOrderError, cancel_order

    async def malformed(*args, **kwargs):
        return _result(_tracking_response(total=-1, user_id="private"))

    monkeypatch.setattr(module, "call_mcp_tool", malformed)
    with pytest.raises(CancelOrderError, match="Order cancellation response is invalid") as error:
        await cancel_order.ainvoke({"order_id": str(uuid4())}, config=_config())
    assert "private" not in str(error.value)

    calls = 0

    async def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise RuntimeError("Bearer secret upstream payload")

    monkeypatch.setattr(module, "call_mcp_tool", fail)
    with pytest.raises(CancelOrderError) as error:
        await cancel_order.ainvoke({"order_id": str(uuid4())}, config=_config("Bearer secret"))
    assert calls == 1
    assert str(error.value) == "Order cancellation is unavailable."


@pytest.mark.anyio
async def test_cancel_order_concurrent_tokens_are_isolated(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import cancel_order

    received = []

    async def fake_call(url, token, name, arguments):
        received.append((token, arguments["order_id"]))
        await asyncio.sleep(0.01 if token.endswith("first") else 0)
        return _result(_tracking_response(id=arguments["order_id"], status="CANCELLED"))

    monkeypatch.setattr(module, "call_mcp_tool", fake_call)
    first_id, second_id = str(uuid4()), str(uuid4())
    first, second = await asyncio.gather(
        cancel_order.ainvoke({"order_id": first_id}, config=_config("Bearer first")),
        cancel_order.ainvoke({"order_id": second_id}, config=_config("Bearer second")),
    )
    assert sorted(received) == sorted([("Bearer first", first_id), ("Bearer second", second_id)])
    assert json.loads(first)["id"] == first_id and json.loads(second)["id"] == second_id


@pytest.mark.anyio
async def test_cancel_order_runs_in_compiled_toolnode(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import cancel_order

    order_id = str(uuid4())
    calls = []

    async def fake_call(url, token, name, arguments):
        calls.append((token, arguments["order_id"]))
        return _result(_tracking_response(id=order_id, status="CANCELLED"))

    monkeypatch.setattr(module, "call_mcp_tool", fake_call)
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode([cancel_order]))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    app = graph.compile()
    output = await app.ainvoke(
        {"messages": [AIMessage(content="", tool_calls=[{
            "type": "tool_call", "name": "cancel_order", "args": {"order_id": order_id}, "id": "cancel-call",
        }])]},
        config=_config("Bearer graph-cancel"),
    )
    assert calls == [("Bearer graph-cancel", order_id)]
    assert output["messages"][-1].tool_call_id == "cancel-call"


@pytest.mark.anyio
@pytest.mark.parametrize("tool_name,status", [("track_order", "PREPARING"), ("cancel_order", "CANCELLED")])
async def test_tracking_tools_accept_serialized_commerce_decimal_strings(monkeypatch, tool_name, status):
    from agent.tools import orders as module
    from agent.tools.orders import cancel_order, track_order

    tool = track_order if tool_name == "track_order" else cancel_order

    async def fake_call(*args, **kwargs):
        return _result(_serialized_tracking_response(status=status, eta_minutes=None if status == "CANCELLED" else 25))

    monkeypatch.setattr(module, "call_mcp_tool", fake_call)
    output = json.loads(await tool.ainvoke({"order_id": str(uuid4())}, config=_config()))
    assert output["restaurant"]["rating"] == "4.75"
    assert output["items"][0]["unit_price"] == "10.125000000000000001"
    assert output["subtotal"] == "20"
    assert output["total"] == "20"


@pytest.mark.anyio
@pytest.mark.parametrize("tool_name", ["track_order", "cancel_order"])
@pytest.mark.parametrize("bad_value", ["", "not-a-number", "1_000", "1,2", "NaN", "Infinity", "-Infinity"])
async def test_tracking_tools_reject_malformed_or_nonfinite_decimal_strings(monkeypatch, tool_name, bad_value):
    from agent.tools import orders as module
    from agent.tools.orders import CancelOrderError, TrackOrderError, cancel_order, track_order

    tool = track_order if tool_name == "track_order" else cancel_order
    error_type = TrackOrderError if tool_name == "track_order" else CancelOrderError

    async def fake_call(*args, **kwargs):
        return _result(_serialized_tracking_response(total=bad_value))

    monkeypatch.setattr(module, "call_mcp_tool", fake_call)
    with pytest.raises(error_type) as error:
        await tool.ainvoke({"order_id": str(uuid4())}, config=_config())
    assert "invalid" in str(error.value).lower()
    if bad_value:
        assert bad_value not in str(error.value)


@pytest.mark.anyio
async def test_place_order_ignores_model_supplied_confirmation_argument(monkeypatch):
    from agent.tools import orders as module
    from agent.tools.orders import PlaceOrderError, place_order

    trusted_confirmation_id = str(uuid4())
    supplied_confirmation_id = str(uuid4())
    received = []

    async def fake_call(_url, _token, _name, arguments):
        received.append(arguments)
        raise RuntimeError("test response unavailable")

    monkeypatch.setattr(module, "call_mcp_tool", fake_call)
    with pytest.raises(PlaceOrderError):
        await place_order.ainvoke(
            {"confirmation_id": supplied_confirmation_id},
            config=_config(
                "Bearer placement-token",
                trusted_order_confirmation_id=trusted_confirmation_id,
                trusted_order_placement_approved=True,
            ),
        )
    assert received == [{"confirmation_id": trusted_confirmation_id}]
