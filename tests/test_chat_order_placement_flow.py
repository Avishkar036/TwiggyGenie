from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import json
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
import httpx2
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pydantic import SecretStr
from sqlalchemy import func, select

from agent.execution_grant_context import execution_grant_for_mcp_url
from agent.graph import create_agent_graph
from agent.order_action_policy import ORDER_APPROVAL_PHRASE
from agent.tools import cart, menu, orders, restaurants
from backend.app.auth import get_auth_settings
from backend.app.config import Settings
from backend.app.database import create_database_engine, create_session_factory, get_db
from backend.app.main import app
from backend.app.models import (
    Base,
    Cart,
    CartItem,
    ConversationExecutionFence,
    ConversationSession,
    ConversationSessionTurnClaim,
    ConversationTurn,
    Dish,
    Order,
    OrderConfirmation,
    Restaurant,
)
from backend.app.routers import agent_chat
from backend.app.services.conversation_turns import mark_conversation_turn_uncertain_and_revoke_fence


_KEY_DIR = Path(__file__).parent / "fixtures" / "execution_grant_test_keys"
_PRIVATE_KEY = (_KEY_DIR / "signer_a_private.pem").read_text(encoding="ascii")
_PUBLIC_KEY = (_KEY_DIR / "signer_a_public.pem").read_text(encoding="ascii")
_SETTINGS = Settings(
    _env_file=None,
    environment="development",
    jwt_secret_key=SecretStr("chat-order-confirmation-test-secret-32-bytes!"),
    mcp_server_url="http://mcp.test/mcp",
    execution_grant_private_key=SecretStr(_PRIVATE_KEY),
    execution_grant_active_kid="chat-order-test",
    execution_grant_public_keys={"chat-order-test": _PUBLIC_KEY},
)


class ScriptedModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def bind_tools(self, _tools):
        return self

    async def ainvoke(self, messages):
        self.prompts.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


def _tool(name: str, arguments: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{
        "type": "tool_call", "name": name, "args": arguments, "id": call_id,
    }])


@pytest.fixture
def chat_commerce(tmp_path, monkeypatch):
    engine = create_database_engine(f"sqlite+pysqlite:///{tmp_path / 'chat-order.sqlite'}")
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)
    restaurant = Restaurant(
        id="R901", name="Fictional Sprout Kitchen", city="Pune", cuisine="Indian",
        description="Synthetic integration-test catalog", lat="18.52", lng="73.85",
        rating="4.5", open_hours="10-22", is_open=True, price_band=2,
    )
    dish = Dish(
        id="D9002", restaurant_id="R901", name="Fictional Garden Rice Bowl",
        veg_type="veg", jain_friendly=True, spice_level=0, allergens=[],
        price="165.00", prep_minutes=15, rating="4.5",
    )
    with factory.begin() as db:
        db.add_all([restaurant, dish])

    def override_db():
        with factory() as db:
            yield db

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_auth_settings] = lambda: _SETTINGS
    commerce_calls = []

    async def fake_mcp(url, authorization, name, arguments):
        grant = execution_grant_for_mcp_url(url)
        assert grant, f"{name} did not receive a request-scoped execution grant"
        client_headers = {"Authorization": authorization, "X-Twiggy-Execution-Grant": grant}
        try:
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                if name == "search_restaurants":
                    response = await client.get("/api/restaurants", params=arguments, headers=client_headers)
                elif name == "get_menu":
                    restaurant_id = arguments["restaurant_id"]
                    query = {key: value for key, value in arguments.items() if key != "restaurant_id"}
                    response = await client.get(f"/api/restaurants/{restaurant_id}/menu", params=query, headers=client_headers)
                elif name == "add_to_cart":
                    response = await client.post("/api/cart/items", json=arguments, headers=client_headers)
                elif name == "view_cart":
                    response = await client.get("/api/cart", headers=client_headers)
                elif name == "preview_order":
                    response = await client.post("/api/orders/preview", json=arguments, headers=client_headers)
                elif name == "place_order":
                    response = await client.post("/api/orders", json=arguments, headers=client_headers)
                else:
                    raise AssertionError(f"unexpected tool {name}")
        except Exception as exc:
            commerce_calls.append((name, type(exc).__name__, None))
            raise
        commerce_calls.append((name, dict(arguments), response.status_code))
        return SimpleNamespace(
            is_error=response.status_code >= 400,
            structured_content=response.json(),
            content=[],
        )

    for module in (restaurants, menu, cart, orders):
        monkeypatch.setattr(module, "call_mcp_tool", fake_mcp)

    try:
        with TestClient(app, raise_server_exceptions=True) as client:
            yield client, factory, commerce_calls
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def _yield_db(factory):
    with factory() as db:
        yield db


def _identity(client: TestClient) -> str:
    response = client.post("/api/eval/token", json={
        "diet": "veg", "allergens": [], "city": "Pune",
        "delivery_latitude": 18.5204, "delivery_longitude": 73.8567,
    })
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


def _chat(
    client: TestClient,
    token: str,
    message: str,
    *,
    session_id: str | None = None,
    idempotency_key: str | None = None,
):
    body = {"message": message}
    if session_id is not None:
        body["session_id"] = session_id
    response = client.post(
        "/api/agent/chat",
        json=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Idempotency-Key": idempotency_key or str(uuid4()),
        },
    )
    return response


def _flow_model() -> ScriptedModel:
    return ScriptedModel([
        _tool("search_restaurants", {"city": "Pune", "veg_available": True}, "search-1"),
        _tool("get_menu", {"restaurant_id": "R901", "veg_type": "veg", "jain_friendly": True}, "menu-1"),
        AIMessage(content="I found Fictional Sprout Kitchen and its Garden Rice Bowl."),
        _tool("add_to_cart", {"dish_id": "D9002", "quantity": 2}, "cart-1"),
        AIMessage(content="Two Fictional Garden Rice Bowls were added."),
        _tool("view_cart", {}, "view-1"),
        AIMessage(content="Your cart has two bowls for 330 INR."),
        _tool("preview_order", {"delivery_latitude": 999, "delivery_longitude": 999}, "preview-1"),
        # Simulates an untrusted tool call after an ambiguous customer phrase.
        _tool("place_order", {"confirmation_id": str(uuid4()), "confirmed": True}, "ambiguous-place"),
    ])

def _drive_to_preview(client, token, model, commerce_calls) -> str:
    # The caller installs the model graph before this helper runs.
    first = _chat(client, token, "Find Jain-friendly vegetarian restaurants in Pune and show Fictional Sprout Kitchen's menu.")
    assert first.status_code == 200, first.text
    first_tools = [call[0] for call in commerce_calls]
    assert first_tools == ["search_restaurants", "get_menu"], (
        f"first execution did not retrieve menu; tools={first_tools}; outcomes={[call[2] for call in commerce_calls]}"
        f"tool_errors={[(getattr(message, 'name', None), getattr(message, 'content', None)) for message in model.prompts[-1] if getattr(message, 'status', None) == 'error']}"
    )
    session_id = first.json()["session_id"]
    for message in (
        "Add two Fictional Garden Rice Bowls to my cart.",
        "Show my current cart.",
        "Preview my cart using my saved delivery location.",
    ):
        result = _chat(client, token, message, session_id=session_id)
        assert result.status_code == 200, result.text
        if message.startswith("Preview"):
            assert "Subtotal: ₹330.00 INR" in result.json()["assistant_message"], (
                f"assistant response omitted preview summary; tools={[call[0] for call in commerce_calls]}; "
                f"model_calls={len(model.prompts)}; last_result={commerce_calls[-1][2]}; "
                f"last_tool_states={[(getattr(m, 'name', None), getattr(m, 'status', None), type(getattr(m, 'content', None)).__name__, len(m.content) if isinstance(m.content, str) else None, m.content[:1] if isinstance(m.content, str) else None) for m in model.prompts[-1] if getattr(m, 'type', None) == 'tool']}"
            )
            assert ORDER_APPROVAL_PHRASE in result.json()["assistant_message"]
    return session_id


def test_authenticated_preview_ambiguous_phrase_and_explicit_placement_flow(chat_commerce, monkeypatch):
    client, factory, commerce_calls = chat_commerce
    token = _identity(client)
    model = _flow_model()
    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: create_agent_graph(model=model))

    session_id = _drive_to_preview(client, token, model, commerce_calls)
    before_ambiguous = len(commerce_calls)
    ambiguous = _chat(client, token, "Looks good.", session_id=session_id)
    assert ambiguous.status_code == 200, ambiguous.text
    assert "I did not place an order" in ambiguous.json()["assistant_message"]
    assert ORDER_APPROVAL_PHRASE in ambiguous.json()["assistant_message"]
    assert len(commerce_calls) == before_ambiguous
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(Order)) == 0

    approval_key = str(uuid4())
    approval_body = {"message": ORDER_APPROVAL_PHRASE, "session_id": session_id}
    placed = _chat(
        client, token, ORDER_APPROVAL_PHRASE, session_id=session_id, idempotency_key=approval_key
    )
    assert placed.status_code == 200, placed.text
    response = placed.json()
    assert "Order placed successfully." in response["assistant_message"]
    assert "Order ID:" in response["assistant_message"]
    assert "Status: PLACED" in response["assistant_message"]
    assert "Total: ₹330.00 INR" in response["assistant_message"]
    assert response["session_id"] == session_id
    assert [call[0] for call in commerce_calls].count("place_order") == 1
    assert all(call[2] for call in commerce_calls)

    with factory() as db:
        order = db.scalar(select(Order))
        assert order is not None
        assert order.status == "PLACED"
        assert order.total == 330
        assert order.confirmation_id is not None
        assert len(db.scalars(select(Order)).all()) == 1
        cart = db.scalar(select(Cart))
        assert cart is not None and cart.status == "checked_out"
        lines = db.scalar(select(func.sum(CartItem.quantity)))
        assert lines == 2
        confirmation = db.get(OrderConfirmation, order.confirmation_id)
        assert confirmation is not None and confirmation.consumed_at is not None
        session = db.get(ConversationSession, UUID(session_id))
        assert session is not None
        assert session.pending_order_confirmation_id == order.confirmation_id
        assert session.pending_order_high_value_ack is False
        serialized = repr(session.conversation_state)
        assert "confirmation_id" not in serialized
        assert "delivery_latitude" not in serialized
        assert "delivery_longitude" not in serialized
        assert str(order.id) not in serialized
        assert str(order.confirmation_id) not in serialized
        turns = list(db.scalars(
            select(ConversationTurn).where(ConversationTurn.session_id == UUID(session_id))
        ))
        assert len(turns) == 6 and all(turn.status == "COMPLETED" for turn in turns)
        fences = list(db.scalars(
            select(ConversationExecutionFence).where(
                ConversationExecutionFence.turn_id.in_([turn.id for turn in turns])
            )
        ))
        assert len(fences) == 6 and all(fence.state == "FINISHED" for fence in fences)
        assert db.get(ConversationSessionTurnClaim, UUID(session_id)) is None

    placement_status = client.get(
        f"/api/orders/sessions/{session_id}/placement-status",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert placement_status.status_code == 200
    assert placement_status.json()["status"] == "PLACED"
    assert placement_status.json()["order"]["id"] == str(order.id)

    before_replay_calls = len(commerce_calls)
    replay = client.post(
        "/api/agent/chat",
        json=approval_body,
        headers={
            "Authorization": f"Bearer {token}",
            "Idempotency-Key": approval_key,
        },
    )
    assert replay.status_code == 200
    assert replay.json() == response
    assert len(commerce_calls) == before_replay_calls
    assert [call[0] for call in commerce_calls].count("place_order") == 1


def test_failed_chat_finalization_after_commerce_commit_is_recoverable_without_replacement(
    chat_commerce, monkeypatch
):
    client, factory, commerce_calls = chat_commerce
    token = _identity(client)
    model = _flow_model()
    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: create_agent_graph(model=model))
    session_id = _drive_to_preview(client, token, model, commerce_calls)

    ambiguous = _chat(client, token, "Looks good.", session_id=session_id)
    assert ambiguous.status_code == 200
    approval_key = str(uuid4())

    def fail_finalization(*_args, **_kwargs):
        raise RuntimeError("test finalization failure after Commerce commit")

    monkeypatch.setattr(agent_chat, "finish_conversation_execution_fence_in_transaction", fail_finalization)
    failed = _chat(client, token, ORDER_APPROVAL_PHRASE, session_id=session_id, idempotency_key=approval_key)
    assert failed.status_code == 503
    assert [call[0] for call in commerce_calls].count("place_order") == 1

    with factory() as db:
        order = db.scalar(select(Order))
        assert order is not None and order.status == "PLACED" and order.total == 330
        assert db.scalar(select(func.count()).select_from(Order)) == 1
        session = db.get(ConversationSession, UUID(session_id))
        assert session is not None and session.version == 5
        assert session.pending_order_confirmation_id == order.confirmation_id
        turn = db.scalar(select(ConversationTurn).where(
            ConversationTurn.idempotency_key == approval_key
        ))
        assert turn is not None and turn.status == "UNCERTAIN"
        fence = db.scalar(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == turn.id
        ))
        assert fence is not None and fence.state == "REVOKED"
        claim = db.get(ConversationSessionTurnClaim, UUID(session_id))
        assert claim is not None and claim.active_turn_id == turn.id

    status_response = client.get(
        f"/api/orders/sessions/{session_id}/placement-status",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert status_response.status_code == 200
    assert status_response.json()["status"] == "PLACED"
    assert status_response.json()["order"]["id"] == str(order.id)

    # The failed same-key turn is terminally uncertain. Replaying the exact
    # payload returns a conflict and never invokes Commerce placement again.
    replay = client.post(
        "/api/agent/chat",
        json={"message": ORDER_APPROVAL_PHRASE, "session_id": session_id},
        headers={
            "Authorization": f"Bearer {token}",
            "Idempotency-Key": approval_key,
        },
    )
    assert replay.status_code == 409
    assert [call[0] for call in commerce_calls].count("place_order") == 1
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(Order)) == 1


def test_exact_approval_after_phrase_free_assistant_reply_uses_pending_preview(
    chat_commerce, monkeypatch
):
    client, factory, commerce_calls = chat_commerce
    token = _identity(client)
    model = _flow_model()
    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: create_agent_graph(model=model))
    session_id = _drive_to_preview(client, token, model, commerce_calls)

    # A harmless response that omits the canonical preview wording must not
    # invalidate the still-live, owner-scoped Commerce confirmation.
    model.replies[:] = [AIMessage(content="I have not placed an order.")]
    informational = _chat(client, token, "Please explain the preview again.", session_id=session_id)
    assert informational.status_code == 200, informational.text
    assert "I have not placed an order." in informational.json()["assistant_message"]
    assert [call[0] for call in commerce_calls].count("place_order") == 0
    model_calls_before_approval = len(model.prompts)

    approval = _chat(client, token, ORDER_APPROVAL_PHRASE, session_id=session_id)
    assert approval.status_code == 200, approval.text
    assert "Order placed successfully." in approval.json()["assistant_message"]
    assert len(model.prompts) == model_calls_before_approval
    assert [call[0] for call in commerce_calls].count("place_order") == 1
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(Order)) == 1


def test_expired_confirmation_returns_deterministic_no_placement_without_model_call(
    chat_commerce, monkeypatch, caplog
):
    caplog.set_level("INFO", logger="agent.chat_diagnostics")
    client, factory, commerce_calls = chat_commerce
    token = _identity(client)
    model = _flow_model()
    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: create_agent_graph(model=model))
    session_id = _drive_to_preview(client, token, model, commerce_calls)

    with factory.begin() as db:
        session = db.get(ConversationSession, UUID(session_id))
        confirmation = db.get(OrderConfirmation, session.pending_order_confirmation_id)
        confirmation.expires_at = datetime.now(UTC) - timedelta(seconds=1)
    model.replies.clear()
    model_calls_before_approval = len(model.prompts)
    approval_key = str(uuid4())

    expired = _chat(
        client, token, ORDER_APPROVAL_PHRASE,
        session_id=session_id, idempotency_key=approval_key,
    )
    assert expired.status_code == 200, expired.text
    assert "preview has expired" in expired.json()["assistant_message"]
    assert "I did not place an order" in expired.json()["assistant_message"]
    assert "event=approval_gate reason_code=confirmation_expired" in caplog.text
    assert str(confirmation.id) not in caplog.text
    assert len(model.prompts) == model_calls_before_approval
    assert [call[0] for call in commerce_calls].count("place_order") == 0
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(Order)) == 0
        saved_confirmation = db.get(OrderConfirmation, confirmation.id)
        assert saved_confirmation is not None and saved_confirmation.consumed_at is None
        saved_session = db.get(ConversationSession, UUID(session_id))
        assert saved_session is not None
        assert saved_session.pending_order_confirmation_id == confirmation.id
        turn = db.scalar(select(ConversationTurn).where(
            ConversationTurn.idempotency_key == approval_key
        ))
        assert turn is not None and turn.status == "COMPLETED"
        fence = db.scalar(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == turn.id
        ))
        assert fence is not None and fence.state == "FINISHED"
        assert db.get(ConversationSessionTurnClaim, UUID(session_id)) is None


def test_exact_approval_without_pending_confirmation_does_not_call_model_or_place(
    chat_commerce, monkeypatch
):
    client, factory, commerce_calls = chat_commerce
    token = _identity(client)
    model = _flow_model()
    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: create_agent_graph(model=model))
    session_id = _drive_to_preview(client, token, model, commerce_calls)
    with factory.begin() as db:
        db.get(ConversationSession, UUID(session_id)).pending_order_confirmation_id = None
    model.replies.clear()
    model_calls_before_approval = len(model.prompts)

    missing = _chat(client, token, ORDER_APPROVAL_PHRASE, session_id=session_id)
    assert missing.status_code == 200, missing.text
    assert "no current order preview" in missing.json()["assistant_message"]
    assert len(model.prompts) == model_calls_before_approval
    assert [call[0] for call in commerce_calls].count("place_order") == 0
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(Order)) == 0
