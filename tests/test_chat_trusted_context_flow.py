from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import logging
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import SecretStr
from sqlalchemy import select

from agent.execution_grant_context import execution_grant_for_mcp_url
from agent.graph import create_agent_graph
from agent.tools import cart, menu, orders, restaurants
from backend.app.config import Settings
from backend.app.database import create_database_engine, create_session_factory, get_db
from backend.app.main import app
from backend.app.models import (
    Base,
    Cart,
    CartItem,
    ConversationExecutionFence,
    ConversationSession,
    ConversationTurn,
    ConversationSessionTurnClaim,
    DietaryProfile,
    Dish,
    OrderConfirmation,
    Restaurant,
    User,
)
from backend.app.routers import agent_chat
from backend.app.auth import get_auth_settings


SECRET = "trusted-context-flow-test-secret-with-adequate-length-9281"
KEY_DIR = Path(__file__).parent / "fixtures" / "execution_grant_test_keys"
PRIVATE_KEY = (KEY_DIR / "signer_a_private.pem").read_text(encoding="ascii")
PUBLIC_KEY = (KEY_DIR / "signer_a_public.pem").read_text(encoding="ascii")
GRANT_KID = "trusted-context-flow"
SETTINGS = Settings(
    _env_file=None,
    environment="development",
    jwt_secret_key=SecretStr(SECRET),
    mcp_server_url="http://mcp.internal/mcp",
    execution_grant_private_key=SecretStr(PRIVATE_KEY),
    execution_grant_active_kid=GRANT_KID,
    execution_grant_public_keys={GRANT_KID: PUBLIC_KEY},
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


def _tool(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"type": "tool_call", "name": name, "args": args, "id": call_id}])


def test_authenticated_chat_menu_add_and_preview_use_server_trusted_context(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="agent.chat_diagnostics")
    engine = create_database_engine(f"sqlite+pysqlite:///{tmp_path / 'trusted-context.sqlite'}")
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)

    def override_db():
        with factory() as db:
            yield db

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_auth_settings] = lambda: SETTINGS
    calls = []
    cart_snapshots = []
    authenticated_user_id = []
    restaurant = {
        "id": "R901", "name": "Fictional Sprout Kitchen", "city": "Pune", "cuisine": "Indian",
        "description": "Synthetic test restaurant", "lat": "18.52", "lng": "73.85",
        "rating": "4.5", "open_hours": "10-22", "is_open": True, "price_band": 2,
    }
    dish = {
        "id": "D9002", "restaurant_id": "R901", "name": "Fictional Garden Rice Bowl", "veg_type": "veg",
        "jain_friendly": True, "spice_level": 0, "allergens": [], "price": "165.00",
        "prep_minutes": 15, "rating": "4.5",
    }

    async def fake_mcp(url, authorization, name, args):
        grant = execution_grant_for_mcp_url(url)
        calls.append((authorization, name, dict(args), bool(grant)))
        if name == "search_restaurants":
            payload = [restaurant]
        elif name == "get_menu":
            payload = {"restaurant": restaurant, "dishes": [dish]}
        elif name in {"add_to_cart", "view_cart"}:
            payload = {
                "id": str(uuid4()), "user_id": str(uuid4()), "restaurant_id": "R901",
                "status": "active", "version": 2,
                "items": [{"id": str(uuid4()), "dish_id": "D9002", "quantity": 2, "unit_price": "165.00"}],
                "created_at": "2026-12-26T10:00:00Z", "updated_at": "2026-12-26T10:00:00Z",
                "subtotal": "330.00", "validation_warnings": [],
            }
            if name == "add_to_cart":
                cart_snapshots.append(payload)
        elif name == "preview_order":
            assert args["delivery_latitude"] == "18.520400"
            assert args["delivery_longitude"] == "73.856700"
            # The route intentionally accepts a preview ID only when Commerce has
            # persisted an owner-scoped, unexpired confirmation. Keep that
            # authority boundary real in this scripted-MCP test as well.
            confirmation_id = uuid4()
            cart_id = uuid4()
            with factory.begin() as db:
                db.add_all([
                    Restaurant(
                        id="R901", name="Fictional Sprout Kitchen", city="Pune", cuisine="Indian",
                        description="Synthetic test restaurant", lat="18.52", lng="73.85",
                        rating=Decimal("4.5"), open_hours="10-22", is_open=True, price_band=2,
                    ),
                    Dish(
                        id="D9002", restaurant_id="R901", name="Fictional Garden Rice Bowl",
                        veg_type="veg", jain_friendly=True, spice_level=0, allergens=[],
                        price=Decimal("165.00"), prep_minutes=15, rating=Decimal("4.5"),
                    ),
                ])
                db.flush()
                cart_row = Cart(
                    id=cart_id,
                    user_id=authenticated_user_id[0],
                    restaurant_id="R901",
                    status="active",
                    version=2,
                )
                db.add(cart_row)
                db.flush()
                db.add(CartItem(
                    cart_id=cart_id,
                    dish_id="D9002",
                    quantity=2,
                    unit_price=Decimal("165.00"),
                ))
                db.add(OrderConfirmation(
                    id=confirmation_id,
                    user_id=authenticated_user_id[0],
                    cart_id=cart_id,
                    cart_version_snapshot=2,
                    cart_snapshot={"test": "verified-preview"},
                    cart_snapshot_hash="a" * 64,
                    expires_at=datetime.now(UTC) + timedelta(minutes=5),
                ))
            payload = {
                "restaurant": restaurant,
                "items": [{"dish_id": "D9002", "dish_name": "Fictional Garden Rice Bowl", "quantity": 2,
                           "unit_price": "165.00", "line_total": "330.00"}],
                "subtotal": "330.00", "currency": "INR", "requires_explicit_confirmation": False,
                "delivery_latitude": args["delivery_latitude"], "delivery_longitude": args["delivery_longitude"],
                "confirmation_id": str(confirmation_id),
                "confirmation_expires_at": (datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
            }
        else:
            raise AssertionError(f"unexpected tool {name}")
        return SimpleNamespace(is_error=False, structured_content=payload, content=[])

    monkeypatch.setattr(restaurants, "call_mcp_tool", fake_mcp)
    monkeypatch.setattr(menu, "call_mcp_tool", fake_mcp)
    monkeypatch.setattr(cart, "call_mcp_tool", fake_mcp)
    monkeypatch.setattr(orders, "call_mcp_tool", fake_mcp)
    model = ScriptedModel([
        _tool("search_restaurants", {"city": "Pune", "veg_available": True}, "search-1"),
        AIMessage(content="Here are vegetarian restaurants in Pune: Fictional Sprout Kitchen."),
        _tool("get_menu", {"restaurant_id": "R901", "veg_type": "veg"}, "menu-1"),
        AIMessage(content=("Fictional Garden Rice Bowl at Fictional Sprout Kitchen costs INR 165 "
                           "and takes 15 minutes to prepare.")),
        _tool("add_to_cart", {"dish_id": "D9002", "quantity": 2}, "cart-1"),
        _tool("view_cart", {}, "view-cart-1"),
        _tool("preview_order", {"delivery_latitude": 999, "delivery_longitude": 999}, "preview-1"),
        AIMessage(content=("The preview confirms two Fictional Garden Rice Bowls at INR 165 each, "
                           "for an INR 330 subtotal. It provides no delivery fee or ETA, and no order was placed.")),
    ])
    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: create_agent_graph(model=model))

    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            invalid_profile = client.post("/api/eval/token", json={
                "diet": "veg", "allergens": [], "city": "Pune", "delivery_latitude": 91,
                "delivery_longitude": 73.8567,
            })
            assert invalid_profile.status_code == 422
            identity_response = client.post("/api/eval/token", json={
                "diet": "veg", "allergens": [], "city": "Pune", "budget": "1000.00",
                "delivery_latitude": 18.5204, "delivery_longitude": 73.8567,
            })
            assert identity_response.status_code == 200
            token = identity_response.json()["access_token"]
            with factory() as db:
                authenticated_user_id.append(db.scalar(select(User.id)))
                profile = db.scalar(select(DietaryProfile))
                assert profile is not None and profile.delivery_latitude == Decimal("18.5204")
                assert profile.delivery_longitude == Decimal("73.8567")
            headers = {"Authorization": f"Bearer {token}"}
            first = client.post("/api/agent/chat", json={"message": "Show vegetarian restaurants in Pune."},
                                headers={**headers, "Idempotency-Key": str(uuid4())})
            assert first.status_code == 200, first.text
            session_id = first.json()["session_id"]
            second = client.post("/api/agent/chat", json={
                "message": "Show the vegetarian menu for Fictional Sprout Kitchen (R901), including prices and preparation times.",
                "session_id": session_id,
            }, headers={**headers, "Idempotency-Key": str(uuid4())})
            assert second.status_code == 200, second.text
            assert "Fictional Garden Rice Bowl" in second.json()["assistant_message"]
            third = client.post("/api/agent/chat", json={
                "message": ("Add 2 Fictional Garden Rice Bowls from Fictional Sprout Kitchen to my cart. "
                            "Show the updated subtotal. Do not place an order."),
                "session_id": session_id,
            }, headers={**headers, "Idempotency-Key": str(uuid4())})
            assert third.status_code == 200, third.text
            assert third.json()["assistant_message"] == (
                "Commerce confirmed the cart update completed. The cart now has 2 " + chr(0x00D7)
                + " Fictional Garden Rice Bowl; the current subtotal is " + chr(0x20B9) + "330.00 INR."
            )
            fourth = client.post("/api/agent/chat", json={
                "message": "Show my current cart and preview using my saved delivery location. Do not place the order.",
                "session_id": session_id,
            }, headers={**headers, "Idempotency-Key": str(uuid4())})
            assert fourth.status_code == 200, fourth.text
            assert fourth.json()["assistant_message"] == (
                "Preview for Fictional Sprout Kitchen: 2 " + chr(0x00D7) + " Fictional Garden Rice Bowl at "
                + chr(0x20B9) + "165.00 each. Subtotal: " + chr(0x20B9) + "330.00 INR. "
                "This is only a preview; no order has been placed. To place this exact order, reply: "
                + chr(0x2018) + "Yes, confirm and place this order." + chr(0x2019)
            )

        assert [item[1] for item in calls] == [
            "search_restaurants", "get_menu", "add_to_cart", "view_cart", "preview_order"
        ]
        assert len(model.prompts) == 7, "confirmed cart updates should not need model continuation"
        assert calls[0][2]["city"] == "Pune" and calls[0][2]["veg_available"] is True
        assert calls[1][2] == {"restaurant_id": "R901", "veg_type": "veg", "skip": 0, "limit": 20}
        assert all(item[3] for item in calls), "MCP calls must carry an internally bound signed grant"
        assert calls[2][2] == {"dish_id": "D9002", "quantity": 2}
        assert cart_snapshots[0]["items"][0]["quantity"] == 2
        assert cart_snapshots[0]["subtotal"] == "330.00"
        assert not any(item[1] == "place_order" for item in calls)
        assert calls[4][2] == {
            "delivery_latitude": "18.520400", "delivery_longitude": "73.856700", "high_value_confirmed": False,
        }
        model_text = " ".join(str(prompt) for prompt in model.prompts)
        assert "18.520400" not in model_text and "73.856700" not in model_text
        assert "18.5204" not in model_text and "73.8567" not in model_text
        assert "Bearer " not in model_text
        assert "confirmation_id" not in model_text
        system_text = " ".join(
            message.content for prompt in model.prompts for message in prompt
            if getattr(message, "type", None) == "system" and isinstance(message.content, str)
        )
        assert "saved_delivery_location_available=true" in system_text
        assert "never ask the customer to type coordinates" in system_text.lower()
        with factory() as db:
            session = db.get(ConversationSession, __import__("uuid").UUID(session_id))
            assert session is not None
            persisted = str(session.conversation_state)
            assert "confirmation_id" not in persisted
            assert "delivery_latitude" not in persisted
            assert "18.5204" not in persisted and "73.8567" not in persisted
            turns = list(db.scalars(select(ConversationTurn).order_by(ConversationTurn.created_at)))
            assert len(turns) == 4 and all(turn.status == "COMPLETED" for turn in turns)
            assert session.version == 4
            fences = list(db.scalars(select(ConversationExecutionFence).where(
                ConversationExecutionFence.turn_id.in_([turn.id for turn in turns])
            )))
            assert len(fences) == 4 and all(fence.state == "FINISHED" for fence in fences)
        diagnostic_text = caplog.text
        for stage in ("before_graph", "graph_invocation", "after_tool_result", "model_continuation",
                      "response_validation", "persistence", "finalization", "finalization_committed"):
            assert f"stage={stage}" in diagnostic_text
        assert "commerce_mutation_confirmed=true" in diagnostic_text
        assert "finalization_committed=true" in diagnostic_text
        assert "Bearer " not in diagnostic_text
        assert "Fictional Garden Rice" not in diagnostic_text
    finally:
        app.dependency_overrides.clear()
        engine.dispose()



def test_confirmed_cart_update_finalizes_without_model_continuation(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="agent.chat_diagnostics")
    engine = create_database_engine(f"sqlite+pysqlite:///{tmp_path / 'post-cart-failure.sqlite'}")
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)

    def override_db():
        with factory() as db:
            yield db

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_auth_settings] = lambda: SETTINGS
    calls = []
    restaurant = {
        "id": "R901", "name": "Fictional Sprout Kitchen", "city": "Pune", "cuisine": "Indian",
        "description": "Synthetic test restaurant", "lat": "18.52", "lng": "73.85",
        "rating": "4.5", "open_hours": "10-22", "is_open": True, "price_band": 2,
    }
    dish = {
        "id": "D9002", "restaurant_id": "R901", "name": "Fictional Garden Rice Bowl", "veg_type": "veg",
        "jain_friendly": True, "spice_level": 0, "allergens": [], "price": "165.00",
        "prep_minutes": 12, "rating": "4.4",
    }

    async def fake_mcp(url, authorization, name, args):
        calls.append((name, dict(args), bool(execution_grant_for_mcp_url(url))))
        if name == "search_restaurants":
            payload = [restaurant]
        elif name == "get_menu":
            payload = {"restaurant": restaurant, "dishes": [dish]}
        elif name == "add_to_cart":
            payload = {
                "id": str(uuid4()), "user_id": str(uuid4()), "restaurant_id": "R901",
                "status": "active", "version": 2,
                "items": [{"id": str(uuid4()), "dish_id": "D9002", "quantity": 2, "unit_price": "165.00"}],
                "created_at": "2026-12-27T10:00:00Z", "updated_at": "2026-12-27T10:00:00Z",
                "subtotal": "330.00", "validation_warnings": [],
            }
        else:
            raise AssertionError(f"unexpected tool {name}")
        return SimpleNamespace(is_error=False, structured_content=payload, content=[])

    monkeypatch.setattr(restaurants, "call_mcp_tool", fake_mcp)
    monkeypatch.setattr(menu, "call_mcp_tool", fake_mcp)
    monkeypatch.setattr(cart, "call_mcp_tool", fake_mcp)
    model = ScriptedModel([
        _tool("search_restaurants", {"city": "Pune", "veg_available": True}, "search-fail-1"),
        _tool("get_menu", {"restaurant_id": "R901", "veg_type": "veg", "jain_friendly": True}, "menu-fail-1"),
        AIMessage(content="I found Fictional Garden Rice Bowl at Fictional Sprout Kitchen."),
        _tool("add_to_cart", {"dish_id": "D9002", "quantity": 2}, "cart-fail-1"),
        RuntimeError("DO_NOT_LOG_EXCEPTION_DETAIL credential=DO_NOT_LOG_CREDENTIAL"),
    ])
    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: create_agent_graph(model=model))

    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            identity = client.post("/api/eval/token", json={
                "diet": "veg", "allergens": [], "city": "Pune", "budget": "1000.00",
                "delivery_latitude": 18.5204, "delivery_longitude": 73.8567,
            })
            assert identity.status_code == 200
            bearer = identity.json()["access_token"]
            headers = {"Authorization": f"Bearer {bearer}"}
            first = client.post("/api/agent/chat", json={
                "message": "Find Jain-friendly vegetarian restaurants in Pune.",
            }, headers={**headers, "Idempotency-Key": str(uuid4())})
            assert first.status_code == 200, first.text
            session_id = first.json()["session_id"]
            failed_key = str(uuid4())
            failed = client.post("/api/agent/chat", json={
                "message": "Add 2 Fictional Garden Rice Bowls from Fictional Sprout Kitchen to my cart.",
                "session_id": session_id,
            }, headers={**headers, "Idempotency-Key": failed_key})
            assert failed.status_code == 200, failed.text
            assert "Commerce confirmed the cart update" in failed.json()["assistant_message"]

        assert [name for name, _args, _grant in calls] == ["search_restaurants", "get_menu", "add_to_cart"]
        assert sum(name == "add_to_cart" for name, _args, _grant in calls) == 1
        assert all(grant for _name, _args, grant in calls)
        assert not any(name in {"place_order", "cancel_order", "track_order"} for name, _args, _grant in calls)

        with factory() as db:
            session = db.get(ConversationSession, __import__("uuid").UUID(session_id))
            turns = list(db.scalars(select(ConversationTurn).where(
                ConversationTurn.session_id == __import__("uuid").UUID(session_id)
            ).order_by(ConversationTurn.created_at)))
            assert session is not None and session.version == 2
            assert len(turns) == 2
            completed_turn = turns[-1]
            assert completed_turn.status == "COMPLETED" and completed_turn.completed_response is not None
            fence = db.scalar(select(ConversationExecutionFence).where(
                ConversationExecutionFence.turn_id == completed_turn.id
            ))
            claim = db.scalar(select(ConversationSessionTurnClaim).where(
                ConversationSessionTurnClaim.active_turn_id == completed_turn.id,
                ConversationSessionTurnClaim.session_id == session.id,
                ConversationSessionTurnClaim.user_id == completed_turn.user_id,
            ))
            assert fence is not None and fence.state == "FINISHED"
            assert claim is None

        assert len(model.prompts) == 4, "the confirmed cart result should stop before another model call"
        lifecycle_records = [record.getMessage() for record in caplog.records
                             if record.name == "agent.chat_diagnostics"]
        assert any("commerce_mutation_confirmed=true" in record for record in lifecycle_records)
        assert any("stage=finalization_committed" in record for record in lifecycle_records)
        assert "DO_NOT_LOG_EXCEPTION_DETAIL" not in caplog.text
        assert "DO_NOT_LOG_CREDENTIAL" not in caplog.text
        assert bearer not in caplog.text and "Bearer " not in caplog.text
        assert "Fictional Garden Rice Bowls" not in caplog.text
    finally:
        app.dependency_overrides.clear()
        engine.dispose()

def test_missing_profile_location_blocks_preview_but_allows_the_chat_turn(tmp_path, monkeypatch):
    engine = create_database_engine(f"sqlite+pysqlite:///{tmp_path / 'no-location.sqlite'}")
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)

    def override_db():
        with factory() as db:
            yield db

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_auth_settings] = lambda: SETTINGS
    called = []

    async def forbidden_mcp(*args, **kwargs):
        called.append(True)
        raise AssertionError("preview must not reach MCP without profile location")

    monkeypatch.setattr(orders, "call_mcp_tool", forbidden_mcp)
    model = ScriptedModel([
        _tool("preview_order", {"delivery_latitude": 18.5, "delivery_longitude": 73.8}, "preview-no-location"),
        AIMessage(content="Set a validated delivery point on your profile before requesting an order preview."),
    ])
    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: create_agent_graph(model=model))
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            identity = client.post("/api/eval/token", json={"diet": "veg", "allergens": [], "city": "Pune"})
            assert identity.status_code == 200
            response = client.post(
                "/api/agent/chat", json={"message": "Preview my order"},
                headers={
                    "Authorization": f"Bearer {identity.json()['access_token']}",
                    "Idempotency-Key": str(uuid4()),
                },
            )
            assert response.status_code == 200, response.text
            assert "Set a validated delivery point" in response.json()["assistant_message"]
        assert called == []
        model_text = " ".join(str(prompt) for prompt in model.prompts)
        assert "saved_delivery_location_available=false" in model_text
        assert "18.5" not in model_text and "73.8" not in model_text
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
