from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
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
    ConversationExecutionFence,
    ConversationSession,
    ConversationTurn,
    DietaryProfile,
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
        return self.replies.pop(0)


def _tool(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"type": "tool_call", "name": name, "args": args, "id": call_id}])


def test_authenticated_chat_menu_add_and_preview_use_server_trusted_context(tmp_path, monkeypatch):
    engine = create_database_engine(f"sqlite+pysqlite:///{tmp_path / 'trusted-context.sqlite'}")
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)

    def override_db():
        with factory() as db:
            yield db

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_auth_settings] = lambda: SETTINGS
    calls = []
    restaurant = {
        "id": "R001", "name": "Leaf Kitchen", "city": "Pune", "cuisine": "Indian",
        "description": "Synthetic test restaurant", "lat": "18.52", "lng": "73.85",
        "rating": "4.5", "open_hours": "10-22", "is_open": True, "price_band": 2,
    }
    dish = {
        "id": "D0001", "restaurant_id": "R001", "name": "Paneer Tikka", "veg_type": "veg",
        "jain_friendly": True, "spice_level": 1, "allergens": [], "price": "210.00",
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
                "id": str(uuid4()), "user_id": str(uuid4()), "restaurant_id": "R001",
                "status": "active", "version": 1,
                "items": [{"id": str(uuid4()), "dish_id": "D0001", "quantity": 1, "unit_price": "210.00"}],
                "created_at": "2026-12-26T10:00:00Z", "updated_at": "2026-12-26T10:00:00Z",
                "subtotal": "210.00", "validation_warnings": [],
            }
        elif name == "preview_order":
            assert args["delivery_latitude"] == "18.520400"
            assert args["delivery_longitude"] == "73.856700"
            payload = {
                "restaurant": restaurant,
                "items": [{"dish_id": "D0001", "dish_name": "Paneer Tikka", "quantity": 1,
                           "unit_price": "210.00", "line_total": "210.00"}],
                "subtotal": "210.00", "currency": "INR", "requires_explicit_confirmation": False,
                "delivery_latitude": args["delivery_latitude"], "delivery_longitude": args["delivery_longitude"],
                "confirmation_id": str(uuid4()), "confirmation_expires_at": "2026-12-26T10:05:00+00:00",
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
        _tool("get_menu", {"restaurant_id": "R001", "veg_type": "veg"}, "menu-1"),
        AIMessage(content="I found Paneer Tikka at Leaf Kitchen."),
        _tool("add_to_cart", {"dish_id": "D0001", "quantity": 1}, "cart-1"),
        AIMessage(content="Paneer Tikka was added to your cart."),
        _tool("preview_order", {"delivery_latitude": 999, "delivery_longitude": 999}, "preview-1"),
        AIMessage(content="Your cart preview is ready."),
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
                profile = db.scalar(select(DietaryProfile))
                assert profile is not None and profile.delivery_latitude == Decimal("18.5204")
                assert profile.delivery_longitude == Decimal("73.8567")
            headers = {"Authorization": f"Bearer {token}"}
            first = client.post("/api/agent/chat", json={"message": "Find vegetarian food in Pune"},
                                headers={**headers, "Idempotency-Key": str(uuid4())})
            assert first.status_code == 200, first.text
            session_id = first.json()["session_id"]
            second = client.post("/api/agent/chat", json={"message": "Please add Paneer Tikka", "session_id": session_id},
                                 headers={**headers, "Idempotency-Key": str(uuid4())})
            assert second.status_code == 200, second.text
            third = client.post("/api/agent/chat", json={"message": "Preview my order", "session_id": session_id},
                                headers={**headers, "Idempotency-Key": str(uuid4())})
            assert third.status_code == 200, third.text
            assert third.json()["assistant_message"] == "Your cart preview is ready."

        assert [item[1] for item in calls] == [
            "search_restaurants", "get_menu", "add_to_cart", "preview_order"
        ]
        assert calls[0][2]["city"] == "Pune" and calls[0][2]["veg_available"] is True
        assert calls[1][2]["veg_type"] == "veg"
        assert all(item[3] for item in calls), "MCP calls must carry an internally bound signed grant"
        assert calls[2][2] == {"dish_id": "D0001", "quantity": 1}
        assert calls[3][2] == {
            "delivery_latitude": "18.520400", "delivery_longitude": "73.856700", "high_value_confirmed": False,
        }
        model_text = " ".join(str(prompt) for prompt in model.prompts)
        assert "18.520400" not in model_text and "73.856700" not in model_text
        assert "Bearer " not in model_text
        with factory() as db:
            session = db.get(ConversationSession, __import__("uuid").UUID(session_id))
            assert session is not None
            persisted = str(session.conversation_state)
            assert "confirmation_id" not in persisted
            assert "delivery_latitude" not in persisted
            turns = list(db.scalars(select(ConversationTurn).order_by(ConversationTurn.created_at)))
            assert len(turns) == 3 and all(turn.status == "COMPLETED" for turn in turns)
            fences = list(db.scalars(select(ConversationExecutionFence).where(
                ConversationExecutionFence.turn_id.in_([turn.id for turn in turns])
            )))
            assert len(fences) == 3 and all(fence.state == "FINISHED" for fence in fences)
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
        assert "18.5" not in model_text and "73.8" not in model_text
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
