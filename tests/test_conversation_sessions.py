from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

import pytest
from alembic import command
from alembic.config import Config
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from sqlalchemy import inspect, select, update

from backend.app.database import create_database_engine, create_session_factory
from backend.app.models import (
    Base,
    ConversationSession,
    ConversationSessionTurnClaim,
    ConversationTurn,
    ConversationTurnReconciliationAudit,
    User,
)
from backend.app.services.conversation_sessions import (
    ConversationSessionNotFound,
    ConversationSessionVersionConflict,
    InvalidConversationState,
    create_conversation_session,
    deserialize_conversation_state,
    load_conversation_session,
    save_conversation_state,
    sanitize_conversation_message,
    serialize_conversation_state,
)


@pytest.fixture
def session_db(tmp_path):
    engine = create_database_engine(f"sqlite+pysqlite:///{tmp_path / 'conversation.sqlite'}")
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)
    try:
        yield engine, factory
    finally:
        engine.dispose()


def _state():
    return {
        "messages": [
            HumanMessage(content="Find a vegetarian restaurant in Pune."),
            AIMessage(content="", tool_calls=[{
                "type": "tool_call", "id": "search-001", "name": "search_restaurants",
                "args": {"city": "Pune", "veg_available": True},
            }]),
            ToolMessage(content='[{"id":"R001","name":"Green Leaf","city":"Pune","cuisine":"South Indian","rating":"4.5","price_band":2,"is_open":true,"open_hours":"10-22"}]',
                        tool_call_id="search-001", name="search_restaurants"),
            AIMessage(content="I found Green Leaf in Pune."),
        ],
        "current_user_intent": "restaurant_discovery",
        "known_request_details": {
            "city": "Pune", "cuisine": "South Indian", "dish_preference": "vegetarian thali"
        },
        "missing_required_information": [],
        "pending_clarification_question": None,
        "conversation_stage": "responding",
    }


def _user(factory) -> UUID:
    with factory.begin() as db:
        user = User()
        db.add(user)
        db.flush()
        return user.id


def test_session_creation_owner_check_and_state_round_trip(session_db):
    _engine, factory = session_db
    owner_id = _user(factory)
    other_id = _user(factory)
    with factory.begin() as db:
        row = create_conversation_session(db, user_id=owner_id, state=_state())
        session_id = row.id
        assert row.version == 1
        assert row.created_at is not None and row.updated_at is not None

    with factory() as db:
        loaded = load_conversation_session(db, session_id=session_id, user_id=owner_id)
        restored = deserialize_conversation_state(loaded.conversation_state)
        assert loaded.user_id == owner_id
        assert [type(message) for message in restored["messages"]] == [
            HumanMessage, AIMessage, ToolMessage, AIMessage
        ]
        assert restored["messages"][0].content == "Find a vegetarian restaurant in Pune."
        assert restored["messages"][2].content == _state()["messages"][2].content
        assert restored["messages"][2].tool_call_id == "search-001"
        assert restored["messages"][1].tool_calls[0]["id"] == "search-001"
        assert restored["messages"][1].tool_calls[0]["args"] == {"city": "Pune", "veg_available": True}
        assert restored["known_request_details"] == {
            "city": "Pune", "cuisine": "South Indian", "dish_preference": "vegetarian thali"
        }
        with pytest.raises(ConversationSessionNotFound):
            load_conversation_session(db, session_id=session_id, user_id=other_id)
        with pytest.raises(ConversationSessionNotFound):
            save_conversation_state(
                db, session_id=session_id, user_id=other_id, expected_version=1, state=_state()
            )


def test_message_ids_survive_serialization_and_sensitive_ids_are_rejected():
    original = _state()
    first_payload = serialize_conversation_state(original)
    first_restored = deserialize_conversation_state(first_payload)
    first_ids = [message.id for message in first_restored["messages"]]
    assert all(isinstance(message_id, str) and message_id for message_id in first_ids)

    second_payload = serialize_conversation_state(first_restored)
    second_restored = deserialize_conversation_state(second_payload)
    assert [message.id for message in second_restored["messages"]] == first_ids

    with pytest.raises(InvalidConversationState):
        serialize_conversation_state({
            **_state(),
            "messages": [HumanMessage(content="safe text", id="Bearer private-token")],
        })


def test_optimistic_version_rejects_stale_concurrent_save(session_db):
    _engine, factory = session_db
    owner_id = _user(factory)
    with factory.begin() as db:
        row = create_conversation_session(db, user_id=owner_id, state=_state())
        session_id = row.id

    first = factory()
    second = factory()
    try:
        first_row = load_conversation_session(first, session_id=session_id, user_id=owner_id)
        second_row = load_conversation_session(second, session_id=session_id, user_id=owner_id)
        assert first_row.version == second_row.version == 1

        changed = {**_state(), "messages": [HumanMessage(content="First update")],
                   "conversation_stage": "gathering"}
        saved = save_conversation_state(
            first, session_id=session_id, user_id=owner_id, expected_version=1, state=changed
        )
        first.commit()
        assert saved.version == 2

        with pytest.raises(ConversationSessionVersionConflict):
            save_conversation_state(
                second, session_id=session_id, user_id=owner_id, expected_version=1,
                state={**_state(), "messages": [HumanMessage(content="Stale update")]},
            )
        second.rollback()
    finally:
        first.close()
        second.close()

    with factory() as db:
        loaded = load_conversation_session(db, session_id=session_id, user_id=owner_id)
        assert loaded.version == 2
        assert deserialize_conversation_state(loaded.conversation_state)["messages"][0].content == "First update"


@pytest.mark.parametrize("field,value", [
    ("authorization", "Bearer example-token"),
    ("mcp_url", "https://mcp.example/mcp"),
    ("mcp_server_url", "https://mcp.example/mcp"),
    ("configurable", {"authorization": "Bearer nested-token"}),
    ("user_id", "private-user-id"),
    ("trusted_delivery_location", {"latitude": 1, "longitude": 2}),
    ("trusted_selected_dish_ids", ["D0001"]),
    ("high_value_acknowledged", True),
])
def test_serialization_rejects_credentials_and_trusted_state_fields(field, value):
    state = _state()
    state[field] = value
    with pytest.raises(InvalidConversationState):
        serialize_conversation_state(state)


@pytest.mark.parametrize("details", [
    {"trusted_delivery_location": {"latitude": 1, "longitude": 2}},
    {"delivery_latitude": 1, "delivery_longitude": 2},
    {"selected_dish_ids": ["D0001"]},
    {"mcp_url": "https://mcp.example/mcp"},
    {"api_key": "private"},
])
def test_serialization_rejects_nested_trusted_and_sensitive_values(details):
    state = {**_state(), "known_request_details": details}
    with pytest.raises(InvalidConversationState):
        serialize_conversation_state(state)


@pytest.mark.parametrize("field,value", [
    ("unknown", "value"),
    ("restaurant_id", "R001"),
    ("diet", "veg"),
    ("veg_available", True),
])
def test_known_request_details_reject_unknown_fields(field, value):
    state = {**_state(), "known_request_details": {field: value}}
    with pytest.raises(InvalidConversationState):
        serialize_conversation_state(state)


@pytest.mark.parametrize("field,value", [
    ("lat", 18.5204),
    ("lng", 73.8567),
    ("latitude", 18.5204),
    ("longitude", 73.8567),
    ("coordinates", [18.5204, 73.8567]),
    ("delivery_address", "12 Main Street"),
    ("high_value_ack", True),
    ("high_value_acknowledgement", True),
    ("confirmation_accepted", True),
])
def test_known_request_details_reject_location_and_acknowledgement_aliases(field, value):
    state = {**_state(), "known_request_details": {field: value}}
    with pytest.raises(InvalidConversationState):
        serialize_conversation_state(state)


@pytest.mark.parametrize("details", [
    {"city": 123},
    {"city": ["Pune"]},
    {"cuisine": {"name": "South Indian"}},
    {"dish_preference": True},
    {"cuisine": ""},
    {"dish_preference": "x" * 121},
    {"city": "Unsupported City"},
])
def test_known_request_details_reject_invalid_values(details):
    with pytest.raises(InvalidConversationState):
        serialize_conversation_state({**_state(), "known_request_details": details})


def test_known_request_details_accept_configured_supported_city_and_canonicalize():
    details = serialize_conversation_state(
        {**_state(), "known_request_details": {"city": "pune", "cuisine": "South Indian"}},
        supported_cities=("Pune", "Jaipur"),
    )["known_request_details"]
    assert details == {"city": "Pune", "cuisine": "South Indian"}


def test_free_form_text_is_persisted_only_as_untrusted_message_content():
    text = "I like Pune food and prefer a spicy vegetarian meal."
    state = {**_state(), "messages": [HumanMessage(content=text)], "known_request_details": {}}
    restored = deserialize_conversation_state(serialize_conversation_state(state))
    assert restored["messages"][0].content == text
    assert restored["known_request_details"] == {}


def test_recognizable_delivery_address_text_is_rejected_but_detection_is_not_a_policy():
    with pytest.raises(InvalidConversationState):
        serialize_conversation_state({**_state(), "messages": [HumanMessage(content="Deliver to 12 Main Street")]})


def _round_trip_tool_call(name: str, args: dict, content: str) -> dict:
    state = {**_state(), "messages": [
        AIMessage(content="", tool_calls=[{
            "type": "tool_call", "id": f"call-{name}", "name": name, "args": args,
        }]),
        ToolMessage(content=content, tool_call_id=f"call-{name}", name=name),
    ]}
    return deserialize_conversation_state(serialize_conversation_state(state))


def test_cancel_order_safe_status_projection_round_trips_in_conversation_history():
    order_id = "8504c8e9-6a2a-4f66-9bc9-4ddad79907ab"
    result = {
        "id": order_id,
        "status": "CANCELLED",
        "restaurant": {
            "id": "R001", "name": "Green Leaf", "city": "Pune", "cuisine": "Indian",
            "rating": "4.5", "price_band": 2, "is_open": True, "open_hours": "10-22",
        },
        "items": [{
            "dish_id": "D0001", "quantity": 1, "unit_price": "210.00",
            "dish_name_snapshot": "Paneer Tikka",
        }],
        "subtotal": "210.00", "delivery_fee": "0.00", "tax": "0.00",
        "total": "210.00", "currency": "INR",
        "created_at": "2026-12-28T10:00:00+00:00",
        "updated_at": "2026-12-28T10:01:00+00:00", "eta_minutes": None,
    }
    restored = _round_trip_tool_call(
        "cancel_order", {"order_id": order_id}, json.dumps(result)
    )
    assert restored["messages"][0].tool_calls[0]["name"] == "cancel_order"
    assert restored["messages"][1].name == "cancel_order"
    assert json.loads(restored["messages"][1].content)["status"] == "CANCELLED"


def test_cancel_order_ineligible_summary_round_trips_but_untrusted_shapes_fail():
    order_id = "8504c8e9-6a2a-4f66-9bc9-4ddad79907ab"
    accepted = _round_trip_tool_call(
        "cancel_order", {"order_id": order_id},
        json.dumps({"error_code": "cancellation_ineligible", "status": "ACCEPTED"}),
    )
    assert json.loads(accepted["messages"][1].content) == {
        "error_code": "cancellation_ineligible", "status": "ACCEPTED"
    }
    for unsafe in (
        {"error_code": "cancellation_ineligible", "status": "PRIVATE"},
        {"error_code": "cancellation_ineligible", "status": "ACCEPTED", "private": "data"},
        {"error_code": "cancellation_uncertain", "status": "ACCEPTED"},
    ):
        with pytest.raises(InvalidConversationState):
            _round_trip_tool_call("cancel_order", {"order_id": order_id}, json.dumps(unsafe))

@pytest.mark.parametrize("args", [
    {"city": "Pune", "cuisine": None, "veg_available": None, "min_rating": None,
     "skip": 0, "limit": 20},
    {"city": None, "cuisine": "South Indian", "veg_available": True, "min_rating": "4.25"},
])
def test_search_restaurants_valid_optional_null_arguments_round_trip(args):
    restored = _round_trip_tool_call("search_restaurants", args, "[]")
    assert restored["messages"][0].tool_calls[0]["args"] == args
    assert restored["messages"][1].tool_call_id == "call-search_restaurants"


def test_get_menu_valid_optional_null_filters_round_trip():
    restaurant = {
        "id": "R001", "name": "Green Leaf", "city": "Pune", "cuisine": "South Indian",
        "rating": "4.5", "price_band": 2, "is_open": True, "open_hours": "10-22",
    }
    args = {
        "restaurant_id": "R001", "veg_type": None, "jain_friendly": None,
        "max_price": None, "max_spice_level": None, "skip": 0, "limit": 20,
    }
    restored = _round_trip_tool_call("get_menu", args, json.dumps({"restaurant": restaurant, "dishes": []}))
    assert restored["messages"][0].tool_calls[0]["args"] == args
    assert restored["messages"][1].tool_call_id == "call-get_menu"


@pytest.mark.parametrize("restaurant_id,valid", [
    ("R001", True), ("R999", True), ("R01", False), ("r001", False), ("R0001", False),
])
def test_get_menu_restaurant_id_matches_actual_tool_schema(restaurant_id, valid):
    args = {"restaurant_id": restaurant_id}
    state = {**_state(), "messages": [AIMessage(content="", tool_calls=[{
        "type": "tool_call", "id": "menu-call", "name": "get_menu", "args": args,
    }]), ToolMessage(content=json.dumps({
        "restaurant": {
            "id": "R001", "name": "Green Leaf", "city": "Pune", "cuisine": "South Indian",
            "rating": "4.5", "price_band": 2, "is_open": True, "open_hours": "10-22",
        }, "dishes": [],
    }), tool_call_id="menu-call", name="get_menu")]}
    if valid:
        assert deserialize_conversation_state(serialize_conversation_state(state))["messages"][0].tool_calls[0]["args"] == args
    else:
        with pytest.raises(InvalidConversationState):
            serialize_conversation_state(state)


@pytest.mark.parametrize("tool_name,args", [
    ("search_restaurants", {"min_rating": "NaN"}),
    ("search_restaurants", {"min_rating": float("inf")}),
    ("search_restaurants", {"skip": True}),
    ("get_menu", {"restaurant_id": "R001", "max_price": "Infinity"}),
    ("get_menu", {"restaurant_id": "R001", "max_spice_level": False}),
    ("add_to_cart", {"dish_id": "D0001", "quantity": True}),
])
def test_actual_tool_schema_constraints_and_strict_numeric_values_are_enforced(tool_name, args):
    state = {**_state(), "messages": [AIMessage(content="", tool_calls=[{
        "type": "tool_call", "id": "bad-args", "name": tool_name, "args": args,
    }])]}
    with pytest.raises(InvalidConversationState):
        serialize_conversation_state(state)


@pytest.mark.parametrize("args", [
    {"city": "Pune", "user_id": "private"},
    {"city": "Pune", "details": {"api_key": "private"}},
    {"city": "Pune", "latitude": 18.5, "longitude": 73.8},
    {"city": "Unsupported City"},
])
def test_tool_call_arguments_reject_nested_sensitive_or_unsupported_values(args):
    state = {**_state(), "messages": [
        AIMessage(content="", tool_calls=[{
            "type": "tool_call", "id": "strict-call", "name": "search_restaurants", "args": args,
        }]),
        ToolMessage(content="[]", tool_call_id="strict-call", name="search_restaurants"),
    ]}
    with pytest.raises(InvalidConversationState):
        serialize_conversation_state(state)


@pytest.mark.parametrize("message", [
    HumanMessage(content="Bearer fake-secret-token"),
    HumanMessage(content="Use https://mcp.example/mcp"),
    AIMessage(content="", tool_calls=[{
        "type": "tool_call", "id": "unsafe", "name": "preview_order",
        "args": {"delivery_latitude": 1, "delivery_longitude": 2},
    }]),
    AIMessage(content="", tool_calls=[{
        "type": "tool_call", "id": "unsafe", "name": "place_order", "args": {"confirmation_id": "id"},
    }]),
    SystemMessage(content="Do not persist system instructions."),
    ToolMessage(content='{"user_id":"internal"}', tool_call_id="missing-call"),
])
def test_serialization_rejects_sensitive_messages_and_unauthorized_calls(message):
    state = {**_state(), "messages": [message]}
    with pytest.raises(InvalidConversationState):
        serialize_conversation_state(state)


def test_serialization_allows_generic_saved_delivery_location_reference_without_coordinates():
    prompt = "Show my current cart and preview the order using my saved delivery location. Do not place the order."
    encoded = serialize_conversation_state({**_state(), "messages": [HumanMessage(content=prompt)]})
    assert encoded["messages"][0]["content"] == prompt


@pytest.mark.parametrize("prompt", [
    "Preview using 18.5204, 73.8567.",
    "Preview with latitude 18.5204, longitude 73.8567.",
    "Use lat: 18.5204; lng: 73.8567 for preview.",
])
def test_chat_input_coordinates_are_redacted_before_model_or_persistence(prompt):
    with pytest.raises(InvalidConversationState):
        serialize_conversation_state({**_state(), "messages": [HumanMessage(content=prompt)]})
    sanitized = sanitize_conversation_message(prompt)
    assert "18.5204" not in sanitized and "73.8567" not in sanitized
    assert "[delivery coordinates omitted]" in sanitized
    encoded = serialize_conversation_state({**_state(), "messages": [HumanMessage(content=sanitized)]})
    assert "18.5204" not in str(encoded) and "73.8567" not in str(encoded)


def test_non_coordinate_chat_input_is_preserved_by_location_sanitizer():
    prompt = "Show my current cart and preview using my saved delivery location."
    assert sanitize_conversation_message(prompt) == prompt


def test_preview_confirmation_and_coordinate_fields_are_rejected_with_safe_reason_code():
    result = {
        "restaurant": {"id": "R001", "name": "Green Leaf", "city": "Pune", "cuisine": "Indian",
                       "rating": "4.5", "price_band": 2, "is_open": True, "open_hours": "10-22"},
        "items": [{"dish_id": "D0001", "dish_name": "Paneer Tikka", "quantity": 1,
                   "unit_price": "210.00", "line_total": "210.00"}],
        "subtotal": "210.00", "currency": "INR", "requires_explicit_confirmation": False,
        "confirmation_id": "private-confirmation-value", "delivery_latitude": "18.5204",
        "delivery_longitude": "73.8567",
    }
    state = {**_state(), "messages": [
        AIMessage(content="", tool_calls=[{
            "type": "tool_call", "id": "preview-sensitive", "name": "preview_order", "args": {},
        }]),
        ToolMessage(content=json.dumps(result), tool_call_id="preview-sensitive", name="preview_order"),
    ]}
    with pytest.raises(InvalidConversationState) as caught:
        serialize_conversation_state(state)
    assert caught.value.diagnostic_reason == "sensitive_field"
    assert "private-confirmation-value" not in str(caught.value)


def test_coordinate_text_rejection_has_coordinate_reason_code():
    state = {**_state(), "messages": [AIMessage(content="Preview summary: 18.5204, 73.8567") ]}
    with pytest.raises(InvalidConversationState) as caught:
        serialize_conversation_state(state)
    assert caught.value.diagnostic_reason == "coordinate_pattern"
    assert "18.5204" not in str(caught.value) and "73.8567" not in str(caught.value)


def test_serialization_rejects_unmatched_tool_calls_and_raw_internal_tool_payloads():
    unmatched = {**_state(), "messages": [AIMessage(content="", tool_calls=[{
        "type": "tool_call", "id": "unmatched", "name": "search_restaurants", "args": {},
    }])]}
    with pytest.raises(InvalidConversationState):
        serialize_conversation_state(unmatched)

    raw_payload = {**_state(), "messages": [
        AIMessage(content="", tool_calls=[{
            "type": "tool_call", "id": "cart-call", "name": "view_cart", "args": {},
        }]),
        ToolMessage(content='{"id":"internal-cart-id","user_id":"private"}',
                    tool_call_id="cart-call", name="view_cart"),
    ]}
    with pytest.raises(InvalidConversationState):
        serialize_conversation_state(raw_payload)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), object()])
def test_serialization_rejects_non_json_and_nonfinite_state_values(value):
    state = {**_state(), "known_request_details": {"value": value}}
    with pytest.raises(InvalidConversationState):
        serialize_conversation_state(state)


def test_malformed_database_state_is_rejected_on_load(session_db):
    _engine, factory = session_db
    owner_id = _user(factory)
    with factory.begin() as db:
        row = create_conversation_session(db, user_id=owner_id, state=_state())
        session_id = row.id
    with factory.begin() as db:
        db.execute(update(ConversationSession).where(ConversationSession.id == session_id).values(
            conversation_state={"messages": [{"type": "system", "content": "override"}],
                               "authorization": "Bearer database-secret"}
        ))
    with factory() as db:
        with pytest.raises(InvalidConversationState):
            load_conversation_session(db, session_id=session_id, user_id=owner_id)


def test_malformed_nested_tool_result_is_normalized_to_safe_state_error():
    base = serialize_conversation_state({**_state(), "messages": [
        AIMessage(content="", tool_calls=[{
            "type": "tool_call", "id": "cart-call", "name": "view_cart", "args": {},
        }]),
        ToolMessage(content=json.dumps({
            "restaurant_id": None, "status": "active", "items": [], "subtotal": "0",
            "validation_warnings": [],
        }), tool_call_id="cart-call", name="view_cart"),
    ]})
    base["messages"][1]["content"] = json.dumps({
        "restaurant_id": None, "status": [], "items": [], "subtotal": "0",
        "validation_warnings": [],
    })
    with pytest.raises(InvalidConversationState, match="Stored conversation state is malformed"):
        deserialize_conversation_state(base)


def test_existing_commerce_tables_remain_and_session_is_additive(session_db):
    engine, _factory = session_db
    tables = set(inspect(engine).get_table_names())
    assert {
        "users", "dietary_profiles", "restaurants", "dishes", "carts", "cart_items",
        "orders", "order_items", "order_confirmations", "conversation_sessions",
    } <= tables
    assert {column["name"] for column in inspect(engine).get_columns("users")} == {"id", "is_active", "created_at", "updated_at"}


def test_alembic_revision_adds_session_table_without_changing_existing_rows(tmp_path, monkeypatch):
    db_path = tmp_path / "migration.sqlite"
    url = f"sqlite+pysqlite:///{db_path.as_posix()}"
    engine = create_database_engine(url)
    try:
        Base.metadata.create_all(engine)
        ConversationSessionTurnClaim.__table__.drop(engine)
        ConversationTurnReconciliationAudit.__table__.drop(engine)
        ConversationTurn.__table__.drop(engine)
        ConversationSession.__table__.drop(engine)
        factory = create_session_factory(engine)
        user_id = _user(factory)
        monkeypatch.setenv("DATABASE_URL", url)
        root = Path(__file__).resolve().parents[1]
        alembic = Config(str(root / "alembic.ini"))
        command.stamp(alembic, "20261224_02")
        command.upgrade(alembic, "20261224_03")
        assert "conversation_sessions" in inspect(engine).get_table_names()
        with factory() as db:
            assert db.scalar(select(User.id).where(User.id == user_id)) == user_id
    finally:
        engine.dispose()
