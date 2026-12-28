"""Tests for authenticated cart management."""

from decimal import Decimal
import hashlib
import json
from pathlib import Path
from threading import Barrier
from uuid import UUID, uuid4

import jwt
import pytest
import httpx2
from fastapi.testclient import TestClient
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import SecretStr
from sqlalchemy import func, select

from backend.app.auth import create_access_token, get_auth_settings
from backend.app.config import Settings
from backend.app.database import create_database_engine, create_session_factory, get_db
from backend.app.main import app
from backend.app.models import (
    Base,
    Cart,
    CartItem,
    ConversationExecutionFence,
    ConversationSessionTurnClaim,
    ConversationSession,
    ConversationTurn,
    DietaryProfile,
    Dish,
    Restaurant,
    User,
)
from mcp_server.commerce_client import CommerceAPIClient
from mcp_server.server import create_app as create_mcp_app
import mcp_server.server as mcp_server_module
from backend.app.services.conversation_turns import (
    activate_conversation_execution_fence,
    claim_conversation_session_turn,
)
from backend.app.services.execution_grants import issue_execution_grant

_GRANT_TEST_DIR = Path(__file__).parent / "fixtures" / "execution_grant_test_keys"
_GRANT_PRIVATE = (_GRANT_TEST_DIR / "signer_a_private.pem").read_text(encoding="ascii")
_GRANT_PUBLIC = (_GRANT_TEST_DIR / "signer_a_public.pem").read_text(encoding="ascii")
_GRANT_KID = "cart-test-signer"
TEST_SETTINGS = Settings(
    _env_file=None,
    jwt_secret_key=SecretStr("cart-api-test-secret-32-bytes-minimum-value!"),
    execution_grant_private_key=SecretStr(_GRANT_PRIVATE),
    execution_grant_active_kid=_GRANT_KID,
    execution_grant_public_keys={_GRANT_KID: _GRANT_PUBLIC},
)


@pytest.fixture
def cart_api(tmp_path):
    engine = create_database_engine(f"sqlite+pysqlite:///{tmp_path / 'cart.sqlite'}")
    Base.metadata.create_all(engine)
    session_factory = create_session_factory(engine)
    first_user, second_user = User(), User()
    restaurants = [
        Restaurant(
            id="R001", name="One", city="Pune", cuisine="Indian", description="A",
            lat=Decimal("18.520000"), lng=Decimal("73.850000"), rating=Decimal("4.5"),
            open_hours="10:00-22:00", is_open=True, price_band=2,
        ),
        Restaurant(
            id="R002", name="Two", city="Pune", cuisine="Chinese", description="B",
            lat=Decimal("18.530000"), lng=Decimal("73.860000"), rating=Decimal("4.0"),
            open_hours="10:00-22:00", is_open=True, price_band=2,
        ),
    ]
    dishes = [
        Dish(
            id="D0001", restaurant_id="R001", name="Dosa", veg_type="veg",
            jain_friendly=True, spice_level=1, allergens=[], price=Decimal("125.50"),
            prep_minutes=10, rating=Decimal("4.2"),
        ),
        Dish(
            id="D0002", restaurant_id="R002", name="Noodles", veg_type="veg",
            jain_friendly=False, spice_level=2, allergens=[], price=Decimal("210.00"),
            prep_minutes=12, rating=Decimal("4.1"),
        ),
        Dish(
            id="D0003", restaurant_id="R001", name="Egg Curry", veg_type="egg",
            jain_friendly=False, spice_level=0, allergens=["egg", "peanut"],
            price=Decimal("160.00"), prep_minutes=15, rating=Decimal("4.0"),
        ),
        Dish(
            id="D0004", restaurant_id="R001", name="Chicken Curry", veg_type="nonveg",
            jain_friendly=False, spice_level=3, allergens=["dairy"],
            price=Decimal("240.00"), prep_minutes=20, rating=Decimal("4.0"),
        ),
        Dish(
            id="D0005", restaurant_id="R001", name="Jain Veg Curry", veg_type="veg",
            jain_friendly=True, spice_level=2, allergens=[],
            price=Decimal("180.00"), prep_minutes=14, rating=Decimal("4.1"),
        ),
    ]
    with session_factory.begin() as session:
        session.add_all([
            first_user,
            second_user,
            DietaryProfile(user=first_user, diet="nonveg", allergens=[]),
            DietaryProfile(user=second_user, diet="nonveg", allergens=[]),
            *restaurants,
            *dishes,
        ])

    def override_db():
        with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_auth_settings] = lambda: TEST_SETTINGS
    headers = []
    for user in (first_user, second_user):
        with session_factory.begin() as session:
            conversation = ConversationSession(
                user_id=user.id, conversation_state={"messages": []}
            )
            session.add(conversation)
            session.flush()
            turn = ConversationTurn(
                user_id=user.id,
                session_id=conversation.id,
                idempotency_key=uuid4(),
                request_fingerprint=hashlib.sha256(str(uuid4()).encode()).hexdigest(),
            )
            session.add(turn)
            session.flush()
            conversation_id = conversation.id
            turn_id = turn.id
            session_version = conversation.version

        with session_factory() as session:
            claim_conversation_session_turn(
                session,
                user_id=user.id,
                session_id=conversation_id,
                turn_id=turn_id,
                expected_session_version=session_version,
            )
        with session_factory() as session:
            identity = activate_conversation_execution_fence(
                session,
                user_id=user.id,
                turn_id=turn_id,
                expected_session_version=session_version,
            )
        with session_factory() as session:
            grant = issue_execution_grant(
                session, identity=identity, settings=TEST_SETTINGS
            )
        headers.append(
            {
                "Authorization": f"Bearer {create_access_token(user.id, TEST_SETTINGS)}",
                "X-Twiggy-Execution-Grant": grant,
            }
        )
    try:
        with TestClient(app) as client:
            yield client, session_factory, headers
    finally:
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_auth_settings, None)
        Base.metadata.drop_all(engine)
        engine.dispose()


def test_cart_endpoints_require_authentication(cart_api) -> None:
    client, _, _ = cart_api
    for response in (
        client.get("/api/cart"),
        client.get("/api/cart/panel"),
        client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}),
        client.patch("/api/cart/items/00000000-0000-0000-0000-000000000001", json={"quantity": 1}),
        client.delete("/api/cart/items/00000000-0000-0000-0000-000000000001"),
    ):
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"


def test_live_cart_panel_is_read_only_authenticated_and_owner_scoped(cart_api) -> None:
    client, session_factory, (owner_headers, other_headers) = cart_api

    empty = client.get("/api/cart/panel", headers=owner_headers)
    assert empty.status_code == 200
    assert empty.json() == {
        "cart_id": None, "restaurant_name": None, "items": [], "subtotal": "0.00",
        "validation_warnings": [],
    }
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(Cart)) == 0

    added = client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 2}, headers=owner_headers)
    assert added.status_code == 200
    owner_view = client.get("/api/cart/panel", headers=owner_headers)
    assert owner_view.status_code == 200
    body = owner_view.json()
    assert body["restaurant_name"] == "One"
    assert body["subtotal"] == "251.00"
    assert body["items"][0] == {
        "id": added.json()["items"][0]["id"], "dish_id": "D0001", "dish_name": "Dosa",
        "quantity": 2, "unit_price": "125.50", "line_total": "251.00",
        "veg_type": "veg", "jain_friendly": True, "allergens": [], "spice_level": 1,
    }
    assert "user_id" not in body and "delivery_address" not in body
    other_view = client.get("/api/cart/panel", headers=other_headers)
    assert other_view.status_code == 200
    assert other_view.json()["cart_id"] is None
    assert other_view.json()["items"] == []


def test_concurrent_quantity_updates_serialize_and_leave_one_valid_quantity(cart_api) -> None:
    from concurrent.futures import ThreadPoolExecutor

    client, session_factory, (headers, _) = cart_api
    added = client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers)
    item_id = added.json()["items"][0]["id"]
    barrier = Barrier(2)

    def set_quantity(quantity: int):
        barrier.wait(timeout=4)
        return client.patch(f"/api/cart/items/{item_id}", json={"quantity": quantity}, headers=headers)

    with ThreadPoolExecutor(max_workers=2) as workers:
        responses = list(workers.map(set_quantity, (2, 3)))
    assert all(response.status_code in {200, 409} for response in responses)
    successful = [response for response in responses if response.status_code == 200]
    assert successful
    panel = client.get("/api/cart/panel", headers=headers)
    assert panel.status_code == 200
    assert panel.json()["items"][0]["quantity"] in {2, 3}
    with session_factory() as session:
        db_item = session.get(CartItem, UUID(item_id))
        assert db_item is not None and db_item.quantity in {2, 3}


def test_get_cart_creates_isolated_empty_cart(cart_api) -> None:
    client, session_factory, (first_headers, second_headers) = cart_api
    first = client.get("/api/cart", headers=first_headers)
    again = client.get("/api/cart", headers=first_headers)
    second = client.get("/api/cart", headers=second_headers)
    assert first.status_code == 200
    assert first.json()["items"] == []
    assert first.json()["subtotal"] == "0.00"
    assert first.json()["id"] == again.json()["id"]
    assert first.json()["id"] != second.json()["id"]
    with session_factory() as session:
        assert session.query(Cart).count() == 2


def test_add_uses_catalog_price_and_duplicate_increments_quantity(cart_api) -> None:
    client, _, (headers, _) = cart_api
    added = client.post(
        "/api/cart/items", json={"dish_id": "D0001", "quantity": 2}, headers=headers
    )
    assert added.status_code == 200
    body = added.json()
    assert body["restaurant_id"] == "R001"
    assert body["items"][0]["unit_price"] == "125.50"
    assert body["subtotal"] == "251.00"

    duplicate = client.post(
        "/api/cart/items", json={"dish_id": "D0001", "quantity": 3}, headers=headers
    )
    assert duplicate.status_code == 200
    assert duplicate.json()["items"][0]["quantity"] == 5
    assert duplicate.json()["subtotal"] == "627.50"


def test_add_to_cart_requires_active_execution_grant_and_rejects_identity_mismatch(cart_api) -> None:
    client, session_factory, (owner_headers, other_headers) = cart_api
    no_grant_headers = {"Authorization": owner_headers["Authorization"]}

    missing = client.post(
        "/api/cart/items",
        json={"dish_id": "D0001", "quantity": 1},
        headers=no_grant_headers,
    )
    cross_user = client.post(
        "/api/cart/items",
        json={"dish_id": "D0001", "quantity": 1},
        headers={
            "Authorization": owner_headers["Authorization"],
            "X-Twiggy-Execution-Grant": other_headers["X-Twiggy-Execution-Grant"],
        },
    )

    assert missing.status_code == 403
    assert cross_user.status_code == 403
    with session_factory() as session:
        assert session.query(Cart).count() == 0
        assert session.query(CartItem).count() == 0


def test_malformed_cart_request_cannot_select_legacy_authorization_mode(cart_api) -> None:
    client, session_factory, (headers, _) = cart_api
    response = client.post(
        "/api/cart/items",
        json={"dish_id": "D0001", "quantity": 1, "legacy": True},
        headers={"Authorization": headers["Authorization"]},
    )
    assert response.status_code == 422
    with session_factory() as session:
        assert session.query(Cart).count() == 0


@pytest.mark.parametrize("grant_change", ["wrong-turn", "wrong-generation", "expired", "wrong-audience", "unknown-kid"])
def test_cart_mutation_rejects_mismatched_or_invalid_signed_grant(
    cart_api, grant_change: str
) -> None:
    client, session_factory, (headers, _) = cart_api
    token = headers["X-Twiggy-Execution-Grant"]
    payload = jwt.decode(token, options={"verify_signature": False}, algorithms=["RS256"])
    header = {"typ": "JWT", "kid": _GRANT_KID}
    if grant_change == "wrong-turn":
        wrong_turn = str(uuid4())
        payload["turn_id"] = wrong_turn
        payload["scope"]["id"] = wrong_turn
    elif grant_change == "wrong-generation":
        payload["generation"] += 1
    elif grant_change == "expired":
        payload["iat"] -= 300
        payload["exp"] = payload["iat"] + 120
    elif grant_change == "wrong-audience":
        payload["aud"] = "wrong-commerce-service"
    elif grant_change == "unknown-kid":
        header["kid"] = "unknown-cart-verifier"
    invalid = jwt.encode(payload, _GRANT_PRIVATE, algorithm="RS256", headers=header)

    response = client.post(
        "/api/cart/items",
        json={"dish_id": "D0001", "quantity": 1},
        headers={**headers, "X-Twiggy-Execution-Grant": invalid},
    )
    assert response.status_code == 403
    with session_factory() as session:
        assert session.query(Cart).count() == 0
        assert session.query(CartItem).count() == 0


@pytest.mark.parametrize("terminal_state", ["REVOKED", "FINISHED"])
def test_cart_mutation_rejects_terminal_execution_fence(cart_api, terminal_state: str) -> None:
    client, session_factory, (headers, _) = cart_api
    from backend.app.services.execution_grants import verify_execution_grant

    claims = verify_execution_grant(
        headers["X-Twiggy-Execution-Grant"], settings=TEST_SETTINGS
    )
    with session_factory.begin() as session:
        fence = session.get(ConversationExecutionFence, claims.execution_id)
        assert fence is not None
        fence.state = terminal_state

    response = client.post(
        "/api/cart/items",
        json={"dish_id": "D0001", "quantity": 1},
        headers=headers,
    )
    assert response.status_code == 403
    with session_factory() as session:
        assert session.query(Cart).count() == 0
        assert session.query(CartItem).count() == 0


def test_cart_mutation_requires_exact_active_session_claim(cart_api) -> None:
    client, session_factory, (headers, _) = cart_api
    from backend.app.services.execution_grants import verify_execution_grant

    claims = verify_execution_grant(
        headers["X-Twiggy-Execution-Grant"], settings=TEST_SETTINGS
    )
    assert claims.session_id is not None
    with session_factory.begin() as session:
        claim = session.get(ConversationSessionTurnClaim, claims.session_id)
        assert claim is not None and claim.active_turn_id == claims.turn_id
        session.delete(claim)

    response = client.post(
        "/api/cart/items",
        json={"dish_id": "D0001", "quantity": 1},
        headers=headers,
    )
    assert response.status_code == 403
    with session_factory() as session:
        assert session.query(Cart).count() == 0
        assert session.query(CartItem).count() == 0


def test_get_cart_requires_grant_only_when_it_would_create_a_cart(cart_api) -> None:
    client, session_factory, (headers, _) = cart_api
    no_grant_headers = {"Authorization": headers["Authorization"]}

    blocked_create = client.get("/api/cart", headers=no_grant_headers)
    assert blocked_create.status_code == 403
    with session_factory() as session:
        assert session.query(Cart).count() == 0

    created = client.get("/api/cart", headers=headers)
    assert created.status_code == 200
    assert created.json()["items"] == []
    # Reading an already existing cart remains a legacy read-only operation.
    existing_read = client.get("/api/cart", headers=no_grant_headers)
    assert existing_read.status_code == 200
    assert existing_read.json()["id"] == created.json()["id"]
    with session_factory() as session:
        assert session.query(Cart).count() == 1


def test_cart_mutation_commit_failure_rolls_back_all_rows(cart_api, monkeypatch) -> None:
    from backend.app.routers import cart as cart_router

    client, session_factory, (headers, _) = cart_api

    def fail_commit(_db):
        raise RuntimeError("injected cart commit failure")

    monkeypatch.setattr(cart_router, "_commit_cart_write", fail_commit)
    with pytest.raises(RuntimeError, match="injected cart commit failure"):
        client.post(
            "/api/cart/items",
            json={"dish_id": "D0001", "quantity": 1},
            headers=headers,
        )
    with session_factory() as session:
        assert session.query(Cart).count() == 0
        assert session.query(CartItem).count() == 0


@pytest.mark.anyio
@pytest.mark.parametrize("include_grant", [True, False])
async def test_mcp_add_to_cart_reaches_real_commerce_enforcement_boundary(
    cart_api, monkeypatch, include_grant: bool
) -> None:
    client, session_factory, (headers, _) = cart_api
    monkeypatch.setenv("COMMERCE_API_BASE_URL", "http://commerce.test")
    monkeypatch.setenv("EXECUTION_GRANT_ACTIVE_KID", _GRANT_KID)
    monkeypatch.setenv(
        "EXECUTION_GRANT_PUBLIC_KEYS", json.dumps({_GRANT_KID: _GRANT_PUBLIC})
    )
    monkeypatch.delenv("EXECUTION_GRANT_RETIRED_AT", raising=False)
    monkeypatch.setenv("EXECUTION_GRANT_LIFETIME_SECONDS", "120")
    commerce_transport = httpx2.ASGITransport(app=app)
    monkeypatch.setattr(
        mcp_server_module,
        "get_commerce_client",
        lambda: CommerceAPIClient("http://commerce.test", transport=commerce_transport),
    )

    mcp_app = create_mcp_app()
    mcp_transport = httpx2.ASGITransport(app=mcp_app)
    request_headers = {"Authorization": headers["Authorization"]}
    if include_grant:
        request_headers["X-Twiggy-Execution-Grant"] = headers["X-Twiggy-Execution-Grant"]
    async with mcp_app.router.lifespan_context(mcp_app):
        async with httpx2.AsyncClient(
            transport=mcp_transport,
            base_url="http://127.0.0.1:8001",
            headers=request_headers,
            timeout=10,
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8001/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as mcp_session:
                    await mcp_session.initialize()
                    result = await mcp_session.call_tool(
                        "add_to_cart", {"dish_id": "D0001", "quantity": 1}
                    )

    assert result.is_error is (not include_grant)
    with session_factory() as db:
        cart_count = db.query(Cart).count()
        item_count = db.query(CartItem).count()
        assert cart_count == (1 if include_grant else 0)
        assert item_count == (1 if include_grant else 0)


def test_get_cart_fence_lock_precedes_user_lock_when_creating(cart_api, monkeypatch) -> None:
    from backend.app.routers import cart as cart_router

    client, _, (headers, _) = cart_api
    events = []
    original_authorize = cart_router.authorize_cart_mutation_in_transaction
    original_lock_user = cart_router._lock_user

    def observe_authorize(*args, **kwargs):
        events.append("fence")
        return original_authorize(*args, **kwargs)

    def observe_user_lock(*args, **kwargs):
        events.append("user")
        return original_lock_user(*args, **kwargs)

    monkeypatch.setattr(
        cart_router, "authorize_cart_mutation_in_transaction", observe_authorize
    )
    monkeypatch.setattr(cart_router, "_lock_user", observe_user_lock)

    response = client.get("/api/cart", headers=headers)

    assert response.status_code == 200
    assert events == ["fence", "user"]


def test_add_rejects_missing_dish_and_mixed_restaurant(cart_api) -> None:
    client, _, (headers, _) = cart_api
    missing = client.post(
        "/api/cart/items", json={"dish_id": "D9999", "quantity": 1}, headers=headers
    )
    assert missing.status_code == 404

    client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers)
    mixed = client.post(
        "/api/cart/items", json={"dish_id": "D0002", "quantity": 1}, headers=headers
    )
    assert mixed.status_code == 409
    cart = client.get("/api/cart", headers=headers).json()
    assert cart["restaurant_id"] == "R001"
    assert [item["dish_id"] for item in cart["items"]] == ["D0001"]


@pytest.mark.parametrize(
    "payload",
    [
        {"dish_id": "D0001", "quantity": 0},
        {"dish_id": "D0001", "quantity": -1},
        {"dish_id": "D0001", "quantity": 1.5},
        {"dish_id": "D0001", "quantity": True},
        {"dish_id": "D0001", "quantity": 1, "unit_price": 0.01},
        {"dish_id": "invalid", "quantity": 1},
    ],
)
def test_add_rejects_invalid_quantity_or_client_price(cart_api, payload) -> None:
    client, _, (headers, _) = cart_api
    assert client.post("/api/cart/items", json=payload, headers=headers).status_code == 422


def test_update_quantity_uses_stored_price_and_delete_empties_cart(cart_api) -> None:
    client, _, (headers, _) = cart_api
    created = client.post(
        "/api/cart/items", json={"dish_id": "D0001", "quantity": 2}, headers=headers
    ).json()
    item_id = created["items"][0]["id"]
    updated = client.patch(
        f"/api/cart/items/{item_id}", json={"quantity": 4}, headers=headers
    )
    assert updated.status_code == 200
    assert updated.json()["subtotal"] == "502.00"
    assert updated.json()["items"][0]["unit_price"] == "125.50"
    assert updated.json()["version"] > created["version"]

    deleted = client.delete(f"/api/cart/items/{item_id}", headers=headers)
    assert deleted.status_code == 200
    assert deleted.json()["items"] == []
    assert deleted.json()["restaurant_id"] is None
    assert deleted.json()["subtotal"] == "0.00"


@pytest.mark.parametrize("method", ["patch", "delete"])
def test_cart_item_cannot_be_accessed_by_another_user(cart_api, method: str) -> None:
    client, _, (owner_headers, other_headers) = cart_api
    cart = client.post(
        "/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=owner_headers
    ).json()
    path = f"/api/cart/items/{cart['items'][0]['id']}"
    response = (
        client.patch(path, json={"quantity": 2}, headers=other_headers)
        if method == "patch"
        else client.delete(path, headers=other_headers)
    )
    assert response.status_code == 404
    assert client.get("/api/cart", headers=other_headers).json()["items"] == []


@pytest.mark.parametrize("quantity", [0, -2, 1.2, True])
def test_update_rejects_invalid_quantity(cart_api, quantity) -> None:
    client, _, (headers, _) = cart_api
    item_id = client.post(
        "/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers
    ).json()["items"][0]["id"]
    response = client.patch(
        f"/api/cart/items/{item_id}", json={"quantity": quantity}, headers=headers
    )
    assert response.status_code == 422


def test_unknown_cart_item_returns_404(cart_api) -> None:
    client, _, (headers, _) = cart_api
    missing_id = "00000000-0000-0000-0000-000000000001"
    assert client.patch(
        f"/api/cart/items/{missing_id}", json={"quantity": 1}, headers=headers
    ).status_code == 404
    assert client.delete(f"/api/cart/items/{missing_id}", headers=headers).status_code == 404


def _set_profile(session_factory, user_id, diet: str, allergens: list[str]) -> None:
    with session_factory.begin() as session:
        profile = session.get(DietaryProfile, UUID(user_id))
        profile.diet = diet
        profile.allergens = allergens


@pytest.mark.parametrize(
    ("diet", "dish_id", "expected_status"),
    [
        ("veg", "D0001", 200),
        ("veg", "D0003", 422),
        ("veg", "D0004", 422),
        ("eggetarian", "D0003", 200),
        ("eggetarian", "D0004", 422),
        ("nonveg", "D0004", 200),
        ("jain", "D0005", 200),
        ("jain", "D0003", 422),
    ],
)
def test_each_diet_enforces_its_allowed_dishes(cart_api, diet, dish_id, expected_status) -> None:
    client, session_factory, (headers, _) = cart_api
    user_id = client.get("/api/cart", headers=headers).json()["user_id"]
    _set_profile(session_factory, user_id, diet, [])
    response = client.post(
        "/api/cart/items", json={"dish_id": dish_id, "quantity": 1}, headers=headers
    )
    assert response.status_code == expected_status
    if expected_status == 422:
        assert response.json()["detail"]["code"] == "cart_dietary_validation_failed"
        assert response.json()["detail"]["incompatible_dishes"][0]["dish_id"] == dish_id


def test_allergen_matching_is_case_insensitive_and_reports_multiple_reasons(cart_api) -> None:
    client, session_factory, (headers, _) = cart_api
    user_id = client.get("/api/cart", headers=headers).json()["user_id"]
    _set_profile(session_factory, user_id, "veg", [" Peanut ", "EGG"])
    response = client.post(
        "/api/cart/items", json={"dish_id": "D0003", "quantity": 1}, headers=headers
    )
    assert response.status_code == 422
    dish_errors = response.json()["detail"]["incompatible_dishes"][0]
    assert dish_errors["dish_id"] == "D0003"
    assert {reason["code"] for reason in dish_errors["reasons"]} == {"diet_mismatch", "allergen"}
    assert sum(reason["code"] == "allergen" for reason in dish_errors["reasons"]) == 2


def test_cart_read_rejects_preexisting_incompatible_items(cart_api) -> None:
    client, session_factory, (headers, _) = cart_api
    created = client.post(
        "/api/cart/items", json={"dish_id": "D0004", "quantity": 1}, headers=headers
    )
    assert created.status_code == 200
    user_id = created.json()["user_id"]
    _set_profile(session_factory, user_id, "veg", [])
    response = client.get("/api/cart", headers=headers)
    assert response.status_code == 422
    assert response.json()["detail"]["incompatible_dishes"][0]["dish_id"] == "D0004"


def test_add_validates_all_preexisting_items_before_mutation(cart_api) -> None:
    client, session_factory, (headers, _) = cart_api
    created = client.post(
        "/api/cart/items", json={"dish_id": "D0004", "quantity": 1}, headers=headers
    ).json()
    _set_profile(session_factory, created["user_id"], "veg", [])
    response = client.post(
        "/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers
    )
    assert response.status_code == 422
    assert response.json()["detail"]["incompatible_dishes"][0]["dish_id"] == "D0004"
    with session_factory() as session:
        assert session.query(CartItem).count() == 1


def test_unknown_spice_level_is_reported_as_unverified_not_safe(cart_api) -> None:
    client, _, (headers, _) = cart_api
    response = client.post(
        "/api/cart/items", json={"dish_id": "D0003", "quantity": 1}, headers=headers
    )
    assert response.status_code == 200
    warnings = response.json()["validation_warnings"]
    assert warnings == [
        {
            "dish_id": "D0003",
            "dish_name": "Egg Curry",
            "code": "spice_level_unknown",
            "message": "Spice level is unknown; it has not been verified as safe.",
        }
    ]
    reread = client.get("/api/cart", headers=headers)
    assert reread.json()["validation_warnings"] == warnings


def test_request_cannot_supply_identity_or_override_dietary_rules(cart_api) -> None:
    client, _, (headers, _) = cart_api
    response = client.post(
        "/api/cart/items",
        json={"dish_id": "D0004", "quantity": 1, "user_id": "attacker", "diet": "veg"},
        headers=headers,
    )
    assert response.status_code == 422
