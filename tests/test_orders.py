"""Tests for order preview and backend-issued cart confirmations."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
import hashlib
from pathlib import Path
from uuid import UUID, uuid4

import pytest
import jwt
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy import event
from sqlalchemy.orm import Session

from backend.app.auth import create_access_token, get_auth_settings
from backend.app.config import Settings
from backend.app.database import create_database_engine, create_session_factory, get_db
from backend.app.main import app
from backend.app.models import (
    Base,
    Cart,
    ConversationSession,
    ConversationTurn,
    DietaryProfile,
    Dish,
    Order,
    OrderConfirmation,
    Restaurant,
    User,
)
from backend.app.services.order_confirmations import cart_snapshot_hash, consume_confirmation
from backend.app.services.conversation_turns import (
    activate_conversation_execution_fence,
    claim_conversation_session_turn,
    mark_conversation_turn_uncertain_and_revoke_fence,
)
from backend.app.services.execution_grants import issue_execution_grant

_GRANT_KEY_DIR = Path(__file__).parent / "fixtures" / "execution_grant_test_keys"
_GRANT_PRIVATE = (_GRANT_KEY_DIR / "signer_a_private.pem").read_text(encoding="ascii")
_GRANT_PUBLIC = (_GRANT_KEY_DIR / "signer_a_public.pem").read_text(encoding="ascii")
_GRANT_KID = "order-test-signer"

TEST_SETTINGS = Settings(
    _env_file=None,
    jwt_secret_key=SecretStr("order-preview-test-secret-32-bytes-minimum!"),
    execution_grant_private_key=SecretStr(_GRANT_PRIVATE),
    execution_grant_active_kid=_GRANT_KID,
    execution_grant_public_keys={_GRANT_KID: _GRANT_PUBLIC},
)


@pytest.fixture
def order_api():
    engine = create_database_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    session_factory = create_session_factory(engine)
    users = [User(), User()]
    restaurant = Restaurant(
        id="R001", name="Preview Kitchen", city="Pune", cuisine="Indian", description="Menu",
        lat=Decimal("18.520000"), lng=Decimal("73.850000"), rating=Decimal("4.6"),
        open_hours="10:00-22:00", is_open=True, price_band=2,
    )
    dish = Dish(
        id="D0001", restaurant_id="R001", name="Veg Thali", veg_type="veg",
        jain_friendly=True, spice_level=2, allergens=[], price=Decimal("1000.00"),
        prep_minutes=20, rating=Decimal("4.5"),
    )
    with session_factory.begin() as session:
        session.add_all(
            [
                *users,
                *(DietaryProfile(user=user, diet="veg", allergens=[]) for user in users),
                restaurant,
                dish,
            ]
        )

    def override_db():
        with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_auth_settings] = lambda: TEST_SETTINGS
    headers = []
    for user in users:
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
            session_id, turn_id = conversation.id, turn.id
            session_version = conversation.version

        with session_factory() as session:
            claim_conversation_session_turn(
                session,
                user_id=user.id,
                session_id=session_id,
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
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client, session_factory, headers
    finally:
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_auth_settings, None)
        Base.metadata.drop_all(engine)
        engine.dispose()


def _add_dish(client: TestClient, headers: dict[str, str], quantity: int = 1) -> dict:
    response = client.post(
        "/api/cart/items", json={"dish_id": "D0001", "quantity": quantity}, headers=headers
    )
    assert response.status_code == 200
    return response.json()


def _preview_payload(
    *, high_value_confirmed: bool = False, latitude: str = "18.620000", longitude: str = "73.850000"
) -> dict[str, object]:
    return {
        "high_value_confirmed": high_value_confirmed,
        "delivery_latitude": latitude,
        "delivery_longitude": longitude,
    }


def _placement_payload(confirmation_id: str) -> dict[str, str]:
    return {"confirmation_id": confirmation_id}


def test_preview_requires_auth_and_returns_structured_empty_cart_error(order_api) -> None:
    client, _, _ = order_api
    unauthenticated = client.post("/api/orders/preview", json={})
    assert unauthenticated.status_code == 401
    assert unauthenticated.headers["www-authenticate"] == "Bearer"

    _, _, (headers, _) = order_api
    empty = client.post("/api/orders/preview", json=_preview_payload(), headers=headers)
    assert empty.status_code == 422
    assert empty.json()["detail"]["code"] == "empty_cart"


def test_preview_shows_snapshot_totals_and_issues_backend_confirmation(order_api) -> None:
    client, session_factory, (headers, _) = order_api
    cart = _add_dish(client, headers, quantity=2)
    response = client.post("/api/orders/preview", json=_preview_payload(), headers=headers)
    assert response.status_code == 200
    body = response.json()
    assert body["restaurant"]["id"] == "R001"
    assert body["items"] == [
        {
            "dish_id": "D0001",
            "dish_name": "Veg Thali",
            "quantity": 2,
            "unit_price": "1000.00",
            "line_total": "2000.00",
        }
    ]
    assert body["subtotal"] == "2000.00"
    assert body["requires_explicit_confirmation"] is False
    confirmation_id = UUID(body["confirmation_id"])
    with session_factory() as session:
        confirmation = session.get(OrderConfirmation, confirmation_id)
        assert confirmation is not None
        assert confirmation.user_id == UUID(cart["user_id"])
        assert confirmation.cart_id == UUID(cart["id"])
        assert confirmation.cart_version_snapshot == cart["version"]
        assert confirmation.cart_snapshot["subtotal"] == "2000.00"
        assert confirmation.cart_snapshot["delivery_latitude"] == "18.620000"
        assert confirmation.cart_snapshot["delivery_longitude"] == "73.850000"
        assert confirmation.cart_snapshot_hash == cart_snapshot_hash(confirmation.cart_snapshot)
        assert confirmation.expires_at.replace(tzinfo=UTC) > datetime.now(UTC)


def test_totals_above_2000_need_explicit_confirmation_before_id_issuance(order_api) -> None:
    client, _, (headers, _) = order_api
    _add_dish(client, headers, quantity=3)
    first_preview = client.post("/api/orders/preview", json=_preview_payload(), headers=headers)
    assert first_preview.status_code == 200
    assert first_preview.json()["subtotal"] == "3000.00"
    assert first_preview.json()["requires_explicit_confirmation"] is True
    assert first_preview.json()["confirmation_id"] is None

    acknowledged = client.post(
        "/api/orders/preview", json=_preview_payload(high_value_confirmed=True), headers=headers
    )
    assert acknowledged.status_code == 200
    assert acknowledged.json()["confirmation_id"] is not None
    assert acknowledged.json()["requires_explicit_confirmation"] is True


def test_confirmation_id_cannot_be_supplied_or_overridden_by_request(order_api) -> None:
    client, _, (headers, _) = order_api
    _add_dish(client, headers)
    payload = _preview_payload()
    payload["confirmation_id"] = "00000000-0000-0000-0000-000000000000"
    response = client.post(
        "/api/orders/preview",
        json=payload,
        headers=headers,
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    "overrides",
    [
        {"delivery_latitude": 91},
        {"delivery_longitude": -181},
        {"delivery_latitude": "NaN"},
        {"status": "DELIVERED"},
    ],
)
def test_preview_rejects_invalid_coordinates_and_status_override(order_api, overrides) -> None:
    client, _, (headers, _) = order_api
    _add_dish(client, headers)
    payload = _preview_payload()
    payload.update(overrides)
    response = client.post("/api/orders/preview", json=payload, headers=headers)
    assert response.status_code == 422


def test_preview_revalidates_dietary_restrictions(order_api) -> None:
    client, session_factory, (headers, _) = order_api
    cart = _add_dish(client, headers)
    with session_factory.begin() as session:
        profile = session.get(DietaryProfile, UUID(cart["user_id"]))
        profile.diet = "jain"
        # The fixture dish is Jain-friendly; adding a restricted allergen invalidates it.
        profile.allergens = ["peanut"]
        session.get(Dish, "D0001").allergens = ["peanut"]
    response = client.post("/api/orders/preview", json=_preview_payload(), headers=headers)
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "cart_dietary_validation_failed"
    assert response.json()["detail"]["incompatible_dishes"][0]["dish_id"] == "D0001"


def test_expired_confirmation_is_rejected_by_existing_service(order_api) -> None:
    client, session_factory, (headers, _) = order_api
    cart = _add_dish(client, headers)
    preview = client.post("/api/orders/preview", json=_preview_payload(), headers=headers).json()
    confirmation_id = UUID(preview["confirmation_id"])
    with session_factory() as session:
        confirmation = session.get(OrderConfirmation, confirmation_id)
        digest = confirmation.cart_snapshot_hash
        accepted = consume_confirmation(
            session,
            confirmation_id=confirmation_id,
            user_id=UUID(cart["user_id"]),
            cart_id=UUID(cart["id"]),
            current_cart_version=cart["version"],
            current_snapshot_hash=digest,
            now=confirmation.expires_at + timedelta(seconds=1),
        )
        assert accepted is False


def test_confirmation_is_owned_single_use_and_invalidated_by_cart_modification(order_api) -> None:
    client, session_factory, (owner_headers, _) = order_api
    cart = _add_dish(client, owner_headers)
    preview = client.post("/api/orders/preview", json=_preview_payload(), headers=owner_headers).json()
    confirmation_id = UUID(preview["confirmation_id"])
    with session_factory() as session:
        confirmation = session.get(OrderConfirmation, confirmation_id)
        digest = confirmation.cart_snapshot_hash
        common = {
            "confirmation_id": confirmation_id,
            "cart_id": UUID(cart["id"]),
            "current_cart_version": cart["version"],
            "current_snapshot_hash": digest,
        }
        other_user_id = session.scalar(
            select(User.id).where(User.id != UUID(cart["user_id"]))
        )
        assert other_user_id is not None
        assert not consume_confirmation(session, user_id=other_user_id, **common)

    updated = client.patch(
        f"/api/cart/items/{cart['items'][0]['id']}", json={"quantity": 2}, headers=owner_headers
    )
    assert updated.status_code == 200
    with session_factory() as session:
        confirmation = session.get(OrderConfirmation, confirmation_id)
        updated_cart = session.get(Cart, UUID(cart["id"]))
        assert not consume_confirmation(
            session,
            confirmation_id=confirmation_id,
            user_id=updated_cart.user_id,
            cart_id=updated_cart.id,
            current_cart_version=updated_cart.version,
            current_snapshot_hash=confirmation.cart_snapshot_hash,
        )


def test_confirmation_service_allows_only_one_consumption(order_api) -> None:
    client, session_factory, (headers, _) = order_api
    cart = _add_dish(client, headers)
    preview = client.post("/api/orders/preview", json=_preview_payload(), headers=headers).json()
    confirmation_id = UUID(preview["confirmation_id"])
    with session_factory.begin() as session:
        confirmation = session.get(OrderConfirmation, confirmation_id)
        arguments = {
            "confirmation_id": confirmation_id,
            "user_id": UUID(cart["user_id"]),
            "cart_id": UUID(cart["id"]),
            "current_cart_version": cart["version"],
            "current_snapshot_hash": confirmation.cart_snapshot_hash,
        }
        assert consume_confirmation(session, **arguments)
    with session_factory() as session:
        assert not consume_confirmation(session, **arguments)


def test_successful_placement_creates_order_and_checks_out_cart(order_api) -> None:
    client, session_factory, (headers, _) = order_api
    cart = _add_dish(client, headers, quantity=2)
    preview = client.post("/api/orders/preview", json=_preview_payload(), headers=headers).json()
    response = client.post(
        "/api/orders", json=_placement_payload(preview["confirmation_id"]), headers=headers
    )
    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "PLACED"
    assert body["restaurant"]["id"] == "R001"
    assert body["subtotal"] == "2000.00"
    assert body["total"] == "2000.00"
    assert body["eta_minutes"] == 55
    assert body["items"][0]["dish_name_snapshot"] == "Veg Thali"
    assert body["items"][0]["unit_price"] == "1000.00"
    with session_factory() as session:
        checked_out_cart = session.get(Cart, UUID(cart["id"]))
        assert checked_out_cart.status == "checked_out"
        assert checked_out_cart.version == cart["version"] + 1
        order = session.get(Order, UUID(body["id"]))
        assert order is not None
        assert order.delivery_fee == Decimal("0.00")
        assert order.tax == Decimal("0.00")
        assert order.delivery_address_snapshot["latitude"] == "18.620000"
        assert order.delivery_address_snapshot["longitude"] == "73.850000"
        confirmation = session.get(OrderConfirmation, UUID(preview["confirmation_id"]))
        assert confirmation.consumed_at is not None


def test_placement_rejects_invalid_wrong_user_expired_and_reused_confirmations(order_api) -> None:
    client, session_factory, (owner_headers, other_headers) = order_api
    _add_dish(client, owner_headers)
    preview = client.post("/api/orders/preview", json=_preview_payload(), headers=owner_headers).json()
    confirmation_id = preview["confirmation_id"]

    invalid = client.post(
        "/api/orders", json=_placement_payload("00000000-0000-0000-0000-000000000000"),
        headers=owner_headers,
    )
    assert invalid.status_code == 409
    assert invalid.json()["detail"]["code"] == "invalid_confirmation"

    wrong_user = client.post(
        "/api/orders", json=_placement_payload(confirmation_id), headers=other_headers
    )
    assert wrong_user.status_code == 409

    with session_factory.begin() as session:
        confirmation = session.get(OrderConfirmation, UUID(confirmation_id))
        confirmation.expires_at = datetime.now(UTC) - timedelta(seconds=1)
    expired = client.post(
        "/api/orders", json=_placement_payload(confirmation_id), headers=owner_headers
    )
    assert expired.status_code == 409

    with session_factory.begin() as session:
        confirmation = session.get(OrderConfirmation, UUID(confirmation_id))
        confirmation.expires_at = datetime.now(UTC) + timedelta(minutes=1)
    placed = client.post(
        "/api/orders", json=_placement_payload(confirmation_id), headers=owner_headers
    )
    assert placed.status_code == 201
    repeated = client.post(
        "/api/orders", json=_placement_payload(confirmation_id), headers=owner_headers
    )
    assert repeated.status_code == 200
    assert repeated.json()["id"] == placed.json()["id"]


def test_preview_coordinates_cannot_be_changed_during_placement(order_api) -> None:
    client, session_factory, (headers, _) = order_api
    _add_dish(client, headers)
    preview = client.post(
        "/api/orders/preview",
        json=_preview_payload(latitude="18.620000", longitude="73.850000"),
        headers=headers,
    ).json()
    changed_destination = client.post(
        "/api/orders",
        json={
            "confirmation_id": preview["confirmation_id"],
            "delivery_latitude": "19.000000",
            "delivery_longitude": "72.000000",
        },
        headers=headers,
    )
    assert changed_destination.status_code == 422

    placed = client.post(
        "/api/orders",
        json=_placement_payload(preview["confirmation_id"]),
        headers=headers,
    )
    assert placed.status_code == 201
    with session_factory() as session:
        order = session.get(Order, UUID(placed.json()["id"]))
        assert order.delivery_address_snapshot["latitude"] == "18.620000"
        assert order.delivery_address_snapshot["longitude"] == "73.850000"


def test_stale_confirmation_is_rejected_after_cart_change(order_api) -> None:
    client, session_factory, (headers, _) = order_api
    cart = _add_dish(client, headers)
    preview = client.post("/api/orders/preview", json=_preview_payload(), headers=headers).json()
    changed = client.patch(
        f"/api/cart/items/{cart['items'][0]['id']}", json={"quantity": 2}, headers=headers
    )
    assert changed.status_code == 200
    response = client.post(
        "/api/orders", json=_placement_payload(preview["confirmation_id"]), headers=headers
    )
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "invalid_confirmation"
    with session_factory() as session:
        assert session.query(Order).count() == 0


def test_placement_rolls_back_confirmation_order_and_cart_on_failure(order_api) -> None:
    client, session_factory, (headers, _) = order_api
    cart = _add_dish(client, headers)
    preview = client.post("/api/orders/preview", json=_preview_payload(), headers=headers).json()

    def fail_order_flush(session: Session, *_args: object) -> None:
        if any(isinstance(entity, Order) for entity in session.new):
            raise RuntimeError("forced placement failure")

    event.listen(Session, "before_flush", fail_order_flush)
    try:
        response = client.post(
            "/api/orders", json=_placement_payload(preview["confirmation_id"]), headers=headers
        )
    finally:
        event.remove(Session, "before_flush", fail_order_flush)

    assert response.status_code == 500
    with session_factory() as session:
        assert session.query(Order).count() == 0
        assert session.get(Cart, UUID(cart["id"])).status == "active"
        confirmation = session.get(OrderConfirmation, UUID(preview["confirmation_id"]))
        assert confirmation.consumed_at is None


def test_repeated_place_requests_create_at_most_one_order(order_api) -> None:
    client, session_factory, (headers, _) = order_api
    _add_dish(client, headers)
    preview = client.post("/api/orders/preview", json=_preview_payload(), headers=headers).json()
    payload = _placement_payload(preview["confirmation_id"])
    first = client.post("/api/orders", json=payload, headers=headers)
    second = client.post("/api/orders", json=payload, headers=headers)
    assert first.status_code == 201
    assert second.status_code == 200
    assert second.json()["id"] == first.json()["id"]
    with session_factory() as session:
        assert session.query(Order).count() == 1


def _placed_order(client: TestClient, headers: dict[str, str]) -> dict:
    _add_dish(client, headers)
    preview = client.post("/api/orders/preview", json=_preview_payload(), headers=headers).json()
    response = client.post(
        "/api/orders", json=_placement_payload(preview["confirmation_id"]), headers=headers
    )
    assert response.status_code == 201
    return response.json()


def test_tracking_requires_auth_and_scopes_order_to_owner(order_api) -> None:
    client, _, (owner_headers, other_headers) = order_api
    order = _placed_order(client, owner_headers)
    path = f"/api/orders/{order['id']}"
    unauthenticated = client.get(path)
    assert unauthenticated.status_code == 401
    assert unauthenticated.headers["www-authenticate"] == "Bearer"
    hidden = client.get(path, headers=other_headers)
    assert hidden.status_code == 404
    assert client.get("/api/orders/00000000-0000-0000-0000-000000000001", headers=owner_headers).status_code == 404


def test_tracking_and_cancellation_require_the_current_active_execution_grant(order_api) -> None:
    client, session_factory, (owner_headers, _) = order_api
    order = _placed_order(client, owner_headers)
    grantless_headers = {
        key: value for key, value in owner_headers.items()
        if key != "X-Twiggy-Execution-Grant"
    }

    tracking = client.get(f"/api/orders/{order['id']}", headers=grantless_headers)
    cancellation = client.post(
        f"/api/orders/{order['id']}/cancel", headers=grantless_headers
    )

    assert tracking.status_code == cancellation.status_code == 403
    with session_factory() as session:
        assert session.get(Order, UUID(order["id"])).status == "PLACED"


@pytest.mark.parametrize(
    "lifecycle_status",
    ["PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED", "CANCELLED"],
)
def test_tracking_returns_each_lifecycle_status(order_api, lifecycle_status: str) -> None:
    client, session_factory, (headers, _) = order_api
    order = _placed_order(client, headers)
    with session_factory.begin() as session:
        session.get(Order, UUID(order["id"])).status = lifecycle_status
    response = client.get(f"/api/orders/{order['id']}", headers=headers)
    assert response.status_code == 200
    body = response.json()
    # A tracking read performs one tick; both initial acknowledgement transitions
    # are immediate and still occur one at a time.
    expected_status = {"PLACED": "ACCEPTED", "ACCEPTED": "PREPARING"}.get(
        lifecycle_status, lifecycle_status
    )
    assert body["status"] == expected_status
    assert body["restaurant"]["id"] == "R001"
    assert body["items"][0]["dish_name_snapshot"] == "Veg Thali"
    assert body["subtotal"] == "1000.00"
    assert body["total"] == "1000.00"


def test_only_placed_order_can_be_cancelled(order_api) -> None:
    client, session_factory, (headers, _) = order_api
    order = _placed_order(client, headers)
    response = client.post(
        f"/api/orders/{order['id']}/cancel",
        json={"status": "DELIVERED"},
        headers=headers,
    )
    assert response.status_code == 200
    assert response.json()["status"] == "CANCELLED"
    with session_factory() as session:
        assert session.get(Order, UUID(order["id"])).status == "CANCELLED"


def test_repeated_cancellation_returns_ineligible_without_changing_terminal_order(order_api) -> None:
    client, session_factory, (headers, _) = order_api
    order = _placed_order(client, headers)
    first = client.post(f"/api/orders/{order['id']}/cancel", headers=headers)
    repeated = client.post(f"/api/orders/{order['id']}/cancel", headers=headers)

    assert first.status_code == 200 and first.json()["status"] == "CANCELLED"
    assert repeated.status_code == 409
    assert repeated.json()["detail"]["current_status"] == "CANCELLED"
    with session_factory() as session:
        assert session.get(Order, UUID(order["id"])).status == "CANCELLED"


@pytest.mark.parametrize(
    "lifecycle_status",
    ["ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED", "CANCELLED"],
)
def test_cancellation_is_rejected_after_placed(order_api, lifecycle_status: str) -> None:
    client, session_factory, (headers, _) = order_api
    order = _placed_order(client, headers)
    with session_factory.begin() as session:
        session.get(Order, UUID(order["id"])).status = lifecycle_status
    response = client.post(f"/api/orders/{order['id']}/cancel", headers=headers)
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "order_cannot_be_cancelled"
    assert response.json()["detail"]["current_status"] == lifecycle_status


def test_cancel_does_not_reveal_or_change_another_users_order(order_api) -> None:
    client, session_factory, (owner_headers, other_headers) = order_api
    order = _placed_order(client, owner_headers)
    response = client.post(f"/api/orders/{order['id']}/cancel", headers=other_headers)
    assert response.status_code == 404
    with session_factory() as session:
        assert session.get(Order, UUID(order["id"])).status == "PLACED"


def test_cancel_missing_order_returns_404(order_api) -> None:
    client, _, (headers, _) = order_api
    response = client.post(
        "/api/orders/00000000-0000-0000-0000-000000000001/cancel", headers=headers
    )
    assert response.status_code == 404


def test_placement_requires_a_current_signed_execution_grant(order_api) -> None:
    client, session_factory, (headers, _) = order_api
    cart = _add_dish(client, headers)
    preview = client.post("/api/orders/preview", json=_preview_payload(), headers=headers)
    assert preview.status_code == 200
    without_grant = {key: value for key, value in headers.items() if key != "X-Twiggy-Execution-Grant"}
    response = client.post(
        "/api/orders",
        json=_placement_payload(preview.json()["confirmation_id"]),
        headers=without_grant,
    )
    assert response.status_code == 403
    with session_factory() as session:
        assert session.query(Order).count() == 0
        assert session.get(Cart, UUID(cart["id"])).status == "active"
        confirmation = session.get(OrderConfirmation, UUID(preview.json()["confirmation_id"]))
        assert confirmation.consumed_at is None


def test_revoked_execution_fence_cannot_place_previewed_order(order_api) -> None:
    client, session_factory, (headers, _) = order_api
    cart = _add_dish(client, headers)
    preview = client.post("/api/orders/preview", json=_preview_payload(), headers=headers)
    assert preview.status_code == 200
    bearer = headers["Authorization"].split(" ", 1)[1]
    claims = jwt.decode(
        bearer,
        TEST_SETTINGS.jwt_secret_key.get_secret_value(),
        algorithms=["HS256"],
        issuer=TEST_SETTINGS.jwt_issuer,
        audience=TEST_SETTINGS.jwt_audience,
    )
    user_id = UUID(claims["sub"])
    with session_factory() as session:
        turn_id = session.scalar(
            select(ConversationTurn.id)
            .where(ConversationTurn.user_id == user_id, ConversationTurn.status == "IN_PROGRESS")
            .order_by(ConversationTurn.created_at)
            .limit(1)
        )
    assert turn_id is not None
    with session_factory() as session:
        mark_conversation_turn_uncertain_and_revoke_fence(
            session, user_id=user_id, turn_id=turn_id
        )

    response = client.post(
        "/api/orders",
        json=_placement_payload(preview.json()["confirmation_id"]),
        headers=headers,
    )
    assert response.status_code == 403
    with session_factory() as session:
        assert session.query(Order).count() == 0
        assert session.get(Cart, UUID(cart["id"])).status == "active"
        assert session.get(OrderConfirmation, UUID(preview.json()["confirmation_id"])).consumed_at is None
