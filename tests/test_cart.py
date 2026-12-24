"""Tests for authenticated cart management."""

from decimal import Decimal
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from backend.app.auth import create_access_token, get_auth_settings
from backend.app.config import Settings
from backend.app.database import create_database_engine, create_session_factory, get_db
from backend.app.main import app
from backend.app.models import Base, Cart, CartItem, DietaryProfile, Dish, Restaurant, User

TEST_SETTINGS = Settings(
    _env_file=None,
    jwt_secret_key=SecretStr("cart-api-test-secret-32-bytes-minimum-value!"),
)


@pytest.fixture
def cart_api():
    engine = create_database_engine("sqlite+pysqlite:///:memory:")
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
    headers = [
        {"Authorization": f"Bearer {create_access_token(user.id, TEST_SETTINGS)}"}
        for user in (first_user, second_user)
    ]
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
        client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}),
        client.patch("/api/cart/items/00000000-0000-0000-0000-000000000001", json={"quantity": 1}),
        client.delete("/api/cart/items/00000000-0000-0000-0000-000000000001"),
    ):
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"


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
