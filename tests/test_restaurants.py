"""Tests for authenticated restaurant discovery."""

from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from backend.app.auth import create_access_token, get_auth_settings, get_current_user
from backend.app.config import Settings
from backend.app.database import create_database_engine, create_session_factory, get_db
from backend.app.models import Base, Dish, Restaurant, User
from backend.app.main import app

TEST_SETTINGS = Settings(
    _env_file=None,
    jwt_secret_key=SecretStr("restaurant-discovery-test-secret-32-bytes-minimum!"),
)


@pytest.fixture
def restaurant_api():
    engine = create_database_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    session_factory = create_session_factory(engine)

    restaurants = [
        Restaurant(
            id="R001", name="Bengaluru Veg", city="Bengaluru", cuisine="South Indian",
            description="Vegetarian choices", lat=Decimal("13.042210"), lng=Decimal("77.613550"),
            rating=Decimal("4.7"), open_hours="10:00-23:00", is_open=True, price_band=2,
        ),
        Restaurant(
            id="R002", name="Bengaluru Meat", city="Bengaluru", cuisine="Chinese",
            description="No vegetarian dishes", lat=Decimal("13.052210"), lng=Decimal("77.623550"),
            rating=Decimal("3.8"), open_hours="10:00-23:00", is_open=False, price_band=3,
        ),
        Restaurant(
            id="R003", name="Mumbai Veg", city="Mumbai", cuisine="South Indian",
            description="Another vegetarian choice", lat=Decimal("19.042210"), lng=Decimal("72.813550"),
            rating=Decimal("4.9"), open_hours="10:00-23:00", is_open=True, price_band=1,
        ),
    ]
    dishes = [
        Dish(
            id="D0001", restaurant_id="R001", name="Dosa", veg_type="veg", jain_friendly=True,
            spice_level=2, allergens=[], price=Decimal("200.00"), prep_minutes=10,
            rating=Decimal("4.0"),
        ),
        Dish(
            id="D0002", restaurant_id="R002", name="Chicken", veg_type="nonveg", jain_friendly=False,
            spice_level=3, allergens=[], price=Decimal("300.00"), prep_minutes=20,
            rating=Decimal("4.0"),
        ),
        Dish(
            id="D0003", restaurant_id="R003", name="Idli", veg_type="veg", jain_friendly=True,
            spice_level=0, allergens=[], price=Decimal("120.00"), prep_minutes=8,
            rating=Decimal("4.1"),
        ),
        Dish(
            id="D0004", restaurant_id="R001", name="Mild Veg", veg_type="veg", jain_friendly=False,
            spice_level=1, allergens=[], price=Decimal("120.00"), prep_minutes=9,
            rating=Decimal("4.2"),
        ),
        Dish(
            id="D0005", restaurant_id="R001", name="Egg Dish", veg_type="egg", jain_friendly=True,
            spice_level=0, allergens=["egg"], price=Decimal("100.00"), prep_minutes=8,
            rating=Decimal("4.0"),
        ),
        Dish(
            id="D0006", restaurant_id="R001", name="Spicy Meat", veg_type="nonveg", jain_friendly=False,
            spice_level=5, allergens=[], price=Decimal("300.00"), prep_minutes=20,
            rating=Decimal("4.3"),
        ),
    ]
    user = User()
    with session_factory.begin() as session:
        session.add_all([*restaurants, *dishes, user])

    def override_db():
        with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_auth_settings] = lambda: TEST_SETTINGS
    token = create_access_token(user.id, TEST_SETTINGS)
    try:
        with TestClient(app) as client:
            yield client, session_factory, {"Authorization": f"Bearer {token}"}
    finally:
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_auth_settings, None)
        app.dependency_overrides.pop(get_current_user, None)
        Base.metadata.drop_all(engine)
        engine.dispose()


def test_restaurants_requires_authentication(restaurant_api) -> None:
    client, _, _ = restaurant_api
    response = client.get("/api/restaurants")
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_restaurant_discovery_returns_pydantic_details(restaurant_api) -> None:
    client, _, headers = restaurant_api
    response = client.get("/api/restaurants", headers=headers)
    assert response.status_code == 200
    assert [restaurant["id"] for restaurant in response.json()] == ["R001", "R002", "R003"]
    assert response.json()[0]["name"] == "Bengaluru Veg"
    assert response.json()[0]["rating"] == "4.7"


def test_restaurant_filters_can_be_combined(restaurant_api) -> None:
    client, _, headers = restaurant_api
    response = client.get(
        "/api/restaurants",
        params={"city": "bengaluru", "cuisine": "south indian", "veg_available": "true", "min_rating": 4.5},
        headers=headers,
    )
    assert response.status_code == 200
    assert [restaurant["id"] for restaurant in response.json()] == ["R001"]


def test_veg_availability_filter_selects_restaurants_with_or_without_veg_dishes(restaurant_api) -> None:
    client, _, headers = restaurant_api
    vegetarian = client.get("/api/restaurants", params={"veg_available": True}, headers=headers)
    without_vegetarian = client.get("/api/restaurants", params={"veg_available": False}, headers=headers)
    assert [restaurant["id"] for restaurant in vegetarian.json()] == ["R001", "R003"]
    assert [restaurant["id"] for restaurant in without_vegetarian.json()] == ["R002"]


def test_pagination_is_stable_and_applies_skip_and_limit(restaurant_api) -> None:
    client, _, headers = restaurant_api
    first_page = client.get("/api/restaurants", params={"skip": 0, "limit": 2}, headers=headers)
    second_page = client.get("/api/restaurants", params={"skip": 2, "limit": 2}, headers=headers)
    assert [restaurant["id"] for restaurant in first_page.json()] == ["R001", "R002"]
    assert [restaurant["id"] for restaurant in second_page.json()] == ["R003"]


@pytest.mark.parametrize(
    "params",
    [
        {"skip": -1}, {"limit": 0}, {"limit": 101}, {"min_rating": -0.1},
        {"min_rating": 5.1}, {"city": " "}, {"cuisine": " "},
    ],
)
def test_invalid_query_parameters_return_422(restaurant_api, params: dict[str, object]) -> None:
    client, _, headers = restaurant_api
    response = client.get("/api/restaurants", params=params, headers=headers)
    assert response.status_code == 422


def test_empty_results_return_empty_list(restaurant_api) -> None:
    client, _, headers = restaurant_api
    response = client.get("/api/restaurants", params={"city": "Nowhere"}, headers=headers)
    assert response.status_code == 200
    assert response.json() == []


def test_invalid_bearer_token_is_rejected(restaurant_api) -> None:
    client, _, _ = restaurant_api
    response = client.get(
        "/api/restaurants", headers={"Authorization": "Bearer invalid-token"}
    )
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_menu_requires_authentication(restaurant_api) -> None:
    client, _, _ = restaurant_api
    response = client.get("/api/restaurants/R001/menu")
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_menu_returns_restaurant_details_and_dishes(restaurant_api) -> None:
    client, _, headers = restaurant_api
    response = client.get("/api/restaurants/R001/menu", headers=headers)
    assert response.status_code == 200
    payload = response.json()
    assert payload["restaurant"]["id"] == "R001"
    assert payload["restaurant"]["name"] == "Bengaluru Veg"
    assert [dish["id"] for dish in payload["dishes"]] == ["D0001", "D0004", "D0005", "D0006"]


def test_menu_filters_can_be_combined(restaurant_api) -> None:
    client, _, headers = restaurant_api
    response = client.get(
        "/api/restaurants/R001/menu",
        params={
            "veg_type": "veg", "jain_friendly": "true", "max_price": 200,
            "max_spice_level": 2,
        },
        headers=headers,
    )
    assert response.status_code == 200
    assert [dish["id"] for dish in response.json()["dishes"]] == ["D0001"]


def test_menu_individual_filters_and_empty_results(restaurant_api) -> None:
    client, _, headers = restaurant_api
    non_jain = client.get(
        "/api/restaurants/R001/menu", params={"jain_friendly": False}, headers=headers
    )
    cheap = client.get(
        "/api/restaurants/R001/menu", params={"max_price": 110}, headers=headers
    )
    no_matches = client.get(
        "/api/restaurants/R001/menu", params={"veg_type": "nonveg", "max_spice_level": 2},
        headers=headers,
    )
    assert [dish["id"] for dish in non_jain.json()["dishes"]] == ["D0004", "D0006"]
    assert [dish["id"] for dish in cheap.json()["dishes"]] == ["D0005"]
    assert no_matches.json()["dishes"] == []


def test_menu_pagination_is_stable(restaurant_api) -> None:
    client, _, headers = restaurant_api
    first_page = client.get(
        "/api/restaurants/R001/menu", params={"skip": 0, "limit": 2}, headers=headers
    )
    second_page = client.get(
        "/api/restaurants/R001/menu", params={"skip": 2, "limit": 2}, headers=headers
    )
    assert [dish["id"] for dish in first_page.json()["dishes"]] == ["D0001", "D0004"]
    assert [dish["id"] for dish in second_page.json()["dishes"]] == ["D0005", "D0006"]


@pytest.mark.parametrize(
    "params",
    [
        {"veg_type": "pescatarian"}, {"jain_friendly": "sometimes"},
        {"max_price": -1}, {"max_spice_level": -1}, {"max_spice_level": 6},
        {"skip": -1}, {"limit": 0}, {"limit": 101},
    ],
)
def test_menu_invalid_query_parameters_return_422(restaurant_api, params: dict[str, object]) -> None:
    client, _, headers = restaurant_api
    response = client.get("/api/restaurants/R001/menu", params=params, headers=headers)
    assert response.status_code == 422


def test_menu_returns_404_for_missing_restaurant(restaurant_api) -> None:
    client, _, headers = restaurant_api
    response = client.get("/api/restaurants/R999/menu", headers=headers)
    assert response.status_code == 404
    assert response.json()["detail"] == "Restaurant not found"


def test_menu_rejects_malformed_restaurant_id(restaurant_api) -> None:
    client, _, headers = restaurant_api
    response = client.get("/api/restaurants/bad/menu", headers=headers)
    assert response.status_code == 422
