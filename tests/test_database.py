"""SQLite-backed tests for the database foundation."""

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError

from backend.app.database import create_database_engine, create_session_factory, initialize_database
from backend.app.models import (
    Base,
    Cart,
    CartItem,
    DietaryProfile,
    Dish,
    Order,
    OrderConfirmation,
    OrderItem,
    Restaurant,
    User,
)
from backend.app.schemas import CartRead, DietaryProfileRead, OrderRead
from backend.app.services.order_confirmations import (
    cart_snapshot_hash,
    consume_confirmation,
    issue_confirmation,
)
from backend.scripts.import_dataset import import_catalog

@pytest.fixture
def db_session():
    engine = create_database_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)
    with factory() as session:
        yield session
        session.rollback()
    Base.metadata.drop_all(engine)
    engine.dispose()


def _catalog(session) -> tuple[Restaurant, Restaurant, Dish, Dish]:
    first = Restaurant(
        id="R001", name="Test Kitchen", city="Bengaluru", cuisine="South Indian",
        description="Test restaurant", lat=Decimal("13.042210"), lng=Decimal("77.613550"),
        rating=Decimal("4.7"), open_hours="10:00-23:00", is_open=True, price_band=2,
    )
    second = Restaurant(
        id="R002", name="Other Kitchen", city="Mumbai", cuisine="North Indian",
        description="Another test restaurant", lat=Decimal("19.115350"), lng=Decimal("72.946400"),
        rating=Decimal("4.2"), open_hours="10:00-23:00", is_open=True, price_band=2,
    )
    first_dish = Dish(
        id="D0001", restaurant=first, name="Dosa", veg_type="veg", jain_friendly=False,
        spice_level=0, allergens=[], price=Decimal("343.00"), prep_minutes=10,
        rating=Decimal("4.1"),
    )
    other_dish = Dish(
        id="D0002", restaurant=second, name="Dosa", veg_type="veg", jain_friendly=True,
        spice_level=2, allergens=["dairy"], price=Decimal("280.00"), prep_minutes=15,
        rating=Decimal("4.0"),
    )
    session.add_all([first, second, first_dish, other_dish])
    session.flush()
    return first, second, first_dish, other_dish


def test_database_initialization_and_model_tables(db_session) -> None:
    table_names = set(inspect(db_session.get_bind()).get_table_names())
    assert {
        "users", "dietary_profiles", "restaurants", "dishes", "carts", "cart_items",
        "orders", "order_items", "order_confirmations",
    } <= table_names


def test_fresh_local_database_initialization_creates_tables_without_losing_data(tmp_path) -> None:
    database_path = tmp_path / "fresh-local.sqlite3"
    engine = create_database_engine(f"sqlite:///{database_path.as_posix()}")
    try:
        initialized = initialize_database(engine)
        table_names = set(inspect(engine).get_table_names())
        assert {"users", "dietary_profiles"} <= table_names
        assert {
            "users", "dietary_profiles", "restaurants", "dishes", "carts", "cart_items",
            "orders", "order_items", "order_confirmations",
        } <= set(initialized)

        factory = create_session_factory(engine)
        with factory.begin() as session:
            session.add(User())
        initialize_database(engine)
        with factory() as session:
            assert session.scalar(select(User.id)) is not None
    finally:
        engine.dispose()


def test_user_profile_cart_and_order_relationships(db_session) -> None:
    restaurant, _, dish, _ = _catalog(db_session)
    user = User()
    user.dietary_profile = DietaryProfile(
        diet="eggetarian", allergens=["peanut"], city="Bengaluru", budget=Decimal("500.00")
    )
    cart = Cart(restaurant=restaurant)
    cart.items.append(CartItem(dish=dish, quantity=2, unit_price=Decimal("343.00")))
    order = Order(
        restaurant=restaurant, status="PLACED", subtotal=Decimal("686.00"),
        delivery_fee=Decimal("0.00"), tax=Decimal("0.00"), total=Decimal("686.00"),
        items=[OrderItem(dish=dish, quantity=2, unit_price=Decimal("343.00"), dish_name_snapshot="Dosa")],
    )
    user.carts.append(cart)
    user.orders.append(order)
    db_session.add(user)
    db_session.flush()

    assert user.dietary_profile.user is user
    assert cart.user is user and cart.items[0].cart is cart
    assert cart.items[0].dish.restaurant is restaurant
    assert order.user is user and order.items[0].order is order
    assert order.items[0].dish_id == "D0001"
    assert DietaryProfileRead.model_validate(user.dietary_profile).budget == Decimal("500.00")
    assert CartRead.model_validate(cart).version == 2
    assert OrderRead.model_validate(order).currency == "INR"


def test_restaurant_dish_ids_and_unknown_spice_are_preserved(db_session) -> None:
    restaurant, _, dish, _ = _catalog(db_session)
    assert restaurant.id == "R001"
    assert dish.id == "D0001"
    assert dish.restaurant_id == "R001"
    assert dish.spice_level == 0
    assert "Dosa" == db_session.scalar(select(Dish.name).where(Dish.id == "D0001"))


def test_cart_is_scoped_to_one_restaurant(db_session) -> None:
    first, _, dish, other_dish = _catalog(db_session)
    cart = Cart(user=User(), restaurant=first)
    cart.items.append(CartItem(dish=dish, quantity=1, unit_price=Decimal("343.00")))
    db_session.add(cart)
    db_session.flush()

    cart.items.append(CartItem(dish=other_dish, quantity=1, unit_price=Decimal("280.00")))
    with pytest.raises(ValueError, match="cart restaurant"):
        db_session.flush()
    db_session.rollback()


def test_foreign_key_integrity_rejects_orphan_dish(db_session) -> None:
    db_session.add(
        Dish(
            id="D9999", restaurant_id="R999", name="Orphan", veg_type="veg",
            jain_friendly=False, spice_level=0, allergens=[], price=Decimal("10.00"),
            prep_minutes=10, rating=Decimal("3.0"),
        )
    )
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()


def test_cart_item_unique_constraint_and_validators(db_session) -> None:
    restaurant, _, dish, _ = _catalog(db_session)
    cart = Cart(user=User(), restaurant=restaurant)
    cart.items.append(CartItem(dish=dish, quantity=1, unit_price=Decimal("343.00")))
    db_session.add(cart)
    db_session.flush()
    cart.items.append(CartItem(dish=dish, quantity=1, unit_price=Decimal("343.00")))
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()

    with pytest.raises(ValueError, match="quantity"):
        CartItem(quantity=0, unit_price=Decimal("1.00"))
    with pytest.raises(ValueError, match="nonnegative"):
        CartItem(quantity=1, unit_price=Decimal("-1.00"))
    with pytest.raises(ValueError, match="nonnegative"):
        DietaryProfile(diet="veg", budget=Decimal("-0.01"))
    with pytest.raises(ValueError, match="nonnegative"):
        Order(subtotal=Decimal("-1.00"))


def test_cart_version_increments_when_contents_change(db_session) -> None:
    restaurant, _, dish, _ = _catalog(db_session)
    cart = Cart(user=User(), restaurant=restaurant)
    cart.items.append(CartItem(dish=dish, quantity=1, unit_price=Decimal("343.00")))
    db_session.add(cart)
    db_session.flush()
    assert cart.version == 2

    cart.items[0].quantity = 2
    db_session.flush()
    assert cart.version == 3


def test_confirmation_ownership_version_snapshot_expiry_and_single_use(db_session) -> None:
    restaurant, _, _, _ = _catalog(db_session)
    owner = User()
    other_user = User()
    cart = Cart(user=owner, restaurant=restaurant)
    db_session.add_all([owner, other_user, cart])
    db_session.flush()
    snapshot = {"items": [{"dish_id": "D0001", "quantity": 1, "unit_price": "343.00"}]}
    digest = cart_snapshot_hash(snapshot)
    now = datetime.now(UTC)
    confirmation = issue_confirmation(
        db_session, user_id=owner.id, cart=cart, cart_snapshot=snapshot,
        expires_at=now + timedelta(minutes=5), now=now,
    )
    db_session.flush()

    assert confirmation.user_id == owner.id
    assert confirmation.cart_id == cart.id
    assert not consume_confirmation(
        db_session, confirmation_id=confirmation.id, user_id=other_user.id,
        cart_id=cart.id, current_cart_version=cart.version, current_snapshot_hash=digest, now=now,
    )
    assert not consume_confirmation(
        db_session, confirmation_id=confirmation.id, user_id=owner.id,
        cart_id=cart.id, current_cart_version=cart.version + 1,
        current_snapshot_hash=digest, now=now,
    )
    assert not consume_confirmation(
        db_session, confirmation_id=confirmation.id, user_id=owner.id,
        cart_id=cart.id, current_cart_version=cart.version,
        current_snapshot_hash=cart_snapshot_hash({"items": []}), now=now,
    )
    assert consume_confirmation(
        db_session, confirmation_id=confirmation.id, user_id=owner.id,
        cart_id=cart.id, current_cart_version=cart.version, current_snapshot_hash=digest, now=now,
    )
    db_session.flush()
    assert not consume_confirmation(
        db_session, confirmation_id=confirmation.id, user_id=owner.id,
        cart_id=cart.id, current_cart_version=cart.version, current_snapshot_hash=digest, now=now,
    )

    expired = OrderConfirmation(
        user=owner, cart=cart, cart_version_snapshot=cart.version,
        cart_snapshot=snapshot, cart_snapshot_hash=digest, expires_at=now - timedelta(seconds=1),
    )
    db_session.add(expired)
    db_session.flush()
    assert not consume_confirmation(
        db_session, confirmation_id=expired.id, user_id=owner.id, cart_id=cart.id,
        current_cart_version=cart.version, current_snapshot_hash=digest, now=now,
    )


def test_cart_mutation_invalidates_previous_confirmation(db_session) -> None:
    restaurant, _, dish, _ = _catalog(db_session)
    owner = User()
    cart = Cart(user=owner, restaurant=restaurant)
    cart.items.append(CartItem(dish=dish, quantity=1, unit_price=Decimal("343.00")))
    db_session.add(cart)
    db_session.flush()
    now = datetime.now(UTC)
    snapshot = {"items": [{"dish_id": dish.id, "quantity": 1, "unit_price": "343.00"}]}
    confirmation = issue_confirmation(
        db_session, user_id=owner.id, cart=cart, cart_snapshot=snapshot,
        expires_at=now + timedelta(minutes=5), now=now,
    )
    db_session.flush()

    cart.items[0].quantity = 2
    db_session.flush()
    changed_snapshot = {"items": [{"dish_id": dish.id, "quantity": 2, "unit_price": "343.00"}]}
    assert cart.version == confirmation.cart_version_snapshot + 1
    assert not consume_confirmation(
        db_session, confirmation_id=confirmation.id, user_id=owner.id,
        cart_id=cart.id, current_cart_version=cart.version,
        current_snapshot_hash=cart_snapshot_hash(changed_snapshot), now=now,
    )


def test_confirmation_composite_foreign_key_enforces_cart_owner(db_session) -> None:
    restaurant, _, _, _ = _catalog(db_session)
    first_user, second_user = User(), User()
    cart = Cart(user=first_user, restaurant=restaurant)
    db_session.add_all([first_user, second_user, cart])
    db_session.flush()
    db_session.add(
        OrderConfirmation(
            user=second_user, cart=cart, cart_version_snapshot=cart.version,
            cart_snapshot={}, cart_snapshot_hash=cart_snapshot_hash({}),
            expires_at=datetime.now(UTC),
        )
    )
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()


def test_dataset_import_preserves_ids_references_and_is_idempotent(db_session, tmp_path) -> None:
    dataset_dir = tmp_path / "synthetic_catalog"
    dataset_dir.mkdir()
    source_restaurants = [
        {
            "id": "R901", "name": "Fixture Kitchen", "city": "Pune",
            "cuisine": "Test cuisine", "description": "Synthetic test fixture",
            "lat": "18.5204", "lng": "73.8567", "rating": "4.2",
            "open_hours": "10:00-22:00", "is_open": True, "price_band": 2,
        },
        {
            "id": "R902", "name": "Second Fixture", "city": "Nashik",
            "cuisine": "Another test cuisine", "description": "Synthetic test fixture",
            "lat": "19.9975", "lng": "73.7898", "rating": "4.0",
            "open_hours": "11:00-21:00", "is_open": False, "price_band": 1,
        },
    ]
    source_dishes = [
        {
            "id": "D9001", "restaurant_id": "R901", "name": "Fixture Dosa",
            "veg_type": "veg", "jain_friendly": False, "spice_level": 1,
            "allergens": ["dairy"], "price": "123.45", "prep_minutes": 12,
            "rating": "4.1",
        },
        {
            "id": "D9002", "restaurant_id": "R902", "name": "Fixture Curry",
            "veg_type": "egg", "jain_friendly": True, "spice_level": 2,
            "allergens": [], "price": "210.00", "prep_minutes": 18,
            "rating": "3.9",
        },
    ]
    (dataset_dir / "restaurants.json").write_text(json.dumps(source_restaurants), encoding="utf-8")
    (dataset_dir / "dishes.json").write_text(json.dumps(source_dishes), encoding="utf-8")

    first_run = import_catalog(db_session, dataset_dir)
    db_session.commit()
    second_run = import_catalog(db_session, dataset_dir)
    db_session.commit()

    assert first_run == {
        "source_restaurants": 2, "source_dishes": 2,
        "restaurants": 2, "dishes": 2, "unresolved_dish_restaurants": 0,
    }
    assert second_run == first_run
    assert set(db_session.scalars(select(Restaurant.id))) == {row["id"] for row in source_restaurants}
    assert set(db_session.scalars(select(Dish.id))) == {row["id"] for row in source_dishes}
    assert {
        dish.id: dish.restaurant_id for dish in db_session.scalars(select(Dish))
    } == {row["id"]: row["restaurant_id"] for row in source_dishes}
    assert db_session.scalar(select(Dish.spice_level).where(Dish.id == "D9001")) == source_dishes[0]["spice_level"]


def test_checked_in_synthetic_demo_catalog_imports_idempotently(db_session) -> None:
    dataset_dir = Path(__file__).resolve().parents[1] / "backend" / "data" / "synthetic_demo_catalog"
    first = import_catalog(db_session, dataset_dir)
    db_session.commit()
    second = import_catalog(db_session, dataset_dir)
    db_session.commit()

    assert first == {
        "source_restaurants": 3, "source_dishes": 5,
        "restaurants": 3, "dishes": 5, "unresolved_dish_restaurants": 0,
    }
    assert second == first
    restaurant_ids = {row.id for row in db_session.scalars(select(Restaurant))}
    assert restaurant_ids == {"R901", "R902", "R903"}
    dishes = {row.id: row for row in db_session.scalars(select(Dish))}
    assert set(dishes) == {"D9001", "D9002", "D9003", "D9004", "D9005"}
    assert {dish.restaurant_id for dish in dishes.values()} <= restaurant_ids
    assert dishes["D9001"].veg_type == "veg" and dishes["D9001"].jain_friendly is True
    assert dishes["D9003"].allergens == ["peanut"] and dishes["D9003"].price == Decimal("680.00")
    assert db_session.scalar(select(Restaurant.is_open).where(Restaurant.id == "R902")) is False
