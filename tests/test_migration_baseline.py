"""SQLite regression coverage for the historical Alembic installation path."""

from pathlib import Path
from uuid import uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
import pytest

from backend.app.database import create_database_engine, create_session_factory
from backend.app.models import Base, Restaurant, User


FOUNDATIONAL_TABLES = {
    "users",
    "dietary_profiles",
    "restaurants",
    "dishes",
    "carts",
    "cart_items",
    "orders",
    "order_items",
    "order_confirmations",
}


def _alembic_config(database_path: Path, monkeypatch) -> tuple[Config, str]:
    database_url = f"sqlite+pysqlite:///{database_path.resolve().as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    project_root = Path(__file__).resolve().parents[1]
    config = Config(str(project_root / "alembic.ini"))
    config.set_main_option("sqlalchemy.url", database_url)
    return config, database_url


def _create_baseline_engine(tmp_path, monkeypatch, name: str):
    database_path = (tmp_path / name).resolve()
    config, database_url = _alembic_config(database_path, monkeypatch)
    engine = create_database_engine(database_url)
    command.upgrade(config, "20261224_00")
    return engine


def _seed_valid_baseline_rows(connection) -> tuple[str, str]:
    user_id = uuid4().hex
    cart_id = uuid4().hex
    connection.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": user_id})
    connection.execute(text(
        "INSERT INTO restaurants "
        "(id, name, city, cuisine, description, lat, lng, rating, open_hours, is_open, price_band) "
        "VALUES ('R001', 'Test Kitchen', 'Pune', 'Indian', 'Valid row', "
        "18.5204, 73.8567, 4.0, '10-22', true, 2)"
    ))
    connection.execute(text(
        "INSERT INTO dishes "
        "(id, restaurant_id, name, veg_type, jain_friendly, spice_level, allergens, price, prep_minutes, rating) "
        "VALUES ('D0001', 'R001', 'Test Dish', 'veg', false, 1, '[]', 100.00, 10, 4.0)"
    ))
    connection.execute(text(
        "INSERT INTO carts (id, user_id, restaurant_id) "
        "VALUES (:cart_id, :user_id, 'R001')"
    ), {"cart_id": cart_id, "user_id": user_id})
    connection.execute(text(
        "INSERT INTO cart_items (id, cart_id, dish_id, quantity, unit_price) "
        "VALUES (:id, :cart_id, 'D0001', 1, 100.00)"
    ), {"id": uuid4().hex, "cart_id": cart_id})
    return user_id, cart_id


def test_empty_sqlite_database_upgrades_to_head_with_historical_schema(
    tmp_path, monkeypatch
) -> None:
    database_path = (tmp_path / "fresh-baseline.sqlite").resolve()
    config, database_url = _alembic_config(database_path, monkeypatch)
    engine = create_database_engine(database_url)
    try:
        command.upgrade(config, "head")
        inspector = inspect(engine)
        names = set(inspector.get_table_names())
        assert FOUNDATIONAL_TABLES <= names
        assert {
            "conversation_sessions",
            "conversation_turns",
            "conversation_session_turn_claims",
            "conversation_turn_reconciliation_audits",
            "conversation_execution_fences",
            "demo_auth_rate_limits",
            "alembic_version",
        } <= names

        assert {column["name"] for column in inspector.get_columns("users")} == {
            "id", "is_active", "created_at", "updated_at"
        }
        assert {column["name"] for column in inspector.get_columns("orders")} == {
            "id", "user_id", "restaurant_id", "status", "delivery_address_snapshot",
            "subtotal", "delivery_fee", "tax", "total", "currency", "created_at", "updated_at",
            "confirmation_id",
        }
        order_status = next(
            column for column in inspector.get_columns("orders") if column["name"] == "status"
        )
        assert "PLACED" in order_status["default"]
        assert "draft" not in order_status["default"]

        checks = {item["name"]: item["sqltext"] for item in inspector.get_check_constraints("orders")}
        assert "ck_orders_status_allowed" in checks
        assert "CANCELLED" in checks["ck_orders_status_allowed"]
        assert "draft" not in checks["ck_orders_status_allowed"]
        assert {
            "ck_dietary_profiles_diet_allowed",
            "ck_dietary_profiles_budget_nonnegative",
        } <= {item["name"] for item in inspector.get_check_constraints("dietary_profiles")}
        assert {
            "ck_restaurants_latitude_range",
            "ck_restaurants_longitude_range",
            "ck_restaurants_rating_range",
            "ck_restaurants_price_band_range",
        } <= {item["name"] for item in inspector.get_check_constraints("restaurants")}

        expected_indexes = {
            "restaurants": {"ix_restaurants_city_is_open"},
            "dishes": {"ix_dishes_restaurant_id"},
            "carts": {"ix_carts_user_id_status"},
            "cart_items": {"ix_cart_items_dish_id"},
            "orders": {"ix_orders_user_id_created_at"},
            "order_items": {"ix_order_items_order_id", "ix_order_items_dish_id"},
            "order_confirmations": {
                "ix_order_confirmations_expires_at", "ix_order_confirmations_user_cart"
            },
        }
        for table, indexes in expected_indexes.items():
            assert indexes <= {item["name"] for item in inspector.get_indexes(table)}
        assert "uq_carts_id_user_id" in {
            item["name"] for item in inspector.get_unique_constraints("carts")
        }
        assert "uq_cart_items_cart_id_dish_id" in {
            item["name"] for item in inspector.get_unique_constraints("cart_items")
        }
        assert "uq_orders_confirmation_id" in {
            item["name"] for item in inspector.get_unique_constraints("orders")
        }
        assert "uq_conversation_sessions_pending_order_confirmation_id" in {
            item["name"] for item in inspector.get_unique_constraints("conversation_sessions")
        }
        assert {item["name"] for item in inspector.get_foreign_keys("orders")} >= {
            "fk_orders_confirmation_id_order_confirmations"
        }
        assert {item["name"] for item in inspector.get_foreign_keys("conversation_sessions")} >= {
            "fk_conversation_sessions_pending_order_confirmation"
        }

        fks = {
            table: {item["name"]: item for item in inspector.get_foreign_keys(table)}
            for table in ("dietary_profiles", "dishes", "carts", "cart_items", "orders",
                          "order_items", "order_confirmations")
        }
        assert fks["dietary_profiles"]["fk_dietary_profiles_user_id_users"]["options"]["ondelete"] == "CASCADE"
        assert fks["dishes"]["fk_dishes_restaurant_id_restaurants"]["options"]["ondelete"] == "RESTRICT"
        assert fks["cart_items"]["fk_cart_items_cart_id_carts"]["options"]["ondelete"] == "CASCADE"
        assert fks["cart_items"]["fk_cart_items_dish_id_dishes"]["options"]["ondelete"] == "RESTRICT"
        assert fks["order_confirmations"]["fk_order_confirmations_cart_user"]["constrained_columns"] == ["cart_id", "user_id"]

        with engine.connect() as connection:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "20261226_11"
            assert connection.execute(text("PRAGMA integrity_check")).scalar_one() == "ok"
            assert connection.execute(text("PRAGMA foreign_key_check")).all() == []
            triggers = set(connection.execute(text(
                "SELECT name FROM sqlite_master WHERE type='trigger'"
            )).scalars())
            assert {
                "trg_turn_reconciliation_audit_no_update",
                "trg_turn_reconciliation_audit_no_delete",
            } <= triggers

        with engine.connect() as connection:
            before_counts = {
                table: connection.execute(text(f'SELECT count(*) FROM "{table}"')).scalar_one()
                for table in names
            }
        command.upgrade(config, "head")
        with engine.connect() as connection:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "20261226_11"
            assert {
                table: connection.execute(text(f'SELECT count(*) FROM "{table}"')).scalar_one()
                for table in names
            } == before_counts
    finally:
        engine.dispose()


def test_baseline_revision_matches_original_phase_2_schema(tmp_path, monkeypatch) -> None:
    database_path = (tmp_path / "pre-order-lifecycle.sqlite").resolve()
    config, database_url = _alembic_config(database_path, monkeypatch)
    engine = create_database_engine(database_url)
    try:
        command.upgrade(config, "20261224_00")
        inspector = inspect(engine)
        assert set(inspector.get_table_names()) == FOUNDATIONAL_TABLES | {"alembic_version"}
        expected_columns = {
            "users": {"id", "is_active", "created_at", "updated_at"},
            "dietary_profiles": {"user_id", "diet", "allergens", "city", "budget", "created_at", "updated_at"},
            "restaurants": {"id", "name", "city", "cuisine", "description", "lat", "lng", "rating", "open_hours", "is_open", "price_band"},
            "dishes": {"id", "restaurant_id", "name", "veg_type", "jain_friendly", "spice_level", "allergens", "price", "prep_minutes", "rating"},
            "carts": {"id", "user_id", "restaurant_id", "status", "version", "created_at", "updated_at"},
            "cart_items": {"id", "cart_id", "dish_id", "quantity", "unit_price"},
            "orders": {"id", "user_id", "restaurant_id", "status", "delivery_address_snapshot", "subtotal", "delivery_fee", "tax", "total", "currency", "created_at", "updated_at"},
            "order_items": {"id", "order_id", "dish_id", "quantity", "unit_price", "dish_name_snapshot"},
            "order_confirmations": {"id", "user_id", "cart_id", "cart_version_snapshot", "cart_snapshot", "cart_snapshot_hash", "expires_at", "consumed_at", "created_at"},
        }
        for table, columns in expected_columns.items():
            assert {item["name"] for item in inspector.get_columns(table)} == columns

        order_columns = {item["name"]: item for item in inspector.get_columns("orders")}
        assert order_columns["status"]["default"] == "'draft'"
        assert order_columns["currency"]["default"] == "'INR'"
        assert order_columns["subtotal"]["default"] is None
        user_columns = {item["name"]: item for item in inspector.get_columns("users")}
        assert user_columns["is_active"]["default"] in {"true", "(true)"}
        cart_columns = {item["name"]: item for item in inspector.get_columns("carts")}
        assert cart_columns["status"]["default"] == "'active'"
        assert cart_columns["version"]["default"] == "'1'"

        expected_checks = {
            "dietary_profiles": {"ck_dietary_profiles_diet_allowed", "ck_dietary_profiles_budget_nonnegative"},
            "restaurants": {"ck_restaurants_latitude_range", "ck_restaurants_longitude_range", "ck_restaurants_rating_range", "ck_restaurants_price_band_range"},
            "dishes": {"ck_dishes_veg_type_allowed", "ck_dishes_spice_level_range", "ck_dishes_price_nonnegative", "ck_dishes_prep_minutes_positive", "ck_dishes_rating_range"},
            "carts": {"ck_carts_version_positive", "ck_carts_status_allowed"},
            "cart_items": {"ck_cart_items_quantity_positive", "ck_cart_items_unit_price_nonnegative"},
            "orders": {"ck_orders_status_allowed", "ck_orders_subtotal_nonnegative", "ck_orders_delivery_fee_nonnegative", "ck_orders_tax_nonnegative", "ck_orders_total_nonnegative", "ck_orders_currency_inr"},
            "order_items": {"ck_order_items_quantity_positive", "ck_order_items_unit_price_nonnegative"},
            "order_confirmations": {"ck_order_confirmations_cart_version_positive"},
        }
        for table, constraint_names in expected_checks.items():
            assert constraint_names == {item["name"] for item in inspector.get_check_constraints(table)}
        assert "draft" in next(
            item["sqltext"] for item in inspector.get_check_constraints("orders")
            if item["name"] == "ck_orders_status_allowed"
        )

        expected_indexes = {
            "restaurants": {"ix_restaurants_city_is_open"},
            "dishes": {"ix_dishes_restaurant_id"},
            "carts": {"ix_carts_user_id_status"},
            "cart_items": {"ix_cart_items_dish_id"},
            "orders": {"ix_orders_user_id_created_at"},
            "order_items": {"ix_order_items_order_id", "ix_order_items_dish_id"},
            "order_confirmations": {"ix_order_confirmations_expires_at", "ix_order_confirmations_user_cart"},
        }
        for table, indexes in expected_indexes.items():
            assert indexes == {item["name"] for item in inspector.get_indexes(table)}
        assert {item["name"] for item in inspector.get_unique_constraints("carts")} == {"uq_carts_id_user_id"}
        assert {item["name"] for item in inspector.get_unique_constraints("cart_items")} == {"uq_cart_items_cart_id_dish_id"}

        expected_fks = {
            "dietary_profiles": {"fk_dietary_profiles_user_id_users": ("user_id", "users", "id", "CASCADE")},
            "dishes": {"fk_dishes_restaurant_id_restaurants": ("restaurant_id", "restaurants", "id", "RESTRICT")},
            "carts": {"fk_carts_user_id_users": ("user_id", "users", "id", "RESTRICT"), "fk_carts_restaurant_id_restaurants": ("restaurant_id", "restaurants", "id", "RESTRICT")},
            "cart_items": {"fk_cart_items_cart_id_carts": ("cart_id", "carts", "id", "CASCADE"), "fk_cart_items_dish_id_dishes": ("dish_id", "dishes", "id", "RESTRICT")},
            "orders": {"fk_orders_user_id_users": ("user_id", "users", "id", "RESTRICT"), "fk_orders_restaurant_id_restaurants": ("restaurant_id", "restaurants", "id", "RESTRICT")},
            "order_items": {"fk_order_items_order_id_orders": ("order_id", "orders", "id", "RESTRICT"), "fk_order_items_dish_id_dishes": ("dish_id", "dishes", "id", "RESTRICT")},
            "order_confirmations": {"fk_order_confirmations_user_id_users": ("user_id", "users", "id", "RESTRICT")},
        }
        for table, relations in expected_fks.items():
            actual = {item["name"]: item for item in inspector.get_foreign_keys(table)}
            for name, (column, referred_table, referred_column, ondelete) in relations.items():
                fk = actual[name]
                assert fk["constrained_columns"] == [column]
                assert fk["referred_table"] == referred_table
                assert fk["referred_columns"] == [referred_column]
                assert fk["options"]["ondelete"] == ondelete
        confirmation_cart_fk = next(
            item for item in inspector.get_foreign_keys("order_confirmations")
            if item["name"] == "fk_order_confirmations_cart_user"
        )
        assert confirmation_cart_fk["constrained_columns"] == ["cart_id", "user_id"]
        assert confirmation_cart_fk["referred_table"] == "carts"
        assert confirmation_cart_fk["referred_columns"] == ["id", "user_id"]
        assert confirmation_cart_fk["options"]["ondelete"] == "RESTRICT"
    finally:
        engine.dispose()


def test_baseline_database_rejects_invalid_check_values(tmp_path, monkeypatch) -> None:
    engine = _create_baseline_engine(tmp_path, monkeypatch, "baseline-checks.sqlite")
    try:
        with engine.connect() as connection:
            connection.exec_driver_sql("PRAGMA foreign_keys=ON")
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
        with engine.begin() as connection:
            _user_id, cart_id = _seed_valid_baseline_rows(connection)
            assert connection.execute(text("SELECT count(*) FROM cart_items WHERE cart_id=:id"), {"id": cart_id}).scalar_one() == 1

        with pytest.raises(IntegrityError, match="ck_restaurants_latitude_range"):
            with engine.begin() as connection:
                connection.execute(text(
                    "INSERT INTO restaurants "
                    "(id, name, city, cuisine, description, lat, lng, rating, open_hours, is_open, price_band) "
                    "VALUES ('R002', 'Bad Latitude', 'Pune', 'Indian', 'Invalid row', "
                    "-91, 73.0, 4.0, '10-22', true, 2)"
                ))

        with pytest.raises(IntegrityError, match="ck_dishes_price_nonnegative"):
            with engine.begin() as connection:
                connection.execute(text(
                    "INSERT INTO dishes "
                    "(id, restaurant_id, name, veg_type, jain_friendly, spice_level, allergens, price, prep_minutes, rating) "
                    "VALUES ('D0002', 'R001', 'Bad Price', 'veg', false, 1, '[]', -1, 10, 4.0)"
                ))

        with pytest.raises(IntegrityError, match="ck_cart_items_quantity_positive"):
            with engine.begin() as connection:
                connection.execute(text(
                    "INSERT INTO cart_items (id, cart_id, dish_id, quantity, unit_price) "
                    "VALUES (:id, :cart_id, 'D0001', 0, 100.00)"
                ), {"id": uuid4().hex, "cart_id": cart_id})

        with pytest.raises(IntegrityError, match="ck_carts_status_allowed"):
            with engine.begin() as connection:
                connection.execute(text(
                    "INSERT INTO carts (id, user_id, restaurant_id, status) "
                    "VALUES (:id, :user_id, 'R001', 'invalid')"
                ), {"id": uuid4().hex, "user_id": _user_id})
    finally:
        engine.dispose()


def test_baseline_database_rejects_foreign_key_violations(tmp_path, monkeypatch) -> None:
    engine = _create_baseline_engine(tmp_path, monkeypatch, "baseline-foreign-keys.sqlite")
    try:
        with engine.connect() as connection:
            connection.exec_driver_sql("PRAGMA foreign_keys=ON")
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
        with engine.begin() as connection:
            user_id, cart_id = _seed_valid_baseline_rows(connection)
            assert connection.execute(text("SELECT count(*) FROM users WHERE id=:id"), {"id": user_id}).scalar_one() == 1

        with pytest.raises(IntegrityError, match="FOREIGN KEY constraint failed"):
            with engine.begin() as connection:
                connection.execute(text(
                    "INSERT INTO dishes "
                    "(id, restaurant_id, name, veg_type, jain_friendly, spice_level, allergens, price, prep_minutes, rating) "
                    "VALUES ('D0002', 'R999', 'Bad Parent', 'veg', false, 1, '[]', 100.00, 10, 4.0)"
                ))

        with pytest.raises(IntegrityError, match="FOREIGN KEY constraint failed"):
            with engine.begin() as connection:
                connection.execute(text(
                    "INSERT INTO dietary_profiles (user_id, diet, allergens) "
                    "VALUES (:id, 'veg', '[]')"
                ), {"id": uuid4().hex})
        with engine.connect() as connection:
            assert connection.execute(text("SELECT count(*) FROM cart_items WHERE cart_id=:id"), {"id": cart_id}).scalar_one() == 1
    finally:
        engine.dispose()


def test_existing_revision_08_database_is_not_rebaselined(tmp_path, monkeypatch) -> None:
    database_path = (tmp_path / "existing-revision-08.sqlite").resolve()
    config, database_url = _alembic_config(database_path, monkeypatch)
    engine = create_database_engine(database_url)
    try:
        # This models an existing installation whose schema and alembic_version
        # already predate the newly added historical baseline.
        command.upgrade(config, "20261225_08")
        factory = create_session_factory(engine)
        with factory.begin() as db:
            db.add_all([
                User(),
                Restaurant(
                    id="R001", name="Existing", city="Pune", cuisine="Indian",
                    description="Existing row", lat="18.520400", lng="73.856700",
                    rating="4.0", open_hours="10-22", is_open=True, price_band=2,
                ),
            ])
        command.stamp(config, "20261225_08")
        with engine.connect() as connection:
            before = {
                "users": connection.execute(text("SELECT count(*) FROM users")).scalar_one(),
                "restaurants": connection.execute(text("SELECT count(*) FROM restaurants")).scalar_one(),
                "version": connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one(),
            }

        command.upgrade(config, "head")
        with engine.connect() as connection:
            after = {
                "users": connection.execute(text("SELECT count(*) FROM users")).scalar_one(),
                "restaurants": connection.execute(text("SELECT count(*) FROM restaurants")).scalar_one(),
                "version": connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one(),
            }
            assert after["users"] == before["users"]
            assert after["restaurants"] == before["restaurants"]
            assert after["version"] == "20261226_11"
            assert connection.execute(text("PRAGMA integrity_check")).scalar_one() == "ok"
            assert connection.execute(text("PRAGMA foreign_key_check")).all() == []
    finally:
        engine.dispose()


def test_empty_baseline_can_downgrade_and_reupgrade(tmp_path, monkeypatch) -> None:
    database_path = (tmp_path / "baseline-downgrade.sqlite").resolve()
    config, database_url = _alembic_config(database_path, monkeypatch)
    engine = create_database_engine(database_url)
    try:
        command.upgrade(config, "head")
        command.downgrade(config, "base")
        assert not (set(inspect(engine).get_table_names()) & FOUNDATIONAL_TABLES)
        command.upgrade(config, "head")
        with engine.connect() as connection:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "20261226_11"
            assert connection.execute(text("PRAGMA integrity_check")).scalar_one() == "ok"
            assert connection.execute(text("PRAGMA foreign_key_check")).all() == []
    finally:
        engine.dispose()


def test_profile_delivery_location_revision_validates_pair_and_range(tmp_path, monkeypatch) -> None:
    database_path = (tmp_path / "profile-location.sqlite").resolve()
    config, database_url = _alembic_config(database_path, monkeypatch)
    engine = create_database_engine(database_url)
    try:
        command.upgrade(config, "20261225_08")
        assert "delivery_latitude" not in {column["name"] for column in inspect(engine).get_columns("dietary_profiles")}
        command.upgrade(config, "head")
        columns = {column["name"]: column for column in inspect(engine).get_columns("dietary_profiles")}
        assert columns["delivery_latitude"]["nullable"] is True
        assert columns["delivery_longitude"]["nullable"] is True
        assert {
            item["name"] for item in inspect(engine).get_check_constraints("dietary_profiles")
        } >= {
            "ck_dietary_profiles_delivery_location_pair",
            "ck_dietary_profiles_delivery_latitude_range",
            "ck_dietary_profiles_delivery_longitude_range",
        }
        with engine.begin() as connection:
            valid_user = str(uuid4())
            connection.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": valid_user})
            connection.execute(text(
                "INSERT INTO dietary_profiles (user_id, diet, allergens, city, delivery_latitude, delivery_longitude) "
                "VALUES (:id, 'veg', '[]', 'Pune', 18.5204, 73.8567)"
            ), {"id": valid_user})

        for latitude, longitude in ((18.5, None), (91, 73.8), (18.5, 181)):
            with pytest.raises(IntegrityError):
                with engine.begin() as connection:
                    user_id = str(uuid4())
                    connection.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": user_id})
                    connection.execute(text(
                        "INSERT INTO dietary_profiles (user_id, diet, allergens, city, delivery_latitude, delivery_longitude) "
                        "VALUES (:id, 'veg', '[]', 'Pune', :latitude, :longitude)"
                    ), {"id": user_id, "latitude": latitude, "longitude": longitude})
    finally:
        engine.dispose()


def test_profile_delivery_location_upgrade_preserves_revision_08_profiles(tmp_path, monkeypatch) -> None:
    database_path = (tmp_path / "profile-preserve.sqlite").resolve()
    config, database_url = _alembic_config(database_path, monkeypatch)
    engine = create_database_engine(database_url)
    user_id = str(uuid4())
    try:
        command.upgrade(config, "20261225_08")
        with engine.begin() as connection:
            connection.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": user_id})
            connection.execute(text(
                "INSERT INTO dietary_profiles (user_id, diet, allergens, city, budget) "
                "VALUES (:id, 'veg', '[\"sesame\"]', 'Pune', 500.00)"
            ), {"id": user_id})
        before = None
        with engine.connect() as connection:
            before = connection.execute(text(
                "SELECT user_id, diet, allergens, city, budget FROM dietary_profiles WHERE user_id = :id"
            ), {"id": user_id}).one()

        command.upgrade(config, "head")
        with engine.connect() as connection:
            after = connection.execute(text(
                "SELECT user_id, diet, allergens, city, budget, delivery_latitude, delivery_longitude "
                "FROM dietary_profiles WHERE user_id = :id"
            ), {"id": user_id}).one()
            assert tuple(after[:5]) == tuple(before)
            assert after.delivery_latitude is None and after.delivery_longitude is None
            assert connection.execute(text("SELECT count(*) FROM users WHERE id = :id"), {"id": user_id}).scalar_one() == 1
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "20261226_11"
            assert connection.execute(text("PRAGMA integrity_check")).scalar_one() == "ok"
            assert connection.execute(text("PRAGMA foreign_key_check")).all() == []
    finally:
        engine.dispose()


def test_revision_08_upgrade_preserves_profiles_and_adds_chat_placement_links(tmp_path, monkeypatch) -> None:
    database_path = (tmp_path / "revision-08-placement-upgrade.sqlite").resolve()
    config, database_url = _alembic_config(database_path, monkeypatch)
    engine = create_database_engine(database_url)
    user_id = str(uuid4())
    try:
        command.upgrade(config, "20261225_08")
        with engine.begin() as connection:
            connection.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": user_id})
            connection.execute(text(
                "INSERT INTO dietary_profiles (user_id, diet, allergens, city, budget) "
                "VALUES (:id, 'veg', :allergens, 'Pune', 650.00)"
            ), {"id": user_id, "allergens": '["sesame"]'})
        with engine.connect() as connection:
            profile_before = connection.execute(text(
                "SELECT user_id, diet, allergens, city, budget FROM dietary_profiles WHERE user_id=:id"
            ), {"id": user_id}).one()

        command.upgrade(config, "head")
        inspector = inspect(engine)
        session_columns = {item["name"]: item for item in inspector.get_columns("conversation_sessions")}
        order_columns = {item["name"]: item for item in inspector.get_columns("orders")}
        assert session_columns["pending_order_confirmation_id"]["nullable"] is True
        assert session_columns["pending_order_high_value_ack"]["nullable"] is False
        assert session_columns["pending_order_high_value_ack"]["default"] in {"false", "(false)", "0"}
        assert order_columns["confirmation_id"]["nullable"] is True
        with engine.connect() as connection:
            profile_after = connection.execute(text(
                "SELECT user_id, diet, allergens, city, budget, delivery_latitude, delivery_longitude "
                "FROM dietary_profiles WHERE user_id=:id"
            ), {"id": user_id}).one()
            assert tuple(profile_after[:5]) == tuple(profile_before)
            assert profile_after.delivery_latitude is None
            assert profile_after.delivery_longitude is None
            assert connection.scalar(text("SELECT version_num FROM alembic_version")) == "20261226_11"
            assert connection.scalar(text("PRAGMA integrity_check")) == "ok"
            assert connection.execute(text("PRAGMA foreign_key_check")).all() == []
    finally:
        engine.dispose()


def test_demo_auth_rate_limit_revision_creates_shared_counter_schema(tmp_path, monkeypatch) -> None:
    database_path = (tmp_path / "demo-auth-rate-limit.sqlite").resolve()
    config, database_url = _alembic_config(database_path, monkeypatch)
    engine = create_database_engine(database_url)
    try:
        command.upgrade(config, "head")
        inspector = inspect(engine)
        columns = {item["name"]: item for item in inspector.get_columns("demo_auth_rate_limits")}
        assert set(columns) == {"bucket_key", "window_started_at", "failed_attempts"}
        assert columns["bucket_key"]["nullable"] is False
        assert columns["window_started_at"]["nullable"] is False
        assert columns["failed_attempts"]["nullable"] is False
        assert {item["name"] for item in inspector.get_check_constraints("demo_auth_rate_limits")} == {
            "ck_demo_auth_rate_limits_failed_attempts_nonnegative"
        }
        with engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO demo_auth_rate_limits (bucket_key, window_started_at, failed_attempts) "
                "VALUES (:key, CURRENT_TIMESTAMP, 0)"
            ), {"key": "a" * 64})
        with pytest.raises(IntegrityError):
            with engine.begin() as connection:
                connection.execute(text(
                    "INSERT INTO demo_auth_rate_limits (bucket_key, window_started_at, failed_attempts) "
                    "VALUES (:key, CURRENT_TIMESTAMP, -1)"
                ), {"key": "b" * 64})
    finally:
        engine.dispose()


def test_revision_10_downgrade_refuses_to_drop_live_recovery_links(tmp_path, monkeypatch) -> None:
    database_path = (tmp_path / "placement-downgrade-guard.sqlite").resolve()
    config, database_url = _alembic_config(database_path, monkeypatch)
    engine = create_database_engine(database_url)
    user_id, confirmation_id, session_id = uuid4(), uuid4(), uuid4()
    try:
        command.upgrade(config, "head")
        with engine.begin() as connection:
            connection.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": user_id.hex})
            connection.execute(text(
                "INSERT INTO restaurants "
                "(id, name, city, cuisine, description, lat, lng, rating, open_hours, is_open, price_band) "
                "VALUES ('R001', 'Test Kitchen', 'Pune', 'Indian', 'Test', 18.5, 73.8, 4.0, '10-22', true, 2)"
            ))
            cart_id = uuid4().hex
            connection.execute(text(
                "INSERT INTO carts (id, user_id, restaurant_id) VALUES (:id, :user_id, 'R001')"
            ), {"id": cart_id, "user_id": user_id.hex})
            connection.execute(text(
                "INSERT INTO order_confirmations "
                "(id, user_id, cart_id, cart_version_snapshot, cart_snapshot, cart_snapshot_hash, expires_at) "
                "VALUES (:id, :user_id, :cart_id, 1, '{}', :snapshot_hash, CURRENT_TIMESTAMP)"
            ), {
                "id": confirmation_id.hex,
                "user_id": user_id.hex,
                "cart_id": cart_id,
                "snapshot_hash": "a" * 64,
            })
            connection.execute(text(
                "INSERT INTO conversation_sessions (id, user_id, conversation_state, pending_order_confirmation_id) "
                "VALUES (:id, :user_id, '{}', :confirmation_id)"
            ), {"id": session_id.hex, "user_id": user_id.hex, "confirmation_id": confirmation_id.hex})
        with pytest.raises(RuntimeError, match="recovery links are in use"):
            command.downgrade(config, "20261226_09")
        with engine.connect() as connection:
            assert connection.scalar(text("SELECT version_num FROM alembic_version")) == "20261226_10"
            assert "pending_order_confirmation_id" in {
                item["name"] for item in inspect(engine).get_columns("conversation_sessions")
            }
            assert connection.scalar(text("SELECT count(*) FROM conversation_sessions WHERE id=:id"),
                                     {"id": session_id.hex}) == 1
    finally:
        engine.dispose()
