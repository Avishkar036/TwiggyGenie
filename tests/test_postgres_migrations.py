"""Opt-in PostgreSQL migration integration tests.

These tests use only TEST_POSTGRES_URL. The URL must target a disposable
database whose name ends in ``_test`` or ``_testing`` on a local/test-service
host. Each test creates a uniquely marked schema and removes only that schema.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, inspect, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.sql.elements import conv

from backend.app.database import create_database_engine


FOUNDATIONAL_TABLES = {
    "users", "dietary_profiles", "restaurants", "dishes", "carts",
    "cart_items", "orders", "order_items", "order_confirmations",
}
CONVERSATION_TABLES = {
    "conversation_sessions", "conversation_turns", "conversation_session_turn_claims",
    "conversation_turn_reconciliation_audits", "conversation_execution_fences",
}
DEMO_AUTH_TABLES = {"demo_auth_rate_limits"}
ALLOWED_TEST_HOSTS = {
    "localhost", "127.0.0.1", "::1", "host.docker.internal", "postgres", "db",
}
PRODUCTION_DB_TOKENS = {"prod", "production", "live", "primary", "staging"}
SCHEMA_NAME_RE = re.compile(r"tg_migration_test_[0-9a-f]{32}\Z")


@dataclass(frozen=True)
class PostgresMigrationContext:
    engine: Engine
    alembic: Config
    schema_name: str


def _validated_test_url() -> URL:
    raw_url = os.environ.get("TEST_POSTGRES_URL")
    if not raw_url:
        pytest.skip("TEST_POSTGRES_URL is not configured; PostgreSQL migration tests were not run.")
    try:
        url = make_url(raw_url)
    except Exception:
        pytest.fail("TEST_POSTGRES_URL is malformed; its contents are intentionally not shown.")
    if url.drivername != "postgresql+psycopg":
        pytest.fail("TEST_POSTGRES_URL must use the postgresql+psycopg SQLAlchemy driver.")
    database_name = (url.database or "").casefold()
    database_tokens = set(filter(None, re.split(r"[^a-z0-9]+", database_name)))
    if not (database_name.endswith("_test") or database_name.endswith("_testing")):
        pytest.fail("TEST_POSTGRES_URL must target a dedicated database ending in _test or _testing.")
    if database_tokens & PRODUCTION_DB_TOKENS:
        pytest.fail("TEST_POSTGRES_URL points to a production-looking database name.")
    host = (url.host or "").casefold()
    if host not in ALLOWED_TEST_HOSTS:
        pytest.fail("TEST_POSTGRES_URL host is not an approved local/test PostgreSQL host.")
    return url


@pytest.fixture
def postgres_migration_context(monkeypatch) -> PostgresMigrationContext:
    """Create a marked, isolated schema and never consult DATABASE_URL."""
    base_url = _validated_test_url()
    schema_name = f"tg_migration_test_{uuid4().hex}"
    schema_marker = f"twiggygenie-pytest:{uuid4().hex}"
    expected_database = base_url.database
    admin_engine = create_database_engine(base_url.render_as_string(hide_password=False))
    test_engine: Engine | None = None
    schema_created = False
    owner: str | None = None
    try:
        with admin_engine.begin() as connection:
            actual_database = connection.scalar(text("SELECT current_database()"))
            if actual_database != expected_database:
                pytest.fail("PostgreSQL connected database does not match TEST_POSTGRES_URL.")
            existing = connection.scalar(
                text("SELECT to_regnamespace(:schema_name)"), {"schema_name": schema_name}
            )
            if existing is not None:
                pytest.fail("Generated PostgreSQL test schema already exists; refusing to reuse it.")
            owner = connection.scalar(text("SELECT current_user"))
            connection.exec_driver_sql(f'CREATE SCHEMA "{schema_name}"')
            connection.exec_driver_sql(
                f"COMMENT ON SCHEMA \"{schema_name}\" IS '{schema_marker}'"
            )
            schema_created = True

        schema_url = base_url.update_query_dict(
            {"options": f"-csearch_path={schema_name}"}
        ).render_as_string(hide_password=False)
        test_engine = create_database_engine(schema_url)

        # Alembic's env.py normally resolves DATABASE_URL. Patch that resolver
        # to return the validated TEST_POSTGRES_URL with only our generated
        # search_path; no DATABASE_URL fallback or mutation is used.
        from backend.app import config as app_config

        monkeypatch.setattr(app_config, "get_database_url", lambda: schema_url)
        project_root = Path(__file__).resolve().parents[1]
        alembic = Config(str(project_root / "alembic.ini"))
        with test_engine.connect() as connection:
            if connection.scalar(text("SELECT current_database()")) != expected_database:
                pytest.fail("PostgreSQL test engine connected to an unexpected database.")
            if connection.scalar(text("SELECT current_schema()")) != schema_name:
                pytest.fail("PostgreSQL test engine did not select its unique test schema.")
            if inspect(test_engine).get_table_names():
                pytest.fail("Generated PostgreSQL test schema was not empty before migration.")

        yield PostgresMigrationContext(test_engine, alembic, schema_name)
    finally:
        if test_engine is not None:
            test_engine.dispose()
        if schema_created:
            # Drop only the exact generated schema if its database, owner, and
            # marker still match. Never clean up a neighboring schema.
            if not SCHEMA_NAME_RE.fullmatch(schema_name):
                pytest.fail("Generated PostgreSQL schema name failed cleanup validation.")
            with admin_engine.begin() as connection:
                actual_database = connection.scalar(text("SELECT current_database()"))
                namespace = connection.execute(text(
                    "SELECT n.nspowner::regrole::text, "
                    "obj_description(n.oid, 'pg_namespace') "
                    "FROM pg_namespace AS n WHERE n.nspname=:schema_name"
                ), {"schema_name": schema_name}).one_or_none()
                if actual_database != expected_database or namespace is None:
                    pytest.fail("PostgreSQL test schema identity changed; it was not dropped.")
                actual_owner, actual_marker = namespace
                if actual_owner != owner or actual_marker != schema_marker:
                    pytest.fail("PostgreSQL test schema ownership/marker changed; it was not dropped.")
                connection.exec_driver_sql(f'DROP SCHEMA "{schema_name}" CASCADE')
        admin_engine.dispose()


def _schema_signature(engine: Engine) -> tuple:
    inspector = inspect(engine)
    signature = []
    for table_name in sorted(inspector.get_table_names()):
        columns = tuple(sorted(
            (column["name"], column["type"].compile(dialect=engine.dialect),
             column["nullable"], str(column["default"]))
            for column in inspector.get_columns(table_name)
        ))
        checks = tuple(sorted(
            (constraint["name"], constraint["sqltext"])
            for constraint in inspector.get_check_constraints(table_name)
        ))
        uniques = tuple(sorted(
            (constraint["name"], tuple(constraint["column_names"]))
            for constraint in inspector.get_unique_constraints(table_name)
        ))
        indexes = tuple(sorted(
            (index["name"], tuple(index["column_names"]), index["unique"])
            for index in inspector.get_indexes(table_name)
        ))
        foreign_keys = tuple(sorted(
            (foreign_key["name"], tuple(foreign_key["constrained_columns"]),
             foreign_key["referred_table"], tuple(foreign_key["referred_columns"]),
             foreign_key.get("options", {}).get("ondelete"))
            for foreign_key in inspector.get_foreign_keys(table_name)
        ))
        signature.append((table_name, columns, checks, uniques, indexes, foreign_keys))
    return tuple(signature)


def _reflected_constraint_name(engine: Engine, name: str) -> str:
    """Return the identifier PostgreSQL/Alembic will expose after length limits."""
    return engine.dialect.identifier_preparer.truncate_and_render_constraint_name(conv(name))


def _insert_legacy_order(connection, *, order_id: str, user_id: str, status: str) -> None:
    connection.execute(text(
        "INSERT INTO orders (id, user_id, restaurant_id, status, subtotal, delivery_fee, "
        "tax, total, currency) VALUES (:id, :user_id, 'R001', :status, 10, 0, 0, 10, 'INR')"
    ), {"id": order_id, "user_id": user_id, "status": status})


def test_postgres_fresh_alembic_chain_and_schema_are_idempotent(
    postgres_migration_context: PostgresMigrationContext,
) -> None:
    context = postgres_migration_context
    engine = context.engine
    command.upgrade(context.alembic, "20261224_00")
    inspector = inspect(engine)
    assert set(inspector.get_table_names()) == FOUNDATIONAL_TABLES | {"alembic_version"}

    user_id = str(uuid4())
    with engine.begin() as connection:
        connection.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": user_id})
        connection.execute(text(
            "INSERT INTO restaurants (id, name, city, cuisine, description, lat, lng, "
            "rating, open_hours, is_open, price_band) VALUES "
            "('R001', 'Migration fixture', 'Pune', 'Indian', 'Test only', 18.5, 73.8, "
            "4.0, '10-22', true, 2)"
        ))
        legacy_statuses = ("draft", "pending", "confirmed", "cancelled")
        order_ids = {status: str(uuid4()) for status in legacy_statuses}
        for status, order_id in order_ids.items():
            _insert_legacy_order(connection, order_id=order_id, user_id=user_id, status=status)

    command.upgrade(context.alembic, "20261224_01")
    with engine.connect() as connection:
        mapped = {
            legacy_status: connection.scalar(
                text("SELECT status FROM orders WHERE id=:id"), {"id": order_id}
            )
            for legacy_status, order_id in order_ids.items()
        }
        assert connection.scalar(
            text("SELECT is_active FROM users WHERE id=:id"), {"id": user_id}
        ) is True
    assert mapped == {
        "draft": "PLACED", "pending": "PLACED",
        "confirmed": "ACCEPTED", "cancelled": "CANCELLED",
    }

    command.upgrade(context.alembic, "20261224_02")
    status_column = next(
        column for column in inspect(engine).get_columns("orders")
        if column["name"] == "status"
    )
    assert "PLACED" in str(status_column["default"])
    default_order_id = str(uuid4())
    with engine.begin() as connection:
        connection.execute(text(
            "INSERT INTO orders (id, user_id, restaurant_id, subtotal, delivery_fee, tax, total, currency) "
            "VALUES (:id, :user_id, 'R001', 1, 0, 0, 1, 'INR')"
        ), {"id": default_order_id, "user_id": user_id})
    with engine.connect() as connection:
        assert connection.scalar(
            text("SELECT status FROM orders WHERE id=:id"), {"id": default_order_id}
        ) == "PLACED"

    command.upgrade(context.alembic, "head")
    expected_tables = FOUNDATIONAL_TABLES | CONVERSATION_TABLES | DEMO_AUTH_TABLES | {"alembic_version"}
    assert set(inspect(engine).get_table_names()) == expected_tables
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT version_num FROM alembic_version")) == "20261226_11"

    # Verify representative SQLAlchemy type mappings on the PostgreSQL dialect.
    columns = {
        table: {column["name"]: column for column in inspect(engine).get_columns(table)}
        for table in ("users", "dietary_profiles", "conversation_sessions", "orders", "conversation_execution_fences")
    }
    assert columns["users"]["id"]["type"].__class__.__name__.lower().endswith("uuid")
    assert isinstance(columns["users"]["is_active"]["type"], sa.Boolean)
    assert isinstance(columns["dietary_profiles"]["allergens"]["type"], sa.JSON)
    assert isinstance(columns["conversation_sessions"]["conversation_state"]["type"], sa.JSON)
    assert isinstance(columns["orders"]["subtotal"]["type"], sa.Numeric)
    assert isinstance(columns["dietary_profiles"]["delivery_latitude"]["type"], sa.Numeric)
    assert columns["dietary_profiles"]["delivery_latitude"]["nullable"] is True
    assert columns["dietary_profiles"]["delivery_longitude"]["nullable"] is True
    assert isinstance(columns["conversation_sessions"]["created_at"]["type"], sa.DateTime)
    assert columns["conversation_sessions"]["created_at"]["type"].timezone is True
    assert columns["conversation_sessions"]["execution_generation"]["default"] in {"0", "0::integer"}

    expected_checks = {
        "ck_dietary_profiles_diet_allowed", "ck_dietary_profiles_budget_nonnegative",
        "ck_dietary_profiles_delivery_location_pair", "ck_dietary_profiles_delivery_latitude_range",
        "ck_dietary_profiles_delivery_longitude_range",
        "ck_restaurants_latitude_range", "ck_restaurants_longitude_range",
        "ck_restaurants_rating_range", "ck_restaurants_price_band_range",
        "ck_dishes_veg_type_allowed", "ck_dishes_spice_level_range",
        "ck_dishes_price_nonnegative", "ck_dishes_prep_minutes_positive",
        "ck_dishes_rating_range", "ck_carts_version_positive", "ck_carts_status_allowed",
        "ck_cart_items_quantity_positive", "ck_cart_items_unit_price_nonnegative",
        "ck_orders_status_allowed", "ck_orders_subtotal_nonnegative",
        "ck_orders_delivery_fee_nonnegative", "ck_orders_tax_nonnegative",
        "ck_orders_total_nonnegative", "ck_orders_currency_inr",
        "ck_order_items_quantity_positive", "ck_order_items_unit_price_nonnegative",
        "ck_order_confirmations_cart_version_positive",
        "ck_conversation_sessions_version_positive",
        "ck_conversation_sessions_execution_generation_nonnegative",
        "ck_conversation_turns_status_allowed",
        "ck_conversation_turns_request_fingerprint_sha256_length",
        "ck_conversation_turns_status_response_consistency",
        "ck_conversation_execution_fences_generation_positive",
        "ck_conversation_execution_fences_generation_scope_kind_allowed",
        "ck_conversation_execution_fences_state_allowed",
        "ck_conversation_execution_fences_generation_scope_matches_association",
        "ck_demo_auth_rate_limits_failed_attempts_nonnegative",
    }
    actual_checks = {
        item["name"] for table in expected_tables - {"alembic_version"}
        for item in inspect(engine).get_check_constraints(table)
    }
    assert {_reflected_constraint_name(engine, name) for name in expected_checks} <= actual_checks

    expected_indexes = {
        "ix_restaurants_city_is_open", "ix_dishes_restaurant_id", "ix_carts_user_id_status",
        "ix_cart_items_dish_id", "ix_orders_user_id_created_at", "ix_order_items_order_id",
        "ix_order_items_dish_id", "ix_order_confirmations_expires_at",
        "ix_order_confirmations_user_cart", "ix_conversation_sessions_user_updated_at",
        "uq_conversation_sessions_id_user_id", "ix_conversation_turns_user_created_at",
        "ix_conversation_turns_session_created_at", "uq_conversation_turns_id_session_user",
        "uq_conversation_turns_id_user_id",
        "ix_conversation_turn_reconciliation_audits_operator_time",
        "ix_conversation_execution_fences_owner_state",
        "ix_conversation_execution_fences_session_generation",
    }
    actual_indexes = {
        item["name"] for table in expected_tables - {"alembic_version"}
        for item in inspect(engine).get_indexes(table)
    }
    assert expected_indexes <= actual_indexes

    expected_foreign_keys = {
        "fk_dietary_profiles_user_id_users", "fk_dishes_restaurant_id_restaurants",
        "fk_carts_user_id_users", "fk_carts_restaurant_id_restaurants",
        "fk_cart_items_cart_id_carts", "fk_cart_items_dish_id_dishes",
        "fk_orders_user_id_users", "fk_orders_restaurant_id_restaurants",
        "fk_orders_confirmation_id_order_confirmations",
        "fk_order_items_order_id_orders", "fk_order_items_dish_id_dishes",
        "fk_order_confirmations_user_id_users", "fk_order_confirmations_cart_user",
        "fk_conversation_sessions_user_id_users", "fk_conversation_turns_session_owner",
        "fk_conversation_sessions_pending_order_confirmation",
        "fk_conversation_turns_user_id_users",
        "fk_conversation_session_turn_claims_session_owner",
        "fk_conversation_session_turn_claims_turn_owner_session",
        "fk_conversation_turn_reconciliation_audits_turn",
        "fk_conversation_execution_fences_turn_owner",
        "fk_conversation_execution_fences_session_owner",
        "fk_conversation_execution_fences_turn_session_owner",
    }
    actual_foreign_keys = {
        foreign_key["name"] for table in expected_tables - {"alembic_version"}
        for foreign_key in inspect(engine).get_foreign_keys(table)
    }
    assert expected_foreign_keys == actual_foreign_keys

    signature_before = _schema_signature(engine)
    command.upgrade(context.alembic, "head")
    assert _schema_signature(engine) == signature_before


def test_postgres_audit_trigger_and_fence_constraints_are_enforced(
    postgres_migration_context: PostgresMigrationContext,
) -> None:
    context = postgres_migration_context
    engine = context.engine
    command.upgrade(context.alembic, "head")
    user_id = str(uuid4())
    session_id = str(uuid4())
    turn_ids = [str(uuid4()), str(uuid4())]
    with engine.begin() as connection:
        connection.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": user_id})
        connection.execute(text(
            "INSERT INTO conversation_sessions (id, user_id, conversation_state) "
            "VALUES (:id, :user_id, '{}'::json)"
        ), {"id": session_id, "user_id": user_id})
        for index, turn_id in enumerate(turn_ids):
            connection.execute(text(
                "INSERT INTO conversation_turns "
                "(id, user_id, idempotency_key, session_id, request_fingerprint, status) "
                "VALUES (:id, :user_id, :key, :session_id, :fingerprint, 'IN_PROGRESS')"
            ), {"id": turn_id, "user_id": user_id, "key": str(uuid4()),
                "session_id": session_id, "fingerprint": f"{index:064x}"})
    with engine.begin() as connection:
        created_at, json_kind, active = connection.execute(text(
            "SELECT s.created_at, json_typeof(s.conversation_state), u.is_active "
            "FROM conversation_sessions AS s JOIN users AS u ON u.id=s.user_id "
            "WHERE s.id=:id"
        ), {"id": session_id}).one()
        assert created_at.tzinfo is not None
        assert json_kind == "object"
        assert active is True
        connection.execute(text(
            "INSERT INTO conversation_execution_fences "
            "(execution_id, turn_id, user_id, session_id, generation_scope_kind, "
            "generation_scope_id, generation, state) "
            "VALUES (:execution_id, :turn_id, :user_id, :session_id, 'SESSION', "
            ":session_id, 1, 'ACTIVE')"
        ), {"execution_id": str(uuid4()), "turn_id": turn_ids[0],
            "user_id": user_id, "session_id": session_id})

    with engine.connect() as connection:
        assert connection.scalar(text(
            "SELECT count(*) FROM conversation_execution_fences "
            "WHERE turn_id=:turn_id AND generation_scope_kind='SESSION' "
            "AND generation_scope_id=:session_id AND generation=1"
        ), {"turn_id": turn_ids[0], "session_id": session_id}) == 1
        unique_constraint = connection.execute(text(
            "SELECT conname, condeferrable, condeferred, pg_get_constraintdef(oid) "
            "FROM pg_constraint WHERE conrelid='conversation_execution_fences'::regclass "
            "AND conname='uq_conversation_execution_fences_scope_generation'"
        )).one_or_none()
        assert unique_constraint is not None
        assert unique_constraint[1:3] == (False, False)
        assert all(column in unique_constraint[3] for column in (
            "generation_scope_kind", "generation_scope_id", "generation"
        ))

    with pytest.raises(IntegrityError, match="uq_conversation_execution_fences_scope_generation"):
        with engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO conversation_execution_fences "
                "(execution_id, turn_id, user_id, session_id, generation_scope_kind, "
                "generation_scope_id, generation, state) "
                "VALUES (:execution_id, :turn_id, :user_id, :session_id, 'SESSION', "
                ":session_id, 1, 'ACTIVE')"
            ), {"execution_id": str(uuid4()), "turn_id": turn_ids[1],
                "user_id": user_id, "session_id": session_id})
    with pytest.raises(IntegrityError, match="ck_conversation_execution_fences_generation_positive"):
        with engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO conversation_execution_fences "
                "(execution_id, turn_id, user_id, session_id, generation_scope_kind, "
                "generation_scope_id, generation, state) "
                "VALUES (:execution_id, :turn_id, :user_id, :session_id, 'SESSION', "
                ":session_id, 0, 'ACTIVE')"
            ), {"execution_id": str(uuid4()), "turn_id": turn_ids[1],
                "user_id": user_id, "session_id": session_id})
    with pytest.raises(IntegrityError, match="ck_conversation_sessions_execution_generation_nonnegative"):
        with engine.begin() as connection:
            connection.execute(text(
                "UPDATE conversation_sessions SET execution_generation=-1 WHERE id=:id"
            ), {"id": session_id})

    audit_id = str(uuid4())
    with engine.begin() as connection:
        connection.execute(text(
            "INSERT INTO conversation_turn_reconciliation_audits "
            "(id, turn_id, operator_id, reconciled_at, reason_code, evidence_reference, prior_status) "
            "VALUES (:id, :turn_id, 'test-operator', now(), 'test-review', 'ticket:test-123', 'IN_PROGRESS')"
        ), {"id": audit_id, "turn_id": turn_ids[0]})
        trigger = connection.scalar(text(
            "SELECT count(*) FROM pg_trigger AS t "
            "JOIN pg_class AS c ON c.oid=t.tgrelid "
            "JOIN pg_namespace AS n ON n.oid=c.relnamespace "
            "WHERE n.nspname=:schema AND c.relname='conversation_turn_reconciliation_audits' "
            "AND t.tgname='trg_turn_reconciliation_audit_immutable' AND NOT t.tgisinternal"
        ), {"schema": context.schema_name})
        assert trigger == 1

    with pytest.raises(DBAPIError, match="reconciliation audit is append-only"):
        with engine.begin() as connection:
            connection.execute(text(
                "UPDATE conversation_turn_reconciliation_audits "
                "SET operator_id='changed' WHERE id=:id"
            ), {"id": audit_id})
    with pytest.raises(DBAPIError, match="reconciliation audit is append-only"):
        with engine.begin() as connection:
            connection.execute(text(
                "DELETE FROM conversation_turn_reconciliation_audits WHERE id=:id"
            ), {"id": audit_id})
    with engine.connect() as connection:
        assert connection.scalar(text(
            "SELECT count(*) FROM conversation_turn_reconciliation_audits WHERE id=:id"
        ), {"id": audit_id}) == 1


def test_postgres_confirmation_gated_chat_placement_is_atomic_and_idempotent(
    postgres_migration_context: PostgresMigrationContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise chat approval and concurrent Commerce placement on PostgreSQL."""
    import asyncio
    from pathlib import Path
    from types import SimpleNamespace
    from uuid import UUID, uuid4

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
    from backend.app.database import create_session_factory, get_db
    from backend.app.main import app
    from backend.app.models import (
        Cart,
        CartItem,
        ConversationSession,
        DietaryProfile,
        Dish,
        Order,
        OrderConfirmation,
        OrderItem,
        Restaurant,
    )
    from backend.app.routers import agent_chat

    context = postgres_migration_context
    command.upgrade(context.alembic, "head")
    engine = context.engine
    factory = create_session_factory(engine)
    key_dir = Path(__file__).parent / "fixtures" / "execution_grant_test_keys"
    kid = "postgres-order-flow-test"
    settings = Settings(
        _env_file=None,
        environment="development",
        jwt_secret_key=SecretStr("postgres-order-flow-test-secret-32-bytes!"),
        mcp_server_url="http://mcp.test/mcp",
        execution_grant_private_key=SecretStr(
            (key_dir / "signer_a_private.pem").read_text(encoding="ascii")
        ),
        execution_grant_active_kid=kid,
        execution_grant_public_keys={
            kid: (key_dir / "signer_a_public.pem").read_text(encoding="ascii")
        },
    )
    with factory.begin() as db:
        db.add_all([
            Restaurant(
                id="R901", name="Fictional Sprout Kitchen", city="Pune", cuisine="Indian",
                description="Synthetic PostgreSQL test restaurant", lat="18.52", lng="73.85",
                rating="4.5", open_hours="10-22", is_open=True, price_band=2,
            ),
            Dish(
                id="D9002", restaurant_id="R901", name="Fictional Garden Rice Bowl",
                veg_type="veg", jain_friendly=True, spice_level=0, allergens=[],
                price="165.00", prep_minutes=15, rating="4.5",
            ),
        ])

    def override_db():
        with factory() as db:
            yield db

    monkeypatch.setitem(app.dependency_overrides, get_db, override_db)
    monkeypatch.setitem(app.dependency_overrides, get_auth_settings, lambda: settings)
    mcp_results: list[tuple[str, int]] = []
    concurrent_place_statuses: list[int] = []
    placement_grants: list[str] = []

    async def fake_mcp(url, authorization, name, arguments):
        grant = execution_grant_for_mcp_url(url)
        assert grant, f"{name} did not receive a request-scoped execution grant"
        headers = {
            "Authorization": authorization,
            "X-Twiggy-Execution-Grant": grant,
        }
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            if name == "search_restaurants":
                response = await client.get("/api/restaurants", params=arguments, headers=headers)
            elif name == "get_menu":
                restaurant_id = arguments["restaurant_id"]
                params = {key: value for key, value in arguments.items() if key != "restaurant_id"}
                response = await client.get(
                    f"/api/restaurants/{restaurant_id}/menu", params=params, headers=headers
                )
            elif name == "add_to_cart":
                response = await client.post("/api/cart/items", json=arguments, headers=headers)
            elif name == "view_cart":
                response = await client.get("/api/cart", headers=headers)
            elif name == "preview_order":
                response = await client.post("/api/orders/preview", json=arguments, headers=headers)
            elif name == "place_order":
                placement_grants.append(grant)
                # Each concurrent ASGI request receives an independent FastAPI
                # dependency Session and therefore a separate PostgreSQL transaction.
                responses = await asyncio.gather(*(
                    client.post("/api/orders", json=arguments, headers=headers)
                    for _ in range(2)
                ))
                concurrent_place_statuses.extend(item.status_code for item in responses)
                response = next(
                    (item for item in responses if item.status_code in {200, 201}), responses[0]
                )
            else:
                raise AssertionError(f"unexpected test MCP tool: {name}")
        mcp_results.append((name, response.status_code))
        return SimpleNamespace(
            is_error=response.status_code >= 400,
            structured_content=response.json(),
            content=[],
        )

    for module in (restaurants, menu, cart, orders):
        monkeypatch.setattr(module, "call_mcp_tool", fake_mcp)

    class ScriptedModel:
        def __init__(self) -> None:
            self.replies = [
                AIMessage(content="", tool_calls=[{
                    "type": "tool_call", "name": "search_restaurants",
                    "args": {"city": "Pune", "veg_available": True}, "id": "pg-search",
                }]),
                AIMessage(content="", tool_calls=[{
                    "type": "tool_call", "name": "get_menu",
                    "args": {"restaurant_id": "R901", "veg_type": "veg", "jain_friendly": True},
                    "id": "pg-menu",
                }]),
                AIMessage(content="Fictional Sprout Kitchen has the Garden Rice Bowl."),
                AIMessage(content="", tool_calls=[{
                    "type": "tool_call", "name": "add_to_cart",
                    "args": {"dish_id": "D9002", "quantity": 2}, "id": "pg-add",
                }]),
                AIMessage(content="", tool_calls=[{
                    "type": "tool_call", "name": "view_cart", "args": {}, "id": "pg-view",
                }]),
                AIMessage(content="The cart contains two bowls."),
                AIMessage(content="", tool_calls=[{
                    "type": "tool_call", "name": "preview_order",
                    "args": {"delivery_latitude": 1, "delivery_longitude": 1}, "id": "pg-preview",
                }]),
                AIMessage(content="", tool_calls=[{
                    "type": "tool_call", "name": "place_order",
                    "args": {"confirmation_id": str(uuid4()), "confirmed": True},
                    "id": "pg-untrusted-place",
                }]),
            ]

        def bind_tools(self, _tools):
            return self

        async def ainvoke(self, _messages):
            return self.replies.pop(0)

    model = ScriptedModel()
    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: create_agent_graph(model=model))

    def chat(client, token: str, message: str, *, session_id: str | None = None, key: str | None = None):
        body = {"message": message}
        if session_id is not None:
            body["session_id"] = session_id
        return client.post(
            "/api/agent/chat",
            json=body,
            headers={
                "Authorization": f"Bearer {token}",
                "Idempotency-Key": key or str(uuid4()),
            },
        )

    with TestClient(app, raise_server_exceptions=True) as client:
        identity = client.post("/api/eval/token", json={
            "diet": "veg", "allergens": [], "city": "Pune",
            "delivery_latitude": 18.5204, "delivery_longitude": 73.8567,
        })
        assert identity.status_code == 200
        token = identity.json()["access_token"]
        first = chat(client, token, "Find Jain-friendly vegetarian restaurants in Pune.")
        assert first.status_code == 200, first.text
        session_id = first.json()["session_id"]
        added = chat(
            client, token, "Add two Fictional Garden Rice Bowls to my cart.", session_id=session_id
        )
        assert added.status_code == 200, added.text
        cart_view = chat(client, token, "Show my cart.", session_id=session_id)
        assert cart_view.status_code == 200, cart_view.text
        preview = chat(
            client, token, "Preview my cart using my saved delivery location.", session_id=session_id
        )
        assert preview.status_code == 200, preview.text
        assert "Subtotal: \u20b9330.00 INR" in preview.json()["assistant_message"]
        assert ORDER_APPROVAL_PHRASE in preview.json()["assistant_message"]
        assert len(model.replies) == 1, "cart add and preview should not invoke model continuation"
        with factory() as db:
            assert db.scalar(select(func.count()).select_from(Order)) == 0
            session = db.get(ConversationSession, UUID(session_id))
            confirmation_id = session.pending_order_confirmation_id
            assert confirmation_id is not None
            confirmation = db.get(OrderConfirmation, confirmation_id)
            assert confirmation is not None and confirmation.consumed_at is None

        ambiguous = chat(client, token, "Looks good.", session_id=session_id)
        assert ambiguous.status_code == 200, ambiguous.text
        assert "I did not place an order" in ambiguous.json()["assistant_message"]
        assert not placement_grants
        with factory() as db:
            assert db.scalar(select(func.count()).select_from(Order)) == 0

        approval_key = str(uuid4())
        approval = chat(
            client, token, ORDER_APPROVAL_PHRASE, session_id=session_id, key=approval_key
        )
        assert approval.status_code == 200, approval.text
        assert "Order placed successfully." in approval.json()["assistant_message"]
        assert "Total: \u20b9330.00 INR" in approval.json()["assistant_message"]
        assert concurrent_place_statuses in ([200, 201], [201, 200])
        assert [name for name, _ in mcp_results].count("place_order") == 1

        status_response = client.get(
            f"/api/orders/sessions/{session_id}/placement-status",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert status_response.status_code == 200
        assert status_response.json()["status"] == "PLACED"
        order_id = status_response.json()["order"]["id"]

        replay = chat(
            client, token, ORDER_APPROVAL_PHRASE,
            session_id=session_id, key=approval_key,
        )
        assert replay.status_code == 200
        assert replay.json() == approval.json()
        assert [name for name, _ in mcp_results].count("place_order") == 1

        other_identity = client.post("/api/eval/token", json={
            "diet": "veg", "allergens": [], "city": "Pune",
            "delivery_latitude": 18.5204, "delivery_longitude": 73.8567,
        })
        assert other_identity.status_code == 200
        wrong_owner = client.post(
            "/api/orders",
            json={"confirmation_id": str(confirmation_id)},
            headers={
                "Authorization": f"Bearer {other_identity.json()['access_token']}",
                "X-Twiggy-Execution-Grant": placement_grants[0],
            },
        )
        assert wrong_owner.status_code == 403

    with factory() as db:
        orders_found = list(db.scalars(select(Order)))
        assert len(orders_found) == 1
        order = orders_found[0]
        assert str(order.id) == order_id
        assert order.status == "PLACED"
        assert order.total == 330
        assert db.scalar(select(func.count()).select_from(OrderItem)) == 1
        confirmation = db.get(OrderConfirmation, confirmation_id)
        assert confirmation is not None and confirmation.consumed_at is not None
        cart_row = db.scalar(select(Cart))
        assert cart_row is not None and cart_row.status == "checked_out"
        assert db.scalar(select(func.sum(CartItem.quantity))) == 2
        session = db.get(ConversationSession, UUID(session_id))
        assert session is not None and session.pending_order_confirmation_id == confirmation_id
        persisted = repr(session.conversation_state)
        assert str(confirmation_id) not in persisted
        assert "delivery_latitude" not in persisted and "delivery_longitude" not in persisted


@pytest.mark.parametrize("case", ["wrong_user", "cart_changed", "expired", "revoked", "rollback"])
def test_postgres_order_confirmation_failures_preserve_transaction_state(
    postgres_migration_context: PostgresMigrationContext,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Reject stale or unauthorized confirmations and roll back partial placement."""
    from datetime import UTC, datetime, timedelta
    from pathlib import Path
    from uuid import UUID, uuid4

    from fastapi.testclient import TestClient
    from pydantic import SecretStr
    from sqlalchemy import func, select

    from backend.app.auth import get_auth_settings
    from backend.app.config import Settings
    from backend.app.database import create_session_factory, get_db
    from backend.app.main import app
    from backend.app.models import (
        Cart,
        CartItem,
        ConversationSession,
        ConversationTurn,
        DietaryProfile,
        Dish,
        Order,
        OrderConfirmation,
        Restaurant,
        User,
    )
    from backend.app.routers import orders as order_router
    from backend.app.services.conversation_turns import (
        activate_conversation_execution_fence,
        claim_conversation_session_turn,
        mark_conversation_turn_uncertain_and_revoke_fence,
    )
    from backend.app.services.execution_grants import issue_execution_grant

    context = postgres_migration_context
    command.upgrade(context.alembic, "head")
    factory = create_session_factory(context.engine)
    key_dir = Path(__file__).parent / "fixtures" / "execution_grant_test_keys"
    kid = "postgres-order-rejection-test"
    settings = Settings(
        _env_file=None,
        environment="development",
        jwt_secret_key=SecretStr("postgres-order-rejection-test-secret-32!"),
        execution_grant_private_key=SecretStr(
            (key_dir / "signer_a_private.pem").read_text(encoding="ascii")
        ),
        execution_grant_active_kid=kid,
        execution_grant_public_keys={
            kid: (key_dir / "signer_a_public.pem").read_text(encoding="ascii")
        },
    )
    with factory.begin() as db:
        db.add_all([
            Restaurant(
                id="R901", name="Fictional Sprout Kitchen", city="Pune", cuisine="Indian",
                description="Synthetic PostgreSQL test restaurant", lat="18.52", lng="73.85",
                rating="4.5", open_hours="10-22", is_open=True, price_band=2,
            ),
            Dish(
                id="D9002", restaurant_id="R901", name="Fictional Garden Rice Bowl",
                veg_type="veg", jain_friendly=True, spice_level=0, allergens=[],
                price="165.00", prep_minutes=15, rating="4.5",
            ),
        ])

    def override_db():
        with factory() as db:
            yield db

    monkeypatch.setitem(app.dependency_overrides, get_db, override_db)
    monkeypatch.setitem(app.dependency_overrides, get_auth_settings, lambda: settings)

    def identity_with_grant(client):
        identity = client.post("/api/eval/token", json={
            "diet": "veg", "allergens": [], "city": "Pune",
            "delivery_latitude": 18.5204, "delivery_longitude": 73.8567,
        })
        assert identity.status_code == 200
        token = identity.json()["access_token"]
        # Resolve the generated identity from the JWT only inside this test.
        import jwt
        claims = jwt.decode(
            token,
            settings.jwt_secret_key.get_secret_value(),
            algorithms=["HS256"],
            issuer=settings.jwt_issuer,
            audience=settings.jwt_audience,
        )
        user_id = UUID(claims["sub"])
        with factory.begin() as db:
            conversation = ConversationSession(user_id=user_id, conversation_state={"messages": []})
            db.add(conversation)
            db.flush()
            turn = ConversationTurn(
                user_id=user_id,
                session_id=conversation.id,
                idempotency_key=uuid4(),
                request_fingerprint="b" * 64,
            )
            db.add(turn)
            db.flush()
            session_id, turn_id, version = conversation.id, turn.id, conversation.version
        with factory() as db:
            claim_conversation_session_turn(
                db,
                user_id=user_id,
                session_id=session_id,
                turn_id=turn_id,
                expected_session_version=version,
            )
        with factory() as db:
            execution = activate_conversation_execution_fence(
                db,
                user_id=user_id,
                turn_id=turn_id,
                expected_session_version=version,
            )
        with factory() as db:
            grant = issue_execution_grant(db, identity=execution, settings=settings)
        return token, user_id, turn_id, {
            "Authorization": f"Bearer {token}",
            "X-Twiggy-Execution-Grant": grant,
        }

    with TestClient(app, raise_server_exceptions=False) as client:
        token, owner_id, turn_id, owner_headers = identity_with_grant(client)
        add = client.post(
            "/api/cart/items", json={"dish_id": "D9002", "quantity": 2}, headers=owner_headers
        )
        assert add.status_code == 200, add.text
        item_id = add.json()["items"][0]["id"]
        preview = client.post(
            "/api/orders/preview",
            json={"delivery_latitude": "18.520400", "delivery_longitude": "73.856700"},
            headers={"Authorization": owner_headers["Authorization"]},
        )
        assert preview.status_code == 200, preview.text
        confirmation_id = UUID(preview.json()["confirmation_id"])
        with factory() as db:
            assert db.scalar(select(func.count()).select_from(Order)) == 0

        placement_headers = owner_headers
        expected_status = 409
        if case == "wrong_user":
            _other_token, _other_user_id, _other_turn_id, placement_headers = identity_with_grant(client)
        elif case == "cart_changed":
            changed = client.patch(
                f"/api/cart/items/{item_id}", json={"quantity": 3}, headers=owner_headers
            )
            assert changed.status_code == 200, changed.text
        elif case == "expired":
            with factory.begin() as db:
                db.get(OrderConfirmation, confirmation_id).expires_at = (
                    datetime.now(UTC) - timedelta(seconds=1)
                )
        elif case == "revoked":
            with factory() as db:
                mark_conversation_turn_uncertain_and_revoke_fence(
                    db, user_id=owner_id, turn_id=turn_id
                )
            expected_status = 403
        elif case == "rollback":
            def fail_after_order_flush(_order):
                raise RuntimeError("test-only post-flush failure")

            monkeypatch.setattr(order_router, "order_eta_minutes", fail_after_order_flush)

        placed = client.post(
            "/api/orders",
            json={"confirmation_id": str(confirmation_id)},
            headers=placement_headers,
        )
        assert placed.status_code == (500 if case == "rollback" else expected_status)

    with factory() as db:
        assert db.scalar(select(func.count()).select_from(Order)) == 0
        confirmation = db.get(OrderConfirmation, confirmation_id)
        assert confirmation is not None and confirmation.consumed_at is None
        cart_row = db.scalar(select(Cart).where(Cart.user_id == owner_id))
        assert cart_row is not None and cart_row.status == "active"
        assert db.scalar(select(func.sum(CartItem.quantity)).where(CartItem.cart_id == cart_row.id)) == (
            3 if case == "cart_changed" else 2
        )


def test_postgres_confirmation_gated_chat_placement_is_atomic_and_idempotent(
    postgres_migration_context: PostgresMigrationContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise chat approval and concurrent Commerce placement on PostgreSQL."""
    import asyncio
    from pathlib import Path
    from types import SimpleNamespace
    from uuid import UUID, uuid4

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
    from backend.app.database import create_session_factory, get_db
    from backend.app.main import app
    from backend.app.models import (
        Cart,
        CartItem,
        ConversationSession,
        DietaryProfile,
        Dish,
        Order,
        OrderConfirmation,
        OrderItem,
        Restaurant,
    )
    from backend.app.routers import agent_chat

    context = postgres_migration_context
    command.upgrade(context.alembic, "head")
    engine = context.engine
    factory = create_session_factory(engine)
    key_dir = Path(__file__).parent / "fixtures" / "execution_grant_test_keys"
    kid = "postgres-order-flow-test"
    settings = Settings(
        _env_file=None,
        environment="development",
        jwt_secret_key=SecretStr("postgres-order-flow-test-secret-32-bytes!"),
        mcp_server_url="http://mcp.test/mcp",
        execution_grant_private_key=SecretStr(
            (key_dir / "signer_a_private.pem").read_text(encoding="ascii")
        ),
        execution_grant_active_kid=kid,
        execution_grant_public_keys={
            kid: (key_dir / "signer_a_public.pem").read_text(encoding="ascii")
        },
    )
    with factory.begin() as db:
        db.add_all([
            Restaurant(
                id="R901", name="Fictional Sprout Kitchen", city="Pune", cuisine="Indian",
                description="Synthetic PostgreSQL test restaurant", lat="18.52", lng="73.85",
                rating="4.5", open_hours="10-22", is_open=True, price_band=2,
            ),
            Dish(
                id="D9002", restaurant_id="R901", name="Fictional Garden Rice Bowl",
                veg_type="veg", jain_friendly=True, spice_level=0, allergens=[],
                price="165.00", prep_minutes=15, rating="4.5",
            ),
        ])

    def override_db():
        with factory() as db:
            yield db

    monkeypatch.setitem(app.dependency_overrides, get_db, override_db)
    monkeypatch.setitem(app.dependency_overrides, get_auth_settings, lambda: settings)
    mcp_results: list[tuple[str, int]] = []
    concurrent_place_statuses: list[int] = []
    placement_grants: list[str] = []

    async def fake_mcp(url, authorization, name, arguments):
        grant = execution_grant_for_mcp_url(url)
        assert grant, f"{name} did not receive a request-scoped execution grant"
        headers = {
            "Authorization": authorization,
            "X-Twiggy-Execution-Grant": grant,
        }
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            if name == "search_restaurants":
                response = await client.get("/api/restaurants", params=arguments, headers=headers)
            elif name == "get_menu":
                restaurant_id = arguments["restaurant_id"]
                params = {key: value for key, value in arguments.items() if key != "restaurant_id"}
                response = await client.get(
                    f"/api/restaurants/{restaurant_id}/menu", params=params, headers=headers
                )
            elif name == "add_to_cart":
                response = await client.post("/api/cart/items", json=arguments, headers=headers)
            elif name == "view_cart":
                response = await client.get("/api/cart", headers=headers)
            elif name == "preview_order":
                response = await client.post("/api/orders/preview", json=arguments, headers=headers)
            elif name == "place_order":
                placement_grants.append(grant)
                # Each concurrent ASGI request receives an independent FastAPI
                # dependency Session and therefore a separate PostgreSQL transaction.
                responses = await asyncio.gather(*(
                    client.post("/api/orders", json=arguments, headers=headers)
                    for _ in range(2)
                ))
                concurrent_place_statuses.extend(item.status_code for item in responses)
                response = next(
                    (item for item in responses if item.status_code in {200, 201}), responses[0]
                )
            else:
                raise AssertionError(f"unexpected test MCP tool: {name}")
        mcp_results.append((name, response.status_code))
        return SimpleNamespace(
            is_error=response.status_code >= 400,
            structured_content=response.json(),
            content=[],
        )

    for module in (restaurants, menu, cart, orders):
        monkeypatch.setattr(module, "call_mcp_tool", fake_mcp)

    class ScriptedModel:
        def __init__(self) -> None:
            self.replies = [
                AIMessage(content="", tool_calls=[{
                    "type": "tool_call", "name": "search_restaurants",
                    "args": {"city": "Pune", "veg_available": True}, "id": "pg-search",
                }]),
                AIMessage(content="", tool_calls=[{
                    "type": "tool_call", "name": "get_menu",
                    "args": {"restaurant_id": "R901", "veg_type": "veg", "jain_friendly": True},
                    "id": "pg-menu",
                }]),
                AIMessage(content="Fictional Sprout Kitchen has the Garden Rice Bowl."),
                AIMessage(content="", tool_calls=[{
                    "type": "tool_call", "name": "add_to_cart",
                    "args": {"dish_id": "D9002", "quantity": 2}, "id": "pg-add",
                }]),
                AIMessage(content="", tool_calls=[{
                    "type": "tool_call", "name": "view_cart", "args": {}, "id": "pg-view",
                }]),
                AIMessage(content="The cart contains two bowls."),
                AIMessage(content="", tool_calls=[{
                    "type": "tool_call", "name": "preview_order",
                    "args": {"delivery_latitude": 1, "delivery_longitude": 1}, "id": "pg-preview",
                }]),
                AIMessage(content="", tool_calls=[{
                    "type": "tool_call", "name": "place_order",
                    "args": {"confirmation_id": str(uuid4()), "confirmed": True},
                    "id": "pg-untrusted-place",
                }]),
            ]

        def bind_tools(self, _tools):
            return self

        async def ainvoke(self, _messages):
            return self.replies.pop(0)

    model = ScriptedModel()
    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: create_agent_graph(model=model))

    def chat(client, token: str, message: str, *, session_id: str | None = None, key: str | None = None):
        body = {"message": message}
        if session_id is not None:
            body["session_id"] = session_id
        return client.post(
            "/api/agent/chat",
            json=body,
            headers={
                "Authorization": f"Bearer {token}",
                "Idempotency-Key": key or str(uuid4()),
            },
        )

    with TestClient(app, raise_server_exceptions=True) as client:
        identity = client.post("/api/eval/token", json={
            "diet": "veg", "allergens": [], "city": "Pune",
            "delivery_latitude": 18.5204, "delivery_longitude": 73.8567,
        })
        assert identity.status_code == 200
        token = identity.json()["access_token"]
        first = chat(client, token, "Find Jain-friendly vegetarian restaurants in Pune.")
        assert first.status_code == 200, first.text
        session_id = first.json()["session_id"]
        added = chat(
            client, token, "Add two Fictional Garden Rice Bowls to my cart.", session_id=session_id
        )
        assert added.status_code == 200, added.text
        cart_view = chat(client, token, "Show my cart.", session_id=session_id)
        assert cart_view.status_code == 200, cart_view.text
        preview = chat(
            client, token, "Preview my cart using my saved delivery location.", session_id=session_id
        )
        assert preview.status_code == 200, preview.text
        assert "Subtotal: \u20b9330.00 INR" in preview.json()["assistant_message"]
        assert ORDER_APPROVAL_PHRASE in preview.json()["assistant_message"]
        assert len(model.replies) == 1, "cart add and preview should not invoke model continuation"
        with factory() as db:
            assert db.scalar(select(func.count()).select_from(Order)) == 0
            session = db.get(ConversationSession, UUID(session_id))
            confirmation_id = session.pending_order_confirmation_id
            assert confirmation_id is not None
            confirmation = db.get(OrderConfirmation, confirmation_id)
            assert confirmation is not None and confirmation.consumed_at is None

        ambiguous = chat(client, token, "Looks good.", session_id=session_id)
        assert ambiguous.status_code == 200, ambiguous.text
        assert "I did not place an order" in ambiguous.json()["assistant_message"]
        assert not placement_grants
        with factory() as db:
            assert db.scalar(select(func.count()).select_from(Order)) == 0

        approval_key = str(uuid4())
        approval = chat(
            client, token, ORDER_APPROVAL_PHRASE, session_id=session_id, key=approval_key
        )
        assert approval.status_code == 200, approval.text
        assert "Order placed successfully." in approval.json()["assistant_message"]
        assert "Total: \u20b9330.00 INR" in approval.json()["assistant_message"]
        assert concurrent_place_statuses in ([200, 201], [201, 200])
        assert [name for name, _ in mcp_results].count("place_order") == 1

        status_response = client.get(
            f"/api/orders/sessions/{session_id}/placement-status",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert status_response.status_code == 200
        assert status_response.json()["status"] == "PLACED"
        order_id = status_response.json()["order"]["id"]

        replay = chat(
            client, token, ORDER_APPROVAL_PHRASE,
            session_id=session_id, key=approval_key,
        )
        assert replay.status_code == 200
        assert replay.json() == approval.json()
        assert [name for name, _ in mcp_results].count("place_order") == 1

        other_identity = client.post("/api/eval/token", json={
            "diet": "veg", "allergens": [], "city": "Pune",
            "delivery_latitude": 18.5204, "delivery_longitude": 73.8567,
        })
        assert other_identity.status_code == 200
        wrong_owner = client.post(
            "/api/orders",
            json={"confirmation_id": str(confirmation_id)},
            headers={
                "Authorization": f"Bearer {other_identity.json()['access_token']}",
                "X-Twiggy-Execution-Grant": placement_grants[0],
            },
        )
        assert wrong_owner.status_code == 403

    with factory() as db:
        orders_found = list(db.scalars(select(Order)))
        assert len(orders_found) == 1
        order = orders_found[0]
        assert str(order.id) == order_id
        assert order.status == "PLACED"
        assert order.total == 330
        assert db.scalar(select(func.count()).select_from(OrderItem)) == 1
        confirmation = db.get(OrderConfirmation, confirmation_id)
        assert confirmation is not None and confirmation.consumed_at is not None
        cart_row = db.scalar(select(Cart))
        assert cart_row is not None and cart_row.status == "checked_out"
        assert db.scalar(select(func.sum(CartItem.quantity))) == 2
        session = db.get(ConversationSession, UUID(session_id))
        assert session is not None and session.pending_order_confirmation_id == confirmation_id
        persisted = repr(session.conversation_state)
        assert str(confirmation_id) not in persisted
        assert "delivery_latitude" not in persisted and "delivery_longitude" not in persisted
