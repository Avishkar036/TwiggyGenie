"""Integration test for the first managed order-status schema migration."""

import sqlite3
from uuid import uuid4
from pathlib import Path

from alembic import command
from alembic.config import Config
import pytest


def test_upgrade_maps_legacy_statuses_and_allows_new_lifecycle(tmp_path, monkeypatch) -> None:
    database_path = tmp_path / "legacy_orders.db"
    project_root = Path(__file__).resolve().parents[1]
    config = Config(str(project_root / "alembic.ini"))
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    config.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(config, "20261224_00")

    owner_id = uuid4().hex
    other_owner_id = uuid4().hex
    connection = sqlite3.connect(database_path)
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("INSERT INTO users (id) VALUES (?)", (owner_id,))
    connection.execute("INSERT INTO users (id) VALUES (?)", (other_owner_id,))
    connection.execute(
        """INSERT INTO restaurants
        (id, name, city, cuisine, description, lat, lng, rating, open_hours, is_open, price_band)
        VALUES ('R001', 'Legacy Kitchen', 'Pune', 'Indian', 'Migration fixture',
                18.5204, 73.8567, 4.0, '10-22', 1, 2)"""
    )
    connection.execute(
        """INSERT INTO orders
        (id, user_id, restaurant_id, status, subtotal, delivery_fee, tax, total,
         currency, created_at, updated_at)
        VALUES ('o1', ?, 'R001', 'pending', 10, 0, 0, 10, 'INR', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)""",
        (owner_id,),
    )
    connection.commit()
    connection.close()

    command.upgrade(config, "20261224_02")

    connection = sqlite3.connect(database_path)
    assert connection.execute("SELECT status FROM orders WHERE id = 'o1'").fetchone()[0] == "PLACED"
    status_column = next(row for row in connection.execute("PRAGMA table_info(orders)") if row[1] == "status")
    assert status_column[4] == "'PLACED'"
    connection.execute(
        """INSERT INTO orders
        (id, user_id, restaurant_id, subtotal, delivery_fee, tax, total, currency,
         created_at, updated_at)
        VALUES ('o2', ?, 'R001', 5, 0, 0, 5, 'INR', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)""",
        (other_owner_id,),
    )
    assert connection.execute("SELECT status FROM orders WHERE id = 'o2'").fetchone()[0] == "PLACED"
    connection.execute("UPDATE orders SET status = 'DELIVERED' WHERE id = 'o1'")
    connection.commit()
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute("UPDATE orders SET status = 'pending' WHERE id = 'o1'")
    connection.close()


def test_alembic_url_resolution_fails_clearly_when_missing(tmp_path, monkeypatch) -> None:
    from backend.app.config import get_database_url

    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="DATABASE_URL is required for Alembic"):
        get_database_url(env_file=tmp_path / "empty.env")


def test_alembic_url_resolution_uses_backend_env_file_and_environment_precedence(
    tmp_path, monkeypatch
) -> None:
    from backend.app.config import get_database_url

    env_file = tmp_path / ".env"
    env_file.write_text("DATABASE_URL=sqlite:///from_dot_env.db\n", encoding="utf-8")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert get_database_url(env_file=env_file) == "sqlite:///from_dot_env.db"

    monkeypatch.setenv("DATABASE_URL", "sqlite:///from_process_env.db")
    assert get_database_url(env_file=env_file) == "sqlite:///from_process_env.db"
