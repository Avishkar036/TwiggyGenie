"""Unit tests for deterministic order status and ETA simulation."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

from backend.app.services.order_simulator import (
    advance_order_once,
    order_eta_minutes,
    travel_time_minutes,
)


def _simulated_order(status: str = "PLACED") -> SimpleNamespace:
    now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
    restaurant = SimpleNamespace(lat=Decimal("0"), lng=Decimal("0"))
    items = [
        SimpleNamespace(dish=SimpleNamespace(prep_minutes=10)),
        SimpleNamespace(dish=SimpleNamespace(prep_minutes=7)),
    ]
    return SimpleNamespace(
        status=status,
        created_at=now,
        updated_at=now,
        restaurant=restaurant,
        delivery_address_snapshot={
            "latitude": "0",
            "longitude": "0.1",
            "preparation_minutes": 10,
        },
        items=items,
    )


def test_travel_time_uses_documented_haversine_speed_and_detour_assumptions() -> None:
    assert travel_time_minutes(0, 0, 0, 0) == 0
    # 0.1 longitude degrees at the equator is roughly 11.1 km; with a
    # 1.3 road factor and 25 km/h assumption, this rounds up to 35 minutes.
    assert travel_time_minutes(0, 0, 0, 0.1) == 35


def test_eta_is_snapshotted_preparation_plus_travel_time() -> None:
    order = _simulated_order()
    assert order_eta_minutes(order) == 45


def test_eta_means_remaining_time_for_in_progress_orders() -> None:
    order = _simulated_order(status="PREPARING")
    assert order_eta_minutes(order, now=order.updated_at + timedelta(minutes=5)) == 40
    order.status = "OUT_FOR_DELIVERY"
    assert order_eta_minutes(order, now=order.updated_at + timedelta(minutes=10)) == 25


def test_terminal_orders_have_no_eta() -> None:
    order = _simulated_order(status="CANCELLED")
    assert order_eta_minutes(order) is None
    order.status = "DELIVERED"
    assert order_eta_minutes(order) is None


def test_progression_is_one_due_transition_per_run_and_is_repeatable() -> None:
    order = _simulated_order()
    placed_at = order.created_at
    assert advance_order_once(order, now=placed_at)
    assert order.status == "ACCEPTED"
    assert advance_order_once(order, now=placed_at)
    assert order.status == "PREPARING"
    assert not advance_order_once(order, now=placed_at)
    assert order.status == "PREPARING"

    prep_complete = placed_at + timedelta(minutes=10)
    assert advance_order_once(order, now=prep_complete)
    assert order.status == "OUT_FOR_DELIVERY"
    assert not advance_order_once(order, now=prep_complete + timedelta(minutes=34))
    assert advance_order_once(order, now=prep_complete + timedelta(minutes=35))
    assert order.status == "DELIVERED"
    assert not advance_order_once(order, now=prep_complete + timedelta(days=1))


def test_preparation_transition_uses_the_injected_clock_consistently() -> None:
    order = _simulated_order(status="PREPARING")
    fixed_now = datetime(2001, 1, 1, 12, 0, tzinfo=UTC)
    order.created_at = fixed_now - timedelta(hours=1)
    order.updated_at = fixed_now

    assert not advance_order_once(order, now=fixed_now)
    assert order.status == "PREPARING"
    assert advance_order_once(order, now=fixed_now + timedelta(minutes=10))
    assert order.status == "OUT_FOR_DELIVERY"


def test_cancelled_order_never_progresses() -> None:
    order = _simulated_order(status="CANCELLED")
    original_updated_at = order.updated_at
    assert not advance_order_once(order, now=order.created_at + timedelta(days=10))
    assert order.status == "CANCELLED"
    assert order.updated_at == original_updated_at


def test_legacy_order_without_delivery_coordinates_has_no_eta_or_delivery_transition() -> None:
    order = _simulated_order(status="PREPARING")
    order.delivery_address_snapshot = None
    assert order_eta_minutes(order) is None
    assert not advance_order_once(order, now=order.updated_at + timedelta(days=1))
    assert order.status == "PREPARING"
