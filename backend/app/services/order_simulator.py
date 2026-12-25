"""Deterministic, polling-driven order status and ETA simulation."""

from datetime import UTC, datetime, timedelta
from math import asin, ceil, cos, radians, sin, sqrt
from typing import Any

from backend.app.models import Order

# Travel uses straight-line distance expanded by a 1.3 road-detour factor,
# then divided by an assumed average urban delivery speed of 25 km/h.
ROAD_DETOUR_FACTOR = 1.3
AVERAGE_DELIVERY_SPEED_KMH = 25.0


def _as_utc(value: datetime) -> datetime:
    """Normalize SQLite's naive timestamps and aware database timestamps to UTC."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def travel_time_minutes(
    origin_latitude: float,
    origin_longitude: float,
    destination_latitude: float,
    destination_longitude: float,
) -> int:
    """Estimate travel minutes from haversine distance and documented assumptions."""
    lat1, lon1, lat2, lon2 = map(
        radians,
        (origin_latitude, origin_longitude, destination_latitude, destination_longitude),
    )
    delta_latitude = lat2 - lat1
    delta_longitude = lon2 - lon1
    haversine = (
        sin(delta_latitude / 2) ** 2
        + cos(lat1) * cos(lat2) * sin(delta_longitude / 2) ** 2
    )
    distance_km = 6371.0088 * 2 * asin(sqrt(min(1.0, haversine)))
    if distance_km == 0:
        return 0
    road_distance_km = distance_km * ROAD_DETOUR_FACTOR
    return ceil(road_distance_km / AVERAGE_DELIVERY_SPEED_KMH * 60)
def order_eta_minutes(order: Order, *, now: datetime | None = None) -> int | None:
    """Return remaining estimated minutes; terminal or coordinate-less orders have no ETA."""
    if order.status in {"CANCELLED", "DELIVERED"}:
        return None
    destination: dict[str, Any] | None = order.delivery_address_snapshot
    if not destination:
        return None
    try:
        latitude = float(destination["latitude"])
        longitude = float(destination["longitude"])
    except (KeyError, TypeError, ValueError):
        return None

    prep_snapshot = destination.get("preparation_minutes")
    if isinstance(prep_snapshot, int) and prep_snapshot > 0:
        preparation_minutes = prep_snapshot
    else:
        preparation_minutes = max(
            (item.dish.prep_minutes for item in order.items if item.dish is not None),
            default=0,
        )

    travel_minutes = travel_time_minutes(
        float(order.restaurant.lat),
        float(order.restaurant.lng),
        latitude,
        longitude,
    )
    if order.status in {"PLACED", "ACCEPTED"}:
        return preparation_minutes + travel_minutes

    checked_at = _as_utc(now or datetime.now(UTC))
    elapsed_seconds = max(0.0, (checked_at - _as_utc(order.updated_at)).total_seconds())
    elapsed_minutes = elapsed_seconds / 60
    if order.status == "PREPARING":
        remaining_preparation = max(0, ceil(preparation_minutes - elapsed_minutes))
        return remaining_preparation + travel_minutes
    if order.status == "OUT_FOR_DELIVERY":
        return max(0, ceil(travel_minutes - elapsed_minutes))
    return preparation_minutes + travel_minutes


def advance_order_once(order: Order, *, now: datetime | None = None) -> bool:
    """Advance at most one due lifecycle state; return whether status changed.

    ACCEPTED follows PLACED on the first simulator tick and PREPARING follows on
    the next tick. Preparation and travel durations gate the last two transitions.
    The caller persists the mutation in its transaction.
    """
    checked_at = _as_utc(now or datetime.now(UTC))
    if order.status in {"CANCELLED", "DELIVERED"}:
        return False

    if order.status == "PLACED":
        if checked_at < _as_utc(order.created_at):
            return False
        next_status = "ACCEPTED"
    elif order.status == "ACCEPTED":
        next_status = "PREPARING"
    elif order.status == "PREPARING":
        preparation_minutes = order_eta_minutes(order, now=checked_at)
        if preparation_minutes is None:
            return False
        travel_minutes = travel_time_minutes(
            float(order.restaurant.lat),
            float(order.restaurant.lng),
            float(order.delivery_address_snapshot["latitude"]),
            float(order.delivery_address_snapshot["longitude"]),
        )
        prep_only_minutes = preparation_minutes - travel_minutes
        if checked_at < _as_utc(order.updated_at) + timedelta(minutes=prep_only_minutes):
            return False
        next_status = "OUT_FOR_DELIVERY"
    elif order.status == "OUT_FOR_DELIVERY":
        destination = order.delivery_address_snapshot
        if not destination:
            return False
        try:
            travel_minutes = travel_time_minutes(
                float(order.restaurant.lat),
                float(order.restaurant.lng),
                float(destination["latitude"]),
                float(destination["longitude"]),
            )
        except (KeyError, TypeError, ValueError):
            return False
        if checked_at < _as_utc(order.updated_at) + timedelta(minutes=travel_minutes):
            return False
        next_status = "DELIVERED"
    else:
        return False

    order.status = next_status
    order.updated_at = checked_at
    return True
