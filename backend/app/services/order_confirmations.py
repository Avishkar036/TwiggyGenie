"""Atomic confirmation validation and consumption primitives."""

from datetime import UTC, datetime
import hashlib
import json
from uuid import UUID

from sqlalchemy import update
from sqlalchemy.orm import Session

from backend.app.models import Cart, OrderConfirmation


def cart_snapshot_hash(snapshot: dict[str, object]) -> str:
    """Return a stable SHA-256 digest for JSON-compatible cart snapshot data."""
    serialized = json.dumps(
        snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def issue_confirmation(
    session: Session,
    *,
    user_id: UUID,
    cart: Cart,
    cart_snapshot: dict[str, object],
    expires_at: datetime,
    now: datetime | None = None,
) -> OrderConfirmation:
    """Create a backend-owned confirmation for a persisted user's current cart."""
    checked_at = now or datetime.now(UTC)
    if cart.id is None or cart.version is None or cart.user_id is None:
        raise ValueError("cart must be persisted before issuing a confirmation")
    if cart.user_id != user_id:
        raise ValueError("confirmation user must own the cart")
    if expires_at.tzinfo is None or expires_at <= checked_at:
        raise ValueError("confirmation expiry must be a future timezone-aware datetime")

    confirmation = OrderConfirmation(
        user_id=user_id,
        cart=cart,
        cart_version_snapshot=cart.version,
        cart_snapshot=cart_snapshot,
        cart_snapshot_hash=cart_snapshot_hash(cart_snapshot),
        expires_at=expires_at,
    )
    session.add(confirmation)
    return confirmation


def consume_confirmation(
    session: Session,
    *,
    confirmation_id: UUID,
    user_id: UUID,
    cart_id: UUID,
    current_cart_version: int,
    current_snapshot_hash: str,
    now: datetime | None = None,
) -> bool:
    """Atomically consume a matching, unexpired, unused confirmation.

    The caller supplies the current version and a freshly computed snapshot hash.
    The conditional UPDATE makes concurrent attempts single-winner; the caller owns
    transaction commit/rollback. This does not create or place an order.
    """
    checked_at = now or datetime.now(UTC)
    statement = (
        update(OrderConfirmation)
        .where(
            OrderConfirmation.id == confirmation_id,
            OrderConfirmation.user_id == user_id,
            OrderConfirmation.cart_id == cart_id,
            OrderConfirmation.cart_version_snapshot == current_cart_version,
            OrderConfirmation.cart_snapshot_hash == current_snapshot_hash,
            OrderConfirmation.expires_at > checked_at,
            OrderConfirmation.consumed_at.is_(None),
        )
        .values(consumed_at=checked_at)
        .execution_options(synchronize_session=False)
    )
    result = session.execute(statement)
    return result.rowcount == 1
