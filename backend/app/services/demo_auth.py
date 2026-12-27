"""Durable failed-attempt accounting for restricted demo authentication."""

import hmac
from datetime import UTC, datetime, timedelta
from hashlib import sha256

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from backend.app.models import DemoAuthRateLimit


def global_bucket_key(verifier: str) -> str:
    """Return one opaque durable bucket key for this configured demo verifier.

    Render's caller IP is proxy-dependent. A global bucket avoids trusting
    forwarded headers or treating a proxy address as an individual visitor.
    """
    return hmac.new(verifier.encode("ascii"), b"twiggy-demo-auth-global-failures", sha256).hexdigest()


def lock_rate_limit_bucket(
    db: Session, bucket_key: str, now: datetime, window_seconds: int
) -> DemoAuthRateLimit:
    """Create-or-lock a counter row; callers must hold a transaction."""
    values = {"bucket_key": bucket_key, "window_started_at": now, "failed_attempts": 0}
    dialect = db.get_bind().dialect.name
    if dialect == "postgresql":
        statement = pg_insert(DemoAuthRateLimit).values(**values).on_conflict_do_nothing(
            index_elements=[DemoAuthRateLimit.bucket_key]
        )
    elif dialect == "sqlite":
        statement = sqlite_insert(DemoAuthRateLimit).values(**values).on_conflict_do_nothing(
            index_elements=[DemoAuthRateLimit.bucket_key]
        )
    else:
        raise RuntimeError("Demo authentication rate limiting requires PostgreSQL or SQLite")
    db.execute(statement)
    row = db.scalar(
        select(DemoAuthRateLimit)
        .where(DemoAuthRateLimit.bucket_key == bucket_key)
        .with_for_update()
    )
    if row is None:
        raise RuntimeError("Demo authentication rate-limit state is unavailable")

    started_at = row.window_started_at
    if started_at.tzinfo is None:
        started_at = started_at.replace(tzinfo=UTC)
    if now >= started_at + timedelta(seconds=window_seconds):
        row.window_started_at = now
        row.failed_attempts = 0
    return row
