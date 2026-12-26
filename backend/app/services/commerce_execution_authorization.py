"""Transactional Commerce authorization for signed chat execution grants."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from backend.app.config import Settings
from backend.app.models import (
    ConversationExecutionFence,
    ConversationSession,
    ConversationSessionTurnClaim,
    ConversationTurn,
)
from backend.app.services.execution_grants import (
    ExecutionGrantError,
    VerifiedExecutionGrant,
    verify_execution_grant,
)


class CartExecutionGrantDenied(PermissionError):
    """A protected cart write lacks a valid, currently active execution grant."""


def verify_cart_execution_grant(
    token: str | None,
    *,
    user_id: UUID,
    settings: Settings,
    required: bool = True,
) -> VerifiedExecutionGrant | None:
    """Verify a supplied token and bind it to authenticated customer identity."""
    if token is None:
        if required:
            raise CartExecutionGrantDenied("Execution authorization is required.")
        return None
    try:
        claims = verify_execution_grant(token, settings=settings)
    except ExecutionGrantError:
        raise CartExecutionGrantDenied("Execution authorization is invalid or expired.") from None
    if claims.user_id != user_id:
        raise CartExecutionGrantDenied("Execution authorization is invalid or expired.")
    return claims


def authorize_cart_mutation_in_transaction(
    db: Session,
    *,
    user_id: UUID,
    claims: VerifiedExecutionGrant,
) -> None:
    """Lock and validate the authoritative fence in the cart write transaction.

    Lock order matches the existing lifecycle: session -> turn -> fence for
    session-scoped executions, and turn -> fence for turn-scoped executions.
    PostgreSQL takes row locks. SQLite obtains its single-writer reservation with
    a conditional no-op UPDATE before reading authorization state; busy/snapshot
    failures propagate so the caller can roll the whole request back.
    The caller owns commit/rollback, and must keep this transaction limited to
    local Commerce database work.
    """
    if not db.in_transaction():
        raise CartExecutionGrantDenied("Execution authorization is unavailable.")
    if claims.user_id != user_id or claims.generation < 1:
        raise CartExecutionGrantDenied("Execution authorization is invalid or expired.")

    dialect = db.get_bind().dialect.name
    if claims.session_id is not None:
        if (
            claims.generation_scope_kind != "SESSION"
            or claims.generation_scope_id != claims.session_id
        ):
            raise CartExecutionGrantDenied("Execution authorization is invalid or expired.")
        if dialect == "postgresql":
            session_generation = db.scalar(
                select(ConversationSession.execution_generation)
                .where(
                    ConversationSession.id == claims.session_id,
                    ConversationSession.user_id == user_id,
                )
                .with_for_update()
            )
        elif dialect == "sqlite":
            locked = db.execute(
                update(ConversationSession)
                .where(
                    ConversationSession.id == claims.session_id,
                    ConversationSession.user_id == user_id,
                )
                .values(execution_generation=ConversationSession.execution_generation)
            )
            session_generation = (
                db.scalar(
                    select(ConversationSession.execution_generation).where(
                        ConversationSession.id == claims.session_id,
                        ConversationSession.user_id == user_id,
                    )
                )
                if locked.rowcount == 1
                else None
            )
        else:
            raise CartExecutionGrantDenied("Execution authorization is unavailable.")
        if session_generation != claims.generation:
            raise CartExecutionGrantDenied("Execution authorization is invalid or expired.")
    else:
        if (
            claims.generation_scope_kind != "TURN"
            or claims.generation_scope_id != claims.turn_id
        ):
            raise CartExecutionGrantDenied("Execution authorization is invalid or expired.")
        if dialect == "sqlite":
            locked = db.execute(
                update(ConversationTurn)
                .where(
                    ConversationTurn.id == claims.turn_id,
                    ConversationTurn.user_id == user_id,
                    ConversationTurn.session_id.is_(None),
                    ConversationTurn.status == "IN_PROGRESS",
                    ConversationTurn.execution_started_at.is_not(None),
                )
                .values(updated_at=ConversationTurn.updated_at)
            )
            if locked.rowcount != 1:
                raise CartExecutionGrantDenied("Execution authorization is invalid or expired.")
        elif dialect != "postgresql":
            raise CartExecutionGrantDenied("Execution authorization is unavailable.")

    turn_query = select(ConversationTurn).where(
        ConversationTurn.id == claims.turn_id,
        ConversationTurn.user_id == user_id,
        ConversationTurn.session_id == claims.session_id,
        ConversationTurn.status == "IN_PROGRESS",
        ConversationTurn.execution_started_at.is_not(None),
    )
    if dialect == "postgresql":
        turn_query = turn_query.with_for_update()
    turn = db.scalar(turn_query)
    if turn is None:
        raise CartExecutionGrantDenied("Execution authorization is invalid or expired.")

    if claims.session_id is not None:
        claim_turn_id = db.scalar(
            select(ConversationSessionTurnClaim.active_turn_id).where(
                ConversationSessionTurnClaim.session_id == claims.session_id,
                ConversationSessionTurnClaim.user_id == user_id,
                ConversationSessionTurnClaim.active_turn_id == claims.turn_id,
            )
        )
        if claim_turn_id != claims.turn_id:
            raise CartExecutionGrantDenied("Execution authorization is invalid or expired.")

    fence_query = select(ConversationExecutionFence.execution_id).where(
        ConversationExecutionFence.execution_id == claims.execution_id,
        ConversationExecutionFence.turn_id == claims.turn_id,
        ConversationExecutionFence.user_id == user_id,
        ConversationExecutionFence.session_id == claims.session_id,
        ConversationExecutionFence.generation_scope_kind == claims.generation_scope_kind,
        ConversationExecutionFence.generation_scope_id == claims.generation_scope_id,
        ConversationExecutionFence.generation == claims.generation,
        ConversationExecutionFence.state == "ACTIVE",
    )
    if dialect == "postgresql":
        fence_query = fence_query.with_for_update()
    active_execution_id = db.scalar(fence_query)
    if active_execution_id != claims.execution_id:
        raise CartExecutionGrantDenied("Execution authorization is invalid or expired.")
