"""Validation, reservation, claim, and durable execution-fence services.

The fingerprint input is the canonical UTF-8 JSON object
``{"message": <exact validated message>, "session_id": <canonical UUID|null>}``,
serialized with sorted keys, no extra whitespace, and non-ASCII text preserved.

Transaction ownership is operation-specific. Claim/release operations, fence
activation, ``mark_conversation_turn_uncertain_and_revoke_fence``, and
``reconcile_conversation_turn`` require a clean SQLAlchemy Session; they own the
transaction they start, commit on success, and roll back on failure. Standalone
fence finish/revoke operations have the same ownership contract. Their
``*_in_transaction`` variants participate in the caller's active transaction and
never commit it.
If a caller already has a transaction, they raise before doing SQL and leave that
transaction untouched. Reservation/status mutators (``reserve_conversation_turn``,
``release_unstarted_conversation_turn``, and the legacy
``mark_conversation_turn_uncertain``)
commit internally without rejecting an existing transaction; their commit also commits
any unrelated pending work on the same Session. Callers should use a dedicated Session
and not mix that work. Reservation rolls back insert/commit failures, but its
read-side prechecks can reject before that rollback block and leave their read
transaction open. The release and uncertain-status mutators leave rollback of an
execution/commit exception to the caller (or Session close).
Read/validation helpers do not commit; callers own their read transaction lifecycle.
Existing-session chat claims bind atomically to the session version observed
before graph execution. New-session requests have no session claim until their
session exists.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from datetime import datetime, timezone
from uuid import UUID, uuid4

from sqlalchemy import and_, delete, exists, insert, inspect, or_, select, update
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from backend.app.models import (
    CompletedChatResponseSnapshot,
    ConversationExecutionFence,
    ConversationSession,
    ConversationSessionTurnClaim,
    ConversationTurn,
    ConversationTurnReconciliationAudit,
)

MAX_TURN_MESSAGE_CHARS = 20_000


class ConversationTurnError(RuntimeError):
    """Base class for safe turn-ledger validation and lookup failures."""


class ConversationTurnNotFound(ConversationTurnError):
    """No turn ledger row is visible to the requested authenticated user."""


class ConversationTurnFingerprintConflict(ConversationTurnError):
    """An idempotency key is already bound to a different validated request."""


class ConversationTurnAlreadyExists(ConversationTurnError):
    """A matching turn already exists and cannot be newly reserved."""


class InvalidConversationTurn(ConversationTurnError):
    """A turn key, request fingerprint input, or response snapshot is invalid."""


class ConversationSessionTurnClaimConflict(ConversationTurnError):
    """A session claim is already held or no longer matches the requested turn."""


class ConversationTurnExecutionStartConflict(ConversationTurnError):
    """A turn is not eligible for its one-time execution-start transition."""


class ConversationTurnReconciliationConflict(ConversationTurnError):
    """The requested turn status changed or has already been reconciled."""


class ConversationTurnTransactionOwnershipError(ConversationTurnError):
    """A claim operation was called with a caller-owned transaction already open."""


class ConversationExecutionFenceConflict(ConversationTurnError):
    """A fence identity is stale, mismatched, duplicated, or terminal."""


@dataclass(frozen=True)
class ConversationExecutionIdentity:
    """Server-issued identity returned only to trusted application code."""

    execution_id: UUID
    generation: int
    user_id: UUID
    turn_id: UUID
    session_id: UUID | None


def activate_conversation_execution_fence(
    db: Session,
    *,
    user_id: UUID,
    turn_id: UUID,
    expected_session_version: int | None,
) -> ConversationExecutionIdentity:
    """Atomically commit an execution fence and the legacy start marker.

    The operation owns one short transaction and requires a clean Session. For
    an existing session, the session counter increment is conditional on the
    exact owner/session/turn claim, eligible turn, and version observed by the
    request before claiming. For a new-session
    reservation, generation 1 is scoped to that unique turn ID. No network work
    is done here. Existing legacy execution markers have no fence and cannot be
    activated by this operation. If commit outcome is ambiguous, a caller must
    not retry activation or graph work; it must treat the turn as unresolved and
    inspect the exact fence through a fresh database session.
    """
    _require_clean_claim_session(db)
    now = datetime.now(timezone.utc)
    execution_id = uuid4()
    try:
        turn = db.scalar(select(ConversationTurn).where(
            ConversationTurn.id == turn_id,
            ConversationTurn.user_id == user_id,
        ))
        if turn is None:
            raise ConversationExecutionFenceConflict(
                "The conversation turn is not eligible for execution."
            )
        session_id = turn.session_id
        if turn.status != "IN_PROGRESS" or turn.execution_started_at is not None:
            raise ConversationExecutionFenceConflict(
                "The conversation turn is not eligible for execution."
            )

        if session_id is None:
            if expected_session_version is not None:
                raise ConversationExecutionFenceConflict(
                    "A new-session turn cannot use a session version."
                )
            generation = 1
            scope_kind = "TURN"
            scope_id = turn_id
        else:
            if (
                isinstance(expected_session_version, bool)
                or not isinstance(expected_session_version, int)
                or expected_session_version < 1
            ):
                raise ConversationExecutionFenceConflict(
                    "The expected conversation session version is invalid."
                )
            # Release and reconciliation take this same session-row write lock
            # before checking/deleting the claim. Holding it across activation
            # makes the claim predicate below authoritative at commit time.
            _serialize_session_fence_operations(
                db, user_id=user_id, session_id=session_id
            )
            claim_lookup = select(ConversationSessionTurnClaim.active_turn_id).where(
                ConversationSessionTurnClaim.session_id == session_id,
                ConversationSessionTurnClaim.user_id == user_id,
                ConversationSessionTurnClaim.active_turn_id == turn_id,
            )
            if db.get_bind().dialect.name == "postgresql":
                claim_lookup = claim_lookup.with_for_update()
            current_claim = db.scalar(claim_lookup)
            if current_claim != turn_id:
                raise ConversationExecutionFenceConflict(
                    "The conversation turn no longer owns the active session claim."
                )
            matching_claim = exists(select(1).where(
                ConversationSessionTurnClaim.session_id == session_id,
                ConversationSessionTurnClaim.user_id == user_id,
                ConversationSessionTurnClaim.active_turn_id == turn_id,
            ))
            matching_turn = exists(select(1).where(
                ConversationTurn.id == turn_id,
                ConversationTurn.session_id == session_id,
                ConversationTurn.user_id == user_id,
                ConversationTurn.status == "IN_PROGRESS",
                ConversationTurn.execution_started_at.is_(None),
            ))
            allocated = db.execute(
                update(ConversationSession)
                .where(
                    ConversationSession.id == session_id,
                    ConversationSession.user_id == user_id,
                    ConversationSession.version == expected_session_version,
                    matching_claim,
                    matching_turn,
                )
                .values(
                    execution_generation=ConversationSession.execution_generation + 1,
                    updated_at=now,
                )
            )
            if allocated.rowcount != 1:
                raise ConversationExecutionFenceConflict(
                    "The conversation turn has no matching active claim."
                )
            generation = db.scalar(select(ConversationSession.execution_generation).where(
                ConversationSession.id == session_id,
                ConversationSession.user_id == user_id,
            ))
            if not isinstance(generation, int) or generation < 1:
                raise ConversationExecutionFenceConflict(
                    "The conversation turn could not allocate an execution generation."
                )
            scope_kind = "SESSION"
            scope_id = session_id

        fence = ConversationExecutionFence(
            execution_id=execution_id,
            turn_id=turn_id,
            user_id=user_id,
            session_id=session_id,
            generation_scope_kind=scope_kind,
            generation_scope_id=scope_id,
            generation=generation,
            state="ACTIVE",
            created_at=now,
            updated_at=now,
        )
        db.add(fence)
        db.flush()

        eligible_claim = exists(select(1).where(
            ConversationSessionTurnClaim.session_id == ConversationTurn.session_id,
            ConversationSessionTurnClaim.user_id == user_id,
            ConversationSessionTurnClaim.active_turn_id == ConversationTurn.id,
        ))
        result = db.execute(
            update(ConversationTurn)
            .where(
                ConversationTurn.id == turn_id,
                ConversationTurn.user_id == user_id,
                ConversationTurn.status == "IN_PROGRESS",
                ConversationTurn.execution_started_at.is_(None),
                ConversationTurn.session_id.is_(session_id)
                if session_id is None
                else and_(
                    ConversationTurn.session_id == session_id,
                    eligible_claim,
                ),
            )
            .values(execution_started_at=now, updated_at=now)
        )
        if result.rowcount != 1:
            raise ConversationExecutionFenceConflict(
                "The conversation turn changed before execution could start."
            )
        db.commit()
        return ConversationExecutionIdentity(
            execution_id=execution_id,
            generation=generation,
            user_id=user_id,
            turn_id=turn_id,
            session_id=session_id,
        )
    except ConversationExecutionFenceConflict:
        db.rollback()
        raise
    except IntegrityError as exc:
        db.rollback()
        if _is_execution_fence_unique_violation(exc):
            raise ConversationExecutionFenceConflict(
                "The conversation turn already has an execution fence."
            ) from None
        raise
    except OperationalError as exc:
        db.rollback()
        original = exc.orig
        sqlite_errorname = getattr(original, "sqlite_errorname", None) or ""
        if sqlite_errorname.startswith(("SQLITE_BUSY", "SQLITE_LOCKED")):
            raise ConversationExecutionFenceConflict(
                "The conversation turn changed before execution could start."
            ) from None
        raise
    except Exception:
        db.rollback()
        raise


def validate_conversation_execution_fence(
    db: Session,
    *,
    user_id: UUID,
    turn_id: UUID,
    execution_id: UUID,
    generation: int,
    session_id: UUID | None,
) -> bool:
    """Check an exact owner/turn/session/generation identity is still ACTIVE."""
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
        return False
    return db.scalar(select(ConversationExecutionFence.execution_id).join(
        ConversationTurn,
        and_(
            ConversationTurn.id == ConversationExecutionFence.turn_id,
            ConversationTurn.user_id == ConversationExecutionFence.user_id,
        ),
    ).where(
        ConversationExecutionFence.execution_id == execution_id,
        ConversationExecutionFence.user_id == user_id,
        ConversationExecutionFence.turn_id == turn_id,
        (
            ConversationExecutionFence.session_id.is_(None)
            if session_id is None
            else ConversationExecutionFence.session_id == session_id
        ),
        ConversationExecutionFence.generation == generation,
        ConversationExecutionFence.state == "ACTIVE",
        ConversationTurn.status == "IN_PROGRESS",
    )) is not None


def revoke_conversation_execution_fence(
    db: Session,
    *,
    user_id: UUID,
    turn_id: UUID,
    execution_id: UUID,
    generation: int,
    session_id: UUID | None,
) -> bool:
    """Conditionally transition one exact ACTIVE fence to REVOKED and commit."""
    _require_clean_claim_session(db)
    try:
        changed = _transition_execution_fence(
            db, state="REVOKED", user_id=user_id, turn_id=turn_id,
            execution_id=execution_id, generation=generation, session_id=session_id,
        )
        db.commit()
        return changed
    except Exception:
        db.rollback()
        raise


def finish_conversation_execution_fence(
    db: Session,
    *,
    user_id: UUID,
    turn_id: UUID,
    execution_id: UUID,
    generation: int,
    session_id: UUID | None,
) -> bool:
    """Conditionally finish an exact ACTIVE fence for a completed turn."""
    _require_clean_claim_session(db)
    try:
        if db.scalar(select(ConversationTurn.id).where(
            ConversationTurn.id == turn_id,
            ConversationTurn.user_id == user_id,
            ConversationTurn.status == "COMPLETED",
        )) is None:
            raise ConversationExecutionFenceConflict(
                "Only a completed conversation turn can finish its execution fence."
            )
        changed = _transition_execution_fence(
            db, state="FINISHED", user_id=user_id, turn_id=turn_id,
            execution_id=execution_id, generation=generation, session_id=session_id,
        )
        db.commit()
        return changed
    except Exception:
        db.rollback()
        raise


def revoke_conversation_execution_fence_in_transaction(
    db: Session,
    *,
    user_id: UUID,
    turn_id: UUID,
    execution_id: UUID,
    generation: int,
    session_id: UUID | None,
) -> bool:
    """Revoke a fence inside a caller-owned reconciliation transaction."""
    if not db.in_transaction():
        raise ConversationTurnTransactionOwnershipError(
            "Fence revocation in a transaction requires an active transaction."
        )
    return _transition_execution_fence(
        db, state="REVOKED", user_id=user_id, turn_id=turn_id,
        execution_id=execution_id, generation=generation, session_id=session_id,
    )


def finish_conversation_execution_fence_in_transaction(
    db: Session,
    *,
    user_id: UUID,
    turn_id: UUID,
    execution_id: UUID,
    generation: int,
    session_id: UUID | None,
) -> bool:
    """Finish a fence inside a future atomic completion transaction."""
    if not db.in_transaction():
        raise ConversationTurnTransactionOwnershipError(
            "Fence completion in a transaction requires an active transaction."
        )
    return _transition_execution_fence(
        db, state="FINISHED", user_id=user_id, turn_id=turn_id,
        execution_id=execution_id, generation=generation, session_id=session_id,
    )


def _transition_execution_fence(
    db: Session,
    *,
    state: str,
    user_id: UUID,
    turn_id: UUID,
    execution_id: UUID,
    generation: int,
    session_id: UUID | None,
) -> bool:
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
        raise ConversationExecutionFenceConflict("The execution fence identity is invalid.")
    if state not in {"REVOKED", "FINISHED"}:
        raise ConversationExecutionFenceConflict("The execution fence transition is invalid.")
    predicates = [
        ConversationExecutionFence.execution_id == execution_id,
        ConversationExecutionFence.user_id == user_id,
        ConversationExecutionFence.turn_id == turn_id,
        (
            ConversationExecutionFence.session_id.is_(None)
            if session_id is None
            else ConversationExecutionFence.session_id == session_id
        ),
        ConversationExecutionFence.generation == generation,
        ConversationExecutionFence.state == "ACTIVE",
    ]
    if state == "FINISHED":
        predicates.append(exists(select(1).where(
            ConversationTurn.id == turn_id,
            ConversationTurn.user_id == user_id,
            ConversationTurn.status == "COMPLETED",
        )))
    changed = db.execute(
        update(ConversationExecutionFence)
        .where(*predicates)
        .values(state=state, updated_at=datetime.now(timezone.utc))
    )
    if changed.rowcount != 1:
        raise ConversationExecutionFenceConflict(
            "The execution fence is stale, mismatched, or terminal."
        )
    return True


def _is_execution_fence_unique_violation(error: IntegrityError) -> bool:
    original = error.orig
    constraint_name = getattr(getattr(original, "diag", None), "constraint_name", None)
    if constraint_name in {
        "uq_conversation_execution_fences_turn_id",
        "uq_conversation_execution_fences_scope_generation",
    }:
        return True
    if getattr(original, "sqlite_errorname", None) == "SQLITE_CONSTRAINT_UNIQUE":
        return "conversation_execution_fences" in str(original)
    return False


def canonicalize_idempotency_key(value: UUID | str) -> str:
    """Parse a client UUID and return its lowercase hyphenated canonical form."""
    try:
        parsed = value if isinstance(value, UUID) else UUID(value) if isinstance(value, str) else None
    except (ValueError, TypeError, AttributeError):
        parsed = None
    if parsed is None:
        raise InvalidConversationTurn("A valid idempotency key is required.")
    return str(parsed)


def _canonical_session_id(value: UUID | str | None) -> str | None:
    if value is None:
        return None
    try:
        parsed = value if isinstance(value, UUID) else UUID(value) if isinstance(value, str) else None
    except (ValueError, TypeError, AttributeError):
        parsed = None
    if parsed is None:
        raise InvalidConversationTurn("The conversation session identifier is invalid.")
    return str(parsed)


def fingerprint_chat_request(message: str, session_id: UUID | str | None = None) -> str:
    """Return a deterministic SHA-256 fingerprint without storing request text.

    The exact validated message is included, so whitespace and Unicode differences
    are payload differences. UUID spelling variants canonicalize to the same value.
    """
    if not isinstance(message, str) or not message.strip() or len(message) > MAX_TURN_MESSAGE_CHARS:
        raise InvalidConversationTurn("The chat message is invalid.")
    canonical = json.dumps(
        {"message": message, "session_id": _canonical_session_id(session_id)},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    try:
        encoded = canonical.encode("utf-8")
    except UnicodeEncodeError:
        raise InvalidConversationTurn("The chat message is invalid.") from None
    return hashlib.sha256(encoded).hexdigest()


def validate_completed_response(value: object) -> dict[str, object]:
    """Validate and canonicalize the minimal public chat response snapshot."""
    try:
        return CompletedChatResponseSnapshot.model_validate(value).model_dump(mode="json")
    except Exception:
        raise InvalidConversationTurn("The completed chat response is invalid.") from None


def load_conversation_turn(
    db: Session, *, user_id: UUID, idempotency_key: UUID | str
) -> ConversationTurn:
    """Load a turn only by authenticated owner and canonical idempotency key."""
    key = canonicalize_idempotency_key(idempotency_key)
    row = db.scalar(select(ConversationTurn).where(
        ConversationTurn.user_id == user_id,
        ConversationTurn.idempotency_key == key,
    ))
    if row is None:
        raise ConversationTurnNotFound("Conversation turn was not found.")
    return _validate_loaded_conversation_turn(db, row, user_id=user_id)


def _validate_loaded_conversation_turn(
    db: Session, row: ConversationTurn, *, user_id: UUID
) -> ConversationTurn:
    """Validate stored turn invariants after a caller has selected the row."""
    validate_turn_session_owner(db, user_id=user_id, session_id=row.session_id)
    if (
        row.status not in {"IN_PROGRESS", "COMPLETED", "UNCERTAIN", "RECONCILED"}
        or re.fullmatch(r"[0-9a-f]{64}", row.request_fingerprint or "") is None
    ):
        raise InvalidConversationTurn("The stored conversation turn is invalid.")
    if row.status == "COMPLETED":
        if row.session_id is None or row.completed_response is None:
            raise InvalidConversationTurn("The stored conversation turn is invalid.")
        response = validate_completed_response(row.completed_response)
        if response["session_id"] != str(row.session_id):
            raise InvalidConversationTurn("The stored conversation turn is invalid.")
    elif row.completed_response is not None:
        raise InvalidConversationTurn("The stored conversation turn is invalid.")
    return row


def validate_turn_session_owner(
    db: Session, *, user_id: UUID, session_id: UUID | None
) -> None:
    """Fail closed unless a non-null turn session belongs to the same owner."""
    if session_id is None:
        return
    owned = db.scalar(select(ConversationSession.id).where(
        ConversationSession.id == session_id,
        ConversationSession.user_id == user_id,
    ))
    if owned is None:
        raise InvalidConversationTurn("The conversation session is invalid for this turn.")


def _raise_existing_turn_if_present(
    db: Session, *, user_id: UUID, idempotency_key: str, request_fingerprint: str
) -> None:
    existing = db.scalar(select(ConversationTurn).where(
        ConversationTurn.user_id == user_id,
        ConversationTurn.idempotency_key == idempotency_key,
    ))
    if existing is None:
        return
    if existing.request_fingerprint != request_fingerprint:
        raise ConversationTurnFingerprintConflict(
            "This idempotency key is already associated with a different request."
        )
    raise ConversationTurnAlreadyExists("This request is already in progress or has completed.")


def ensure_idempotency_key_available(
    db: Session,
    *,
    user_id: UUID,
    idempotency_key: UUID | str,
    request_fingerprint: str,
) -> None:
    """Reject owner-visible key reuse before validating other request resources."""
    key = canonicalize_idempotency_key(idempotency_key)
    if not isinstance(request_fingerprint, str) or re.fullmatch(r"[0-9a-f]{64}", request_fingerprint) is None:
        raise InvalidConversationTurn("The request fingerprint is invalid.")
    _raise_existing_turn_if_present(
        db, user_id=user_id, idempotency_key=key, request_fingerprint=request_fingerprint
    )


def _is_idempotency_unique_violation(error: IntegrityError) -> bool:
    """Recognize only the ledger's owner/key uniqueness race."""
    original = error.orig
    constraint_name = getattr(getattr(original, "diag", None), "constraint_name", None)
    if constraint_name == "idempotency_key_per_user":
        return True
    if getattr(original, "sqlite_errorname", None) == "SQLITE_CONSTRAINT_UNIQUE":
        return (
            "conversation_turns.user_id, conversation_turns.idempotency_key"
            in str(original)
        )
    return False


def reserve_conversation_turn(
    db: Session,
    *,
    user_id: UUID,
    idempotency_key: UUID | str,
    request_fingerprint: str,
    session_id: UUID | None,
) -> ConversationTurn:
    """Commit one IN_PROGRESS turn before any external/model execution.

    Duplicate requests never reserve or execute. A uniqueness race is accepted as
    a duplicate only when the dialect identifies this exact owner/key constraint;
    unrelated IntegrityError instances propagate unchanged.
    """
    key = canonicalize_idempotency_key(idempotency_key)
    if not isinstance(request_fingerprint, str) or re.fullmatch(r"[0-9a-f]{64}", request_fingerprint) is None:
        raise InvalidConversationTurn("The request fingerprint is invalid.")
    ensure_idempotency_key_available(
        db, user_id=user_id, idempotency_key=key, request_fingerprint=request_fingerprint
    )
    validate_turn_session_owner(db, user_id=user_id, session_id=session_id)
    turn = ConversationTurn(
        user_id=user_id,
        idempotency_key=key,
        request_fingerprint=request_fingerprint,
        session_id=session_id,
        status="IN_PROGRESS",
    )
    try:
        db.add(turn)
        db.flush()
        db.commit()
        return turn
    except IntegrityError as exc:
        db.rollback()
        if not _is_idempotency_unique_violation(exc):
            raise
        _raise_existing_turn_if_present(
            db, user_id=user_id, idempotency_key=key, request_fingerprint=request_fingerprint
        )
        # The unique violation was diagnosed, but no owner-visible winner exists.
        # Preserve the original database error rather than masking an unrelated race.
        raise exc
    except Exception:
        db.rollback()
        raise


def release_unstarted_conversation_turn(db: Session, *, turn_id: UUID, user_id: UUID) -> None:
    """Delete a reservation only when graph execution never began."""
    db.execute(delete(ConversationTurn).where(
        ConversationTurn.id == turn_id,
        ConversationTurn.user_id == user_id,
        ConversationTurn.status == "IN_PROGRESS",
        ConversationTurn.execution_started_at.is_(None),
    ))
    db.commit()


def mark_conversation_turn_uncertain(db: Session, *, turn_id: UUID, user_id: UUID) -> None:
    """Record an execution that started but could not be durably finalized."""
    db.execute(update(ConversationTurn).where(
        ConversationTurn.id == turn_id,
        ConversationTurn.user_id == user_id,
        ConversationTurn.status == "IN_PROGRESS",
    ).values(status="UNCERTAIN"))
    db.commit()


def mark_conversation_turn_uncertain_and_revoke_fence(
    db: Session,
    *,
    user_id: UUID,
    turn_id: UUID,
    execution_identity: ConversationExecutionIdentity | None = None,
) -> None:
    """Atomically mark a started/ambiguous turn UNCERTAIN and revoke its fence.

    The operation owns a short transaction and requires a clean Session. For
    existing-session turns it takes the session-row serialization point used by
    fence activation and claim release. It keeps the session claim in place.
    ``execution_identity`` is supplied after a known activation; when activation
    commit acknowledgement was ambiguous, the active fence is looked up by the
    exact owner and turn and then transitioned using its stored full identity.
    A missing fence is allowed only for that ambiguous-activation case: the
    idempotency row is still made non-replayable as UNCERTAIN. No graph work is
    started by this service.
    """
    _require_clean_claim_session(db)
    try:
        turn = db.scalar(select(ConversationTurn).where(
            ConversationTurn.id == turn_id,
            ConversationTurn.user_id == user_id,
            ConversationTurn.status == "IN_PROGRESS",
        ))
        if turn is None:
            raise ConversationExecutionFenceConflict(
                "The conversation turn is no longer eligible for uncertainty handling."
            )
        session_id = turn.session_id
        if session_id is not None:
            _serialize_session_fence_operations(
                db, user_id=user_id, session_id=session_id
            )

        changed = db.execute(
            update(ConversationTurn)
            .where(
                ConversationTurn.id == turn_id,
                ConversationTurn.user_id == user_id,
                ConversationTurn.status == "IN_PROGRESS",
            )
            .values(status="UNCERTAIN", updated_at=datetime.now(timezone.utc))
        )
        if changed.rowcount != 1:
            raise ConversationExecutionFenceConflict(
                "The conversation turn changed during uncertainty handling."
            )

        active_fence = db.execute(select(
            ConversationExecutionFence.execution_id,
            ConversationExecutionFence.generation,
            ConversationExecutionFence.session_id,
        ).where(
            ConversationExecutionFence.turn_id == turn_id,
            ConversationExecutionFence.user_id == user_id,
            ConversationExecutionFence.state == "ACTIVE",
        )).one_or_none()
        if execution_identity is not None:
            if active_fence is None or (
                active_fence.execution_id != execution_identity.execution_id
                or active_fence.generation != execution_identity.generation
                or active_fence.session_id != execution_identity.session_id
                or execution_identity.user_id != user_id
                or execution_identity.turn_id != turn_id
            ):
                raise ConversationExecutionFenceConflict(
                    "The execution fence no longer matches the turn."
                )
        if active_fence is not None:
            _transition_execution_fence(
                db,
                state="REVOKED",
                user_id=user_id,
                turn_id=turn_id,
                execution_id=active_fence.execution_id,
                generation=active_fence.generation,
                session_id=active_fence.session_id,
            )
        db.commit()
    except Exception:
        db.rollback()
        raise


def mark_conversation_turn_execution_started(
    db: Session, *, turn_id: UUID, user_id: UUID
) -> datetime:
    """Commit the one-time execution boundary before any graph or MCP call.

    This operation requires a clean Session and owns its short transaction. Its
    single conditional UPDATE verifies owner, exact turn, IN_PROGRESS status,
    an unset marker, and the matching active claim for existing-session turns.
    A null-session turn is eligible from its owner-scoped reservation alone.
    The committed UTC marker means execution was authorized to begin, not that
    an MCP operation occurred. If the outcome of this commit is ambiguous, the
    caller must treat the turn as potentially executed.
    """
    _require_clean_claim_session(db)
    started_at = datetime.now(timezone.utc)
    matching_claim = exists(
        select(1).where(
            ConversationSessionTurnClaim.session_id == ConversationTurn.session_id,
            ConversationSessionTurnClaim.user_id == user_id,
            ConversationSessionTurnClaim.active_turn_id == ConversationTurn.id,
        )
    )
    try:
        result = db.execute(
            update(ConversationTurn)
            .where(
                ConversationTurn.id == turn_id,
                ConversationTurn.user_id == user_id,
                ConversationTurn.status == "IN_PROGRESS",
                ConversationTurn.execution_started_at.is_(None),
                or_(ConversationTurn.session_id.is_(None), matching_claim),
            )
            .values(execution_started_at=started_at, updated_at=started_at)
        )
        if result.rowcount != 1:
            raise ConversationTurnExecutionStartConflict(
                "The conversation turn is not eligible to start execution."
            )
        db.commit()
        return started_at
    except ConversationTurnExecutionStartConflict:
        db.rollback()
        raise
    except Exception:
        db.rollback()
        raise


def reconcile_conversation_turn(
    db: Session,
    *,
    user_id: UUID,
    turn_id: UUID,
    expected_status: str,
    operator_id: str,
    reason_code: str,
    evidence_reference: str,
) -> ConversationTurnReconciliationAudit:
    """Close one unresolved turn without asserting or replaying Commerce work.

    This is an internal service operation for a trusted operator-facing caller;
    no chat/model input grants this authority. It requires a clean Session and
    owns one transaction. A conditional UPDATE changes only the exact owner's
    expected IN_PROGRESS/UNCERTAIN row; the matching claim deletion, immutable
    audit insert, and status change commit together. Any failure rolls all of
    them back. A claim for another turn is never deleted.

    ``reason_code`` and ``evidence_reference`` are bounded identifiers, not
    free-form prompts or payloads. The status means only that an operator closed
    an unresolved record; it does not mean a Commerce action succeeded or was
    undone.
    """
    if not isinstance(expected_status, str) or expected_status not in {"IN_PROGRESS", "UNCERTAIN"}:
        raise InvalidConversationTurn("The expected reconciliation status is invalid.")
    if (
        not isinstance(operator_id, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._@-]{0,127}", operator_id) is None
        or not isinstance(reason_code, str)
        or re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", reason_code) is None
        or not isinstance(evidence_reference, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", evidence_reference) is None
    ):
        raise InvalidConversationTurn("Reconciliation metadata is invalid.")

    _require_clean_claim_session(db)
    reconciled_at = datetime.now(timezone.utc)
    try:
        # Fence activation serializes on the session row before it can insert an
        # ACTIVE fence. Take the same row-write serialization point before
        # changing status or releasing the claim. If activation wins, this
        # transaction observes and revokes its fence; if reconciliation wins,
        # activation's conditional claim/status checks fail after this commits.
        session_id = db.scalar(select(ConversationTurn.session_id).where(
            ConversationTurn.id == turn_id,
            ConversationTurn.user_id == user_id,
        ))
        if session_id is not None and _execution_fence_table_exists(db):
            _serialize_session_fence_operations(
                db, user_id=user_id, session_id=session_id
            )

        # The conditional UPDATE is the atomic compare-and-set. A same-transaction
        # read after a successful write obtains the preserved session ID without
        # relying on dialect-specific UPDATE RETURNING support. expected_status
        # is the recorded prior status because it is part of the UPDATE predicate.
        result = db.execute(
            update(ConversationTurn)
            .where(
                ConversationTurn.id == turn_id,
                ConversationTurn.user_id == user_id,
                ConversationTurn.status == expected_status,
                ConversationTurn.completed_response.is_(None),
            )
            .values(status="RECONCILED", updated_at=reconciled_at)
        )
        if result.rowcount != 1:
            owner_visible = db.scalar(select(ConversationTurn.id).where(
                ConversationTurn.id == turn_id,
                ConversationTurn.user_id == user_id,
            ))
            if owner_visible is None:
                raise ConversationTurnNotFound("Conversation turn was not found.")
            raise ConversationTurnReconciliationConflict(
                "The conversation turn is no longer eligible for reconciliation."
            )

        active_fence = None
        # Revision 08 is additive and may not yet be applied in a deployment
        # still using the original reconciliation service schema.
        if inspect(db.get_bind()).has_table("conversation_execution_fences"):
            active_fence = db.execute(select(
                ConversationExecutionFence.execution_id,
                ConversationExecutionFence.generation,
                ConversationExecutionFence.session_id,
            ).where(
                ConversationExecutionFence.turn_id == turn_id,
                ConversationExecutionFence.user_id == user_id,
                ConversationExecutionFence.state == "ACTIVE",
            )).one_or_none()
        if active_fence is not None:
            _transition_execution_fence(
                db,
                state="REVOKED",
                user_id=user_id,
                turn_id=turn_id,
                execution_id=active_fence.execution_id,
                generation=active_fence.generation,
                session_id=active_fence.session_id,
            )

        session_id = db.scalar(select(ConversationTurn.session_id).where(
            ConversationTurn.id == turn_id,
            ConversationTurn.user_id == user_id,
            ConversationTurn.status == "RECONCILED",
        ))
        if session_id is not None:
            db.execute(delete(ConversationSessionTurnClaim).where(
                ConversationSessionTurnClaim.session_id == session_id,
                ConversationSessionTurnClaim.user_id == user_id,
                ConversationSessionTurnClaim.active_turn_id == turn_id,
            ))

        audit = ConversationTurnReconciliationAudit(
            turn_id=turn_id,
            operator_id=operator_id,
            reconciled_at=reconciled_at,
            reason_code=reason_code,
            evidence_reference=evidence_reference,
            prior_status=expected_status,
        )
        db.add(audit)
        db.flush()
        db.commit()
        return audit
    except (ConversationTurnNotFound, ConversationTurnReconciliationConflict):
        db.rollback()
        raise
    except OperationalError as exc:
        db.rollback()
        original = exc.orig
        sqlite_errorname = getattr(original, "sqlite_errorname", None) or ""
        if sqlite_errorname.startswith(("SQLITE_BUSY", "SQLITE_LOCKED")):
            raise ConversationTurnReconciliationConflict(
                "The conversation turn changed during reconciliation."
            ) from None
        raise
    except Exception:
        db.rollback()
        raise


def load_conversation_turn_for_request(
    db: Session,
    *,
    user_id: UUID,
    idempotency_key: UUID | str,
    request_fingerprint: str,
) -> ConversationTurn:
    """Load an existing owner-scoped turn and bind key reuse to one payload.

    This does not reserve a missing key or mutate a found turn. It validates the
    snapshot for completed rows; the authenticated route decides whether to replay
    that response or return a conflict for an in-progress/uncertain turn. A missing
    row stays indistinguishable from a key owned by another user.
    """
    if not isinstance(request_fingerprint, str) or re.fullmatch(r"[0-9a-f]{64}", request_fingerprint) is None:
        raise InvalidConversationTurn("The request fingerprint is invalid.")
    key = canonicalize_idempotency_key(idempotency_key)
    row = db.scalar(select(ConversationTurn).where(
        ConversationTurn.user_id == user_id,
        ConversationTurn.idempotency_key == key,
    ))
    if row is None:
        raise ConversationTurnNotFound("Conversation turn was not found.")
    # Resolve owner-visible key reuse before decoding the stored response. A
    # corrupt completed snapshot must not change a payload mismatch from 409 to
    # a validation error; matching requests still pass through full validation.
    if not isinstance(row.request_fingerprint, str) or re.fullmatch(
        r"[0-9a-f]{64}", row.request_fingerprint
    ) is None:
        raise InvalidConversationTurn("The stored conversation turn is invalid.")
    if row.request_fingerprint != request_fingerprint:
        raise ConversationTurnFingerprintConflict(
            "This idempotency key is already associated with a different request."
        )
    return _validate_loaded_conversation_turn(db, row, user_id=user_id)


def claim_conversation_session_turn(
    db: Session,
    *,
    user_id: UUID,
    session_id: UUID,
    turn_id: UUID,
    expected_session_version: int,
) -> bool:
    """Atomically claim an owned session for one existing IN_PROGRESS turn.

    The insert-select verifies the owner/session/status in the database at the
    time of insertion, including the session version observed before the turn
    began. The version predicate and claim insert are one SQL statement, so a
    delayed request cannot acquire a released claim using stale conversation
    state. The claim table's session primary key is the concurrency gate;
    transactions end before the caller performs any network work. This
    operation requires a clean Session and owns its transaction. A pre-existing
    caller transaction is rejected untouched; every failure after this operation
    starts its own transaction rolls that transaction back.
    """
    if (
        isinstance(expected_session_version, bool)
        or not isinstance(expected_session_version, int)
        or expected_session_version < 1
    ):
        raise InvalidConversationTurn("The conversation session version is invalid.")
    _require_clean_claim_session(db)
    try:
        owned_session_id = db.scalar(select(ConversationSession.id).where(
            ConversationSession.id == session_id,
            ConversationSession.user_id == user_id,
        ))
        if owned_session_id is None:
            raise InvalidConversationTurn("The conversation session or turn is invalid.")

        turn_is_claimable = db.scalar(select(ConversationTurn.id).where(
            ConversationTurn.id == turn_id,
            ConversationTurn.session_id == session_id,
            ConversationTurn.user_id == user_id,
            ConversationTurn.status == "IN_PROGRESS",
        ))
        if turn_is_claimable is None:
            raise InvalidConversationTurn("The conversation session or turn is invalid.")

        source = (
            select(ConversationSession.id, ConversationSession.user_id, ConversationTurn.id)
            .join(
                ConversationTurn,
                and_(
                    ConversationTurn.session_id == ConversationSession.id,
                    ConversationTurn.user_id == ConversationSession.user_id,
                ),
            )
            .where(
                ConversationSession.id == session_id,
                ConversationSession.user_id == user_id,
                ConversationSession.version == expected_session_version,
                ConversationTurn.id == turn_id,
                ConversationTurn.status == "IN_PROGRESS",
            )
        )
        statement = insert(ConversationSessionTurnClaim).from_select(
            ["session_id", "user_id", "active_turn_id"], source
        )
        if db.get_bind().dialect.name == "postgresql":
            # PostgreSQL's INSERT ... SELECT rowcount is a driver/DBAPI
            # reporting detail. Use the inserted claim identity as the
            # authoritative success signal; an empty source SELECT returns no
            # row, while a conflicting claim still raises the unique violation
            # handled below. This keeps the eligibility predicate and write in
            # one atomic statement without treating an empty insert as success.
            inserted_turn_id = db.execute(
                statement.returning(ConversationSessionTurnClaim.active_turn_id)
            ).scalar_one_or_none()
            inserted = inserted_turn_id == turn_id
        else:
            # Preserve the established SQLite behavior while using the
            # PostgreSQL RETURNING result above for dialect-safe confirmation.
            result = db.execute(statement)
            inserted = result.rowcount == 1
        if not inserted:
            raise ConversationSessionTurnClaimConflict(
                "The conversation session is already claimed or changed."
            )
        db.commit()
        return True
    except IntegrityError as exc:
        db.rollback()
        if _is_session_claim_unique_violation(exc):
            raise ConversationSessionTurnClaimConflict(
                "The conversation session is already claimed."
            ) from None
        raise
    except Exception:
        db.rollback()
        raise


def _is_session_claim_unique_violation(error: IntegrityError) -> bool:
    """Recognize only uniqueness failures for the active claim rows."""
    original = error.orig
    constraint_name = getattr(getattr(original, "diag", None), "constraint_name", None)
    if constraint_name in {
        "pk_conversation_session_turn_claims",
        "uq_conversation_session_turn_claims_active_turn_id",
    }:
        return True
    if getattr(original, "sqlite_errorname", None) == "SQLITE_CONSTRAINT_PRIMARYKEY":
        return "conversation_session_turn_claims.session_id" in str(original)
    if getattr(original, "sqlite_errorname", None) == "SQLITE_CONSTRAINT_UNIQUE":
        return "conversation_session_turn_claims.active_turn_id" in str(original)
    return False


def release_conversation_session_turn_claim(
    db: Session, *, user_id: UUID, session_id: UUID, turn_id: UUID
) -> bool:
    """Release only a claim that still names this owner, session, and turn.

    UNCERTAIN turns and claims left by a process crash remain in place unless
    an explicit caller invokes this exact-match release operation. No age-based
    cleanup or automatic turn/MCP retry is performed here. This operation
    requires a clean Session and leaves a caller-owned transaction untouched.
    """
    _require_clean_claim_session(db)
    try:
        # Activation increments this same session row before creating a fence.
        # The row write serializes the subsequent fence check and claim delete
        # against activation, including under PostgreSQL READ COMMITTED.
        if _execution_fence_table_exists(db):
            _serialize_session_fence_operations(
                db, user_id=user_id, session_id=session_id
            )
        _reject_release_with_active_execution_fence(
            db, user_id=user_id, session_id=session_id, turn_id=turn_id
        )
        result = db.execute(delete(ConversationSessionTurnClaim).where(
            ConversationSessionTurnClaim.session_id == session_id,
            ConversationSessionTurnClaim.user_id == user_id,
            ConversationSessionTurnClaim.active_turn_id == turn_id,
        ))
        if result.rowcount != 1:
            raise ConversationSessionTurnClaimConflict(
                "The conversation session claim no longer matches this turn."
            )
        db.commit()
        return True
    except Exception:
        db.rollback()
        raise


def release_conversation_session_turn_claim_in_transaction(
    db: Session, *, user_id: UUID, session_id: UUID, turn_id: UUID
) -> bool:
    """Delete the exact claim without committing the caller's finalization txn.

    Chat finalization uses this after writing session state and the completed turn,
    then commits all three changes together. The caller owns rollback on failure.
    """
    if not db.in_transaction():
        raise ConversationTurnTransactionOwnershipError(
            "Claim finalization requires an active database transaction."
        )
    if _execution_fence_table_exists(db):
        _serialize_session_fence_operations(
            db, user_id=user_id, session_id=session_id
        )
    _reject_release_with_active_execution_fence(
        db, user_id=user_id, session_id=session_id, turn_id=turn_id
    )
    result = db.execute(delete(ConversationSessionTurnClaim).where(
        ConversationSessionTurnClaim.session_id == session_id,
        ConversationSessionTurnClaim.user_id == user_id,
        ConversationSessionTurnClaim.active_turn_id == turn_id,
    ))
    if result.rowcount != 1:
        raise ConversationSessionTurnClaimConflict(
            "The conversation session claim no longer matches this turn."
        )
    return True


def _reject_release_with_active_execution_fence(
    db: Session, *, user_id: UUID, session_id: UUID, turn_id: UUID
) -> None:
    """Keep a claim while its associated fence remains usable.

    Older revision-07 databases do not yet have the additive fence table; their
    existing claim behavior remains unchanged until migration 08 is applied.
    """
    if not inspect(db.get_bind()).has_table("conversation_execution_fences"):
        return
    active_fence = db.scalar(select(ConversationExecutionFence.execution_id).where(
        ConversationExecutionFence.user_id == user_id,
        ConversationExecutionFence.turn_id == turn_id,
        ConversationExecutionFence.session_id == session_id,
        ConversationExecutionFence.state == "ACTIVE",
    ))
    if active_fence is not None:
        raise ConversationExecutionFenceConflict(
            "The active execution fence must be finished or revoked before claim release."
        )


def _execution_fence_table_exists(db: Session) -> bool:
    """Keep pre-revision-08 claim release compatible during rolling upgrades."""
    return inspect(db.get_bind()).has_table("conversation_execution_fences")


def _serialize_session_fence_operations(
    db: Session, *, user_id: UUID, session_id: UUID
) -> None:
    """Acquire the cross-dialect serialization point for fence/claim changes.

    PostgreSQL uses SELECT FOR UPDATE on the owned session row; SQLite uses a
    conditional self-update because SQLite does not implement PostgreSQL-style
    row locks. Activation, release, and reconciliation all use this same
    serialization point before accessing claim/fence state. The lock is held
    only for these short database operations, never across model or MCP calls.
    Stronger PostgreSQL isolation may abort a loser with a serialization
    failure, which is safe and must not be retried automatically.
    """
    if not _execution_fence_table_exists(db):
        # Backward-compatible revision-07 deployments have no fence activation
        # operation and therefore need no serialization with fence release.
        return
    if db.get_bind().dialect.name == "postgresql":
        locked_session_id = db.scalar(
            select(ConversationSession.id)
            .where(
                ConversationSession.id == session_id,
                ConversationSession.user_id == user_id,
            )
            .with_for_update()
        )
        if locked_session_id is None:
            raise ConversationSessionTurnClaimConflict(
                "The conversation session claim no longer matches this turn."
            )
        return
    result = db.execute(
        update(ConversationSession)
        .where(
            ConversationSession.id == session_id,
            ConversationSession.user_id == user_id,
        )
        .values(execution_generation=ConversationSession.execution_generation)
    )
    if result.rowcount != 1:
        raise ConversationSessionTurnClaimConflict(
            "The conversation session claim no longer matches this turn."
        )


def _require_clean_claim_session(db: Session) -> None:
    """Avoid committing or rolling back a transaction owned by a caller."""
    if db.in_transaction():
        raise ConversationTurnTransactionOwnershipError(
            "Claim operations require a clean database session."
        )


__all__ = [
    "ConversationExecutionFenceConflict",
    "ConversationExecutionIdentity",
    "ConversationTurnError",
    "ConversationTurnAlreadyExists",
    "ConversationSessionTurnClaimConflict",
    "ConversationTurnExecutionStartConflict",
    "ConversationTurnReconciliationConflict",
    "ConversationTurnFingerprintConflict",
    "ConversationTurnNotFound",
    "ConversationTurnTransactionOwnershipError",
    "InvalidConversationTurn",
    "activate_conversation_execution_fence",
    "canonicalize_idempotency_key",
    "claim_conversation_session_turn",
    "ensure_idempotency_key_available",
    "fingerprint_chat_request",
    "finish_conversation_execution_fence",
    "finish_conversation_execution_fence_in_transaction",
    "load_conversation_turn",
    "load_conversation_turn_for_request",
    "mark_conversation_turn_execution_started",
    "mark_conversation_turn_uncertain",
    "mark_conversation_turn_uncertain_and_revoke_fence",
    "reconcile_conversation_turn",
    "revoke_conversation_execution_fence",
    "revoke_conversation_execution_fence_in_transaction",
    "release_unstarted_conversation_turn",
    "reserve_conversation_turn",
    "release_conversation_session_turn_claim",
    "release_conversation_session_turn_claim_in_transaction",
    "validate_turn_session_owner",
    "validate_conversation_execution_fence",
    "validate_completed_response",
]
