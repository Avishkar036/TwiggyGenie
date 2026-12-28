from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Barrier, Event, local
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import delete, event, inspect, select, text, update
from sqlalchemy.exc import IntegrityError

from backend.app.database import create_database_engine, create_session_factory
from backend.app.models import (
    Base,
    Cart,
    ConversationSession,
    ConversationSessionTurnClaim,
    ConversationExecutionFence,
    ConversationTurn,
    ConversationTurnReconciliationAudit,
    Dish,
    Order,
    Restaurant,
    User,
)
from backend.app.services.conversation_turns import (
    ConversationTurnAlreadyExists,
    ConversationTurnExecutionStartConflict,
    ConversationTurnReconciliationConflict,
    ConversationTurnFingerprintConflict,
    ConversationTurnNotFound,
    ConversationSessionTurnClaimConflict,
    InvalidConversationTurn,
    ConversationTurnTransactionOwnershipError,
    ConversationExecutionFenceConflict,
    activate_conversation_execution_fence,
    finish_conversation_execution_fence,
    canonicalize_idempotency_key,
    claim_conversation_session_turn,
    fingerprint_chat_request,
    load_conversation_turn,
    load_conversation_turn_for_request,
    mark_conversation_turn_execution_started,
    revoke_conversation_execution_fence,
    reserve_conversation_turn,
    reconcile_conversation_turn,
    release_conversation_session_turn_claim,
    _is_idempotency_unique_violation,
    validate_completed_response,
    validate_turn_session_owner,
    validate_conversation_execution_fence,
)
import backend.app.services.conversation_turns as conversation_turns_service


@pytest.fixture
def turn_db(tmp_path):
    engine = create_database_engine(f"sqlite+pysqlite:///{tmp_path / 'turns.sqlite'}")
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)
    try:
        yield engine, factory
    finally:
        engine.dispose()


def _user(factory) -> UUID:
    with factory.begin() as db:
        user = User()
        db.add(user)
        db.flush()
        return user.id


def _session(factory, user_id: UUID) -> UUID:
    with factory.begin() as db:
        row = ConversationSession(user_id=user_id, conversation_state={"messages": []}, version=1)
        db.add(row)
        db.flush()
        return row.id


def _response(session_id: UUID) -> dict:
    return {
        "session_id": str(session_id),
        "assistant_message": "I found a restaurant.",
        "conversation_stage": "responding",
        "pending_clarification_question": None,
        "missing_required_information": [],
        "tool_events": [],
    }


def _reconcile(db, *, user_id, turn_id, expected_status="IN_PROGRESS"):
    return reconcile_conversation_turn(
        db,
        user_id=user_id,
        turn_id=turn_id,
        expected_status=expected_status,
        operator_id="operator-42",
        reason_code="OPERATOR_REVIEW_COMPLETE",
        evidence_reference="INC-2026-42",
    )


def _turn(*, user_id: UUID, key: str, fingerprint: str, session_id: UUID | None = None,
          status: str = "IN_PROGRESS", response: dict | None = None) -> ConversationTurn:
    return ConversationTurn(
        user_id=user_id,
        idempotency_key=key,
        request_fingerprint=fingerprint,
        session_id=session_id,
        status=status,
        completed_response=response,
    )


def test_idempotency_key_canonicalization_and_duplicate_constraint(turn_db):
    _engine, factory = turn_db
    owner_id = _user(factory)
    key = uuid4()
    assert canonicalize_idempotency_key(key.hex.upper()) == str(key)
    fingerprint = fingerprint_chat_request("Find pizza")

    with factory.begin() as db:
        row = _turn(user_id=owner_id, key=key.hex.upper(), fingerprint=fingerprint)
        db.add(row)
        db.flush()
        assert row.idempotency_key == str(key)

    with factory() as db:
        db.add(_turn(user_id=owner_id, key=str(key), fingerprint=fingerprint))
        with pytest.raises(IntegrityError) as error:
            db.flush()
        assert _is_idempotency_unique_violation(error.value)
        db.rollback()

        db.add(_turn(
            user_id=uuid4(), key=str(uuid4()), fingerprint=fingerprint,
        ))
        with pytest.raises(IntegrityError) as unrelated_error:
            db.flush()
        assert not _is_idempotency_unique_violation(unrelated_error.value)
        db.rollback()


def test_same_idempotency_key_is_unique_per_user_not_globally(turn_db):
    _engine, factory = turn_db
    owner_a = _user(factory)
    owner_b = _user(factory)
    key = str(uuid4())
    fingerprint = fingerprint_chat_request("Find pizza")
    with factory.begin() as db:
        db.add_all([
            _turn(user_id=owner_a, key=key, fingerprint=fingerprint),
            _turn(user_id=owner_b, key=key, fingerprint=fingerprint),
        ])


def test_turn_lookup_is_owner_scoped(turn_db):
    _engine, factory = turn_db
    owner_id = _user(factory)
    other_id = _user(factory)
    key = str(uuid4())
    with factory.begin() as db:
        row = _turn(user_id=owner_id, key=key, fingerprint=fingerprint_chat_request("Hello"))
        db.add(row)
        db.flush()
        turn_id = row.id
    with factory() as db:
        assert load_conversation_turn(db, user_id=owner_id, idempotency_key=key).id == turn_id
        with pytest.raises(ConversationTurnNotFound):
            load_conversation_turn(db, user_id=other_id, idempotency_key=key)
        with pytest.raises(ConversationTurnNotFound):
            load_conversation_turn(db, user_id=owner_id, idempotency_key=str(uuid4()))


def test_existing_key_is_bound_to_same_request_fingerprint(turn_db):
    _engine, factory = turn_db
    user_id = _user(factory)
    key = str(uuid4())
    fingerprint = fingerprint_chat_request("Find pizza")
    with factory.begin() as db:
        db.add(_turn(user_id=user_id, key=key, fingerprint=fingerprint))

    with factory() as db:
        existing = load_conversation_turn_for_request(
            db, user_id=user_id, idempotency_key=key, request_fingerprint=fingerprint
        )
        assert existing.idempotency_key == key
        with pytest.raises(ConversationTurnFingerprintConflict):
            load_conversation_turn_for_request(
                db,
                user_id=user_id,
                idempotency_key=key,
                request_fingerprint=fingerprint_chat_request("Find sushi"),
            )
        # Another user's key is still indistinguishable from a missing key.
        with pytest.raises(ConversationTurnNotFound):
            load_conversation_turn_for_request(
                db,
                user_id=_user(factory),
                idempotency_key=key,
                request_fingerprint=fingerprint,
            )


def test_request_lookup_compares_fingerprint_before_validating_completed_snapshot(turn_db):
    _engine, factory = turn_db
    user_id = _user(factory)
    session_id = _session(factory, user_id)
    key = uuid4()
    original_fingerprint = fingerprint_chat_request("original", session_id)
    with factory.begin() as db:
        turn = _turn(
            user_id=user_id,
            key=str(key),
            fingerprint=original_fingerprint,
            session_id=session_id,
            status="COMPLETED",
            response=_response(session_id),
        )
        db.add(turn)
        db.flush()
        turn_id = turn.id
    with factory.begin() as db:
        # Core UPDATE intentionally bypasses the ORM validator to simulate a
        # malformed persisted snapshot from corruption or an older bad writer.
        db.execute(
            update(ConversationTurn)
            .where(ConversationTurn.id == turn_id)
            .values(completed_response={"sensitive_extra": "never return"})
        )

    with factory() as db:
        with pytest.raises(ConversationTurnFingerprintConflict):
            load_conversation_turn_for_request(
                db,
                user_id=user_id,
                idempotency_key=key.hex.upper(),
                request_fingerprint=fingerprint_chat_request("different", session_id),
            )
        with pytest.raises(InvalidConversationTurn):
            load_conversation_turn_for_request(
                db,
                user_id=user_id,
                idempotency_key=key,
                request_fingerprint=original_fingerprint,
            )
        # Ordinary ledger reads remain strict and still reject the malformed row.
        with pytest.raises(InvalidConversationTurn):
            load_conversation_turn(db, user_id=user_id, idempotency_key=key)


@pytest.mark.parametrize("different_payload", [False, True])
def test_reservation_recovers_from_expected_unique_key_race(turn_db, monkeypatch, different_payload):
    _engine, factory = turn_db
    user_id = _user(factory)
    key = str(uuid4())
    winning_fingerprint = fingerprint_chat_request("winner")
    with factory.begin() as db:
        db.add(_turn(user_id=user_id, key=key, fingerprint=winning_fingerprint))

    # Simulate the concurrent winner committing after the caller's initial
    # absence check but before its INSERT reaches the unique constraint.
    import backend.app.services.conversation_turns as turn_service

    real_check = turn_service._raise_existing_turn_if_present
    calls = []

    def skip_first_check(db, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            return None
        return real_check(db, **kwargs)

    monkeypatch.setattr(turn_service, "_raise_existing_turn_if_present", skip_first_check)
    incoming = fingerprint_chat_request("different") if different_payload else winning_fingerprint
    expected = ConversationTurnFingerprintConflict if different_payload else ConversationTurnAlreadyExists
    with factory() as db:
        with pytest.raises(expected):
            reserve_conversation_turn(
                db,
                user_id=user_id,
                idempotency_key=key,
                request_fingerprint=incoming,
                session_id=None,
            )
    assert len(calls) == 2


def test_request_fingerprint_is_stable_canonical_and_payload_sensitive():
    session_id = uuid4()
    expected = fingerprint_chat_request("Find café in Pune", session_id)
    assert expected == fingerprint_chat_request("Find café in Pune", session_id.hex.upper())
    assert len(expected) == 64 and all(character in "0123456789abcdef" for character in expected)
    assert expected != fingerprint_chat_request("Find  café in Pune", session_id)
    assert expected != fingerprint_chat_request("Find café in Pune", None)

    with pytest.raises(InvalidConversationTurn):
        fingerprint_chat_request("   ")
    with pytest.raises(InvalidConversationTurn):
        fingerprint_chat_request("Hello", "not-a-session-uuid")
    with pytest.raises(InvalidConversationTurn, match="message is invalid"):
        fingerprint_chat_request("invalid\ud800unicode")


def test_completed_response_snapshot_is_minimal_and_validated():
    session_id = uuid4()
    response = validate_completed_response(_response(session_id))
    assert response == _response(session_id)

    for invalid in (
        {**_response(session_id), "user_id": str(uuid4())},
        {**_response(session_id), "authorization": "Bearer private"},
        {**_response(session_id), "assistant_message": "Your token is Bearer private-token"},
        {**_response(session_id), "assistant_message": "Connect to https://private.example/mcp"},
        {**_response(session_id), "assistant_message": {"nested": "not text"}},
        {**_response(session_id), "conversation_stage": "unknown"},
        {**_response(session_id), "missing_required_information": [True]},
        {**_response(session_id), "tool_events": [{"tool_name": "private_tool", "state": "succeeded"}]},
        {**_response(session_id), "tool_events": [{"tool_name": "add_to_cart", "state": "started", "arguments": "private"}]},
    ):
        with pytest.raises(InvalidConversationTurn):
            validate_completed_response(invalid)


def test_status_and_completed_response_consistency_is_enforced(turn_db):
    _engine, factory = turn_db
    user_id = _user(factory)
    session_id = _session(factory, user_id)
    fingerprint = fingerprint_chat_request("Hello", session_id)

    with factory.begin() as db:
        db.add(_turn(user_id=user_id, key=str(uuid4()), fingerprint=fingerprint))
    with factory.begin() as db:
        db.add(_turn(user_id=user_id, key=str(uuid4()), fingerprint=fingerprint, status="UNCERTAIN"))
    with factory.begin() as db:
        completed = _turn(
            user_id=user_id,
            key=str(uuid4()),
            fingerprint=fingerprint,
            session_id=session_id,
            status="COMPLETED",
            response=_response(session_id),
        )
        db.add(completed)

    with pytest.raises(ValueError, match="status is invalid"):
        _turn(user_id=user_id, key=str(uuid4()), fingerprint=fingerprint, status="DONE")
    with pytest.raises(ValueError, match="completed_response is invalid"):
        _turn(user_id=user_id, key=str(uuid4()), fingerprint=fingerprint,
              response={**_response(session_id), "raw_tool_payload": {"id": "internal"}})

    for status, response in (("COMPLETED", None), ("IN_PROGRESS", _response(session_id)),
                             ("UNCERTAIN", _response(session_id))):
        with factory() as db:
            db.add(_turn(user_id=user_id, key=str(uuid4()), fingerprint=fingerprint,
                         session_id=session_id, status=status, response=response))
            with pytest.raises((IntegrityError, ValueError)):
                db.flush()
            db.rollback()


def test_model_validates_fingerprint_format_and_completed_session_match(turn_db):
    _engine, factory = turn_db
    user_id = _user(factory)
    session_id = _session(factory, user_id)
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        _turn(user_id=user_id, key=str(uuid4()), fingerprint="not-a-digest")

    other_session_id = uuid4()
    with factory() as db:
        db.add(_turn(
            user_id=user_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("Hello", session_id),
            session_id=session_id,
            status="COMPLETED",
            response=_response(other_session_id),
        ))
        with pytest.raises(ValueError, match="does not match"):
            db.flush()
        db.rollback()


def test_turn_session_ownership_is_enforced_by_service_and_sqlite(turn_db):
    engine, factory = turn_db
    owner_id = _user(factory)
    other_owner_id = _user(factory)
    other_session_id = _session(factory, other_owner_id)
    with engine.connect() as connection:
        assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1

    with factory() as db:
        with pytest.raises(InvalidConversationTurn, match="session is invalid"):
            validate_turn_session_owner(db, user_id=owner_id, session_id=other_session_id)
        db.add(_turn(
            user_id=owner_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("Hello", other_session_id),
            session_id=other_session_id,
        ))
        with pytest.raises(IntegrityError):
            db.flush()
        db.rollback()


@pytest.mark.parametrize("load_relationship", [False, True])
def test_deleting_session_cascades_turns_when_relationship_loaded_or_unloaded(turn_db, load_relationship):
    _engine, factory = turn_db
    user_id = _user(factory)
    session_id = _session(factory, user_id)
    with factory.begin() as db:
        row = _turn(
            user_id=user_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("Hello", session_id),
            session_id=session_id,
        )
        db.add(row)
        db.flush()
        turn_id = row.id

    with factory.begin() as db:
        session = db.get(ConversationSession, session_id)
        assert session is not None
        if load_relationship:
            assert [turn.id for turn in session.turns] == [turn_id]
        db.delete(session)

    with factory() as db:
        assert db.get(ConversationSession, session_id) is None
        assert db.get(ConversationTurn, turn_id) is None


def test_deleting_user_cascades_sessions_and_turns(turn_db):
    _engine, factory = turn_db
    user_id = _user(factory)
    session_id = _session(factory, user_id)
    with factory.begin() as db:
        row = _turn(
            user_id=user_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("Hello", session_id),
            session_id=session_id,
        )
        db.add(row)
        db.flush()
        turn_id = row.id
    with factory.begin() as db:
        user = db.get(User, user_id)
        assert user is not None
        db.delete(user)
    with factory() as db:
        assert db.get(ConversationSession, session_id) is None
        assert db.get(ConversationTurn, turn_id) is None


def test_turn_session_id_remains_nullable(turn_db):
    _engine, factory = turn_db
    user_id = _user(factory)
    with factory.begin() as db:
        row = _turn(
            user_id=user_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("New conversation", None),
        )
        db.add(row)
        db.flush()
        assert row.session_id is None


def test_execution_start_commits_owner_scoped_null_session_reservation(turn_db):
    _engine, factory = turn_db
    owner_id = _user(factory)
    with factory.begin() as db:
        turn = _turn(
            user_id=owner_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("new conversation", None),
        )
        db.add(turn)
        db.flush()
        turn_id = turn.id

    with factory() as db:
        started_at = mark_conversation_turn_execution_started(
            db, user_id=owner_id, turn_id=turn_id
        )
        assert started_at.tzinfo is not None
        assert started_at.utcoffset().total_seconds() == 0
        assert not db.in_transaction()
    with factory() as db:
        saved = db.get(ConversationTurn, turn_id)
        assert saved.status == "IN_PROGRESS"
        assert saved.execution_started_at is not None
        assert saved.session_id is None


def test_execution_start_requires_exact_owner_turn_and_matching_session_claim(turn_db):
    _engine, factory = turn_db
    owner_id = _user(factory)
    other_owner_id = _user(factory)
    session_id = _session(factory, owner_id)
    with factory.begin() as db:
        turn = _turn(
            user_id=owner_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("claimed conversation", session_id),
            session_id=session_id,
        )
        db.add(turn)
        db.flush()
        turn_id = turn.id
    with factory() as db:
        with pytest.raises(ConversationTurnExecutionStartConflict):
            mark_conversation_turn_execution_started(db, user_id=owner_id, turn_id=turn_id)
        assert not db.in_transaction()
        with pytest.raises(ConversationTurnExecutionStartConflict):
            mark_conversation_turn_execution_started(db, user_id=other_owner_id, turn_id=turn_id)
        assert not db.in_transaction()
        with pytest.raises(ConversationTurnExecutionStartConflict):
            mark_conversation_turn_execution_started(db, user_id=owner_id, turn_id=uuid4())
        assert not db.in_transaction()
    with factory() as db:
        assert db.get(ConversationTurn, turn_id).execution_started_at is None
    with factory() as db:
        assert claim_conversation_session_turn(
            db,
            user_id=owner_id,
            session_id=session_id,
            turn_id=turn_id,
            expected_session_version=1,
        )
        mark_conversation_turn_execution_started(db, user_id=owner_id, turn_id=turn_id)
        with pytest.raises(ConversationTurnExecutionStartConflict):
            mark_conversation_turn_execution_started(db, user_id=owner_id, turn_id=turn_id)
        assert not db.in_transaction()
    with factory() as db:
        saved = db.get(ConversationTurn, turn_id)
        assert saved.execution_started_at is not None
        assert db.get(ConversationSessionTurnClaim, session_id).active_turn_id == turn_id


@pytest.mark.parametrize("status", ["COMPLETED", "UNCERTAIN"])
def test_execution_start_rejects_terminal_turn_statuses(turn_db, status):
    _engine, factory = turn_db
    owner_id = _user(factory)
    session_id = _session(factory, owner_id)
    with factory.begin() as db:
        turn = _turn(
            user_id=owner_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("terminal", session_id),
            session_id=session_id,
            status=status,
            response=_response(session_id) if status == "COMPLETED" else None,
        )
        db.add(turn)
        db.flush()
        turn_id = turn.id
    with factory() as db:
        with pytest.raises(ConversationTurnExecutionStartConflict):
            mark_conversation_turn_execution_started(db, user_id=owner_id, turn_id=turn_id)
        assert not db.in_transaction()


@pytest.mark.parametrize("prior_status", ["IN_PROGRESS", "UNCERTAIN"])
def test_reconciliation_is_terminal_atomic_and_preserves_turn_identity(turn_db, prior_status):
    _engine, factory = turn_db
    owner_id = _user(factory)
    session_id = _session(factory, owner_id)
    with factory.begin() as db:
        turn = _turn(
            user_id=owner_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("unresolved action", session_id),
            session_id=session_id,
            status=prior_status,
        )
        db.add(turn)
        db.flush()
        turn_id, key, fingerprint = turn.id, turn.idempotency_key, turn.request_fingerprint
    if prior_status == "IN_PROGRESS":
        with factory() as db:
            assert claim_conversation_session_turn(
                db, user_id=owner_id, session_id=session_id, turn_id=turn_id,
                expected_session_version=1,
            )
            mark_conversation_turn_execution_started(db, user_id=owner_id, turn_id=turn_id)

    with factory() as db:
        audit = _reconcile(db, user_id=owner_id, turn_id=turn_id, expected_status=prior_status)
        assert not db.in_transaction()
        assert audit.turn_id == turn_id
        assert audit.operator_id == "operator-42"
        assert audit.reason_code == "OPERATOR_REVIEW_COMPLETE"
        assert audit.evidence_reference == "INC-2026-42"
        assert audit.prior_status == prior_status
        assert audit.reconciled_at.tzinfo is not None
        assert audit.reconciled_at.utcoffset().total_seconds() == 0
    with factory() as db:
        turn = db.get(ConversationTurn, turn_id)
        assert turn.status == "RECONCILED"
        assert turn.id == turn_id
        assert turn.user_id == owner_id
        assert turn.idempotency_key == key
        assert turn.request_fingerprint == fingerprint
        assert turn.session_id == session_id
        assert turn.completed_response is None
        if prior_status == "IN_PROGRESS":
            assert turn.execution_started_at is not None
            assert db.get(ConversationSessionTurnClaim, session_id) is None
        else:
            assert db.get(ConversationSessionTurnClaim, session_id) is None
        audits = db.scalars(select(ConversationTurnReconciliationAudit).where(
            ConversationTurnReconciliationAudit.turn_id == turn_id
        )).all()
        assert len(audits) == 1
        loaded = load_conversation_turn_for_request(
            db,
            user_id=owner_id,
            idempotency_key=key,
            request_fingerprint=fingerprint,
        )
        assert loaded.status == "RECONCILED"
        with pytest.raises(ConversationTurnAlreadyExists):
            reserve_conversation_turn(
                db, user_id=owner_id, idempotency_key=key,
                request_fingerprint=fingerprint, session_id=session_id,
            )


def test_reconciliation_handles_null_session_and_never_releases_another_turn_claim(turn_db):
    _engine, factory = turn_db
    owner_id = _user(factory)
    session_id = _session(factory, owner_id)
    with factory.begin() as db:
        no_session_turn = _turn(
            user_id=owner_id, key=str(uuid4()),
            fingerprint=fingerprint_chat_request("new-session uncertain", None),
        )
        first = _turn(
            user_id=owner_id, key=str(uuid4()),
            fingerprint=fingerprint_chat_request("unclaimed old turn", session_id),
            session_id=session_id,
        )
        claim_owner = _turn(
            user_id=owner_id, key=str(uuid4()),
            fingerprint=fingerprint_chat_request("different active turn", session_id),
            session_id=session_id,
        )
        db.add_all([no_session_turn, first, claim_owner])
        db.flush()
        no_session_id, first_id, claim_owner_id = no_session_turn.id, first.id, claim_owner.id
    with factory() as db:
        _reconcile(db, user_id=owner_id, turn_id=no_session_id)
    with factory() as db:
        assert db.get(ConversationTurn, no_session_id).status == "RECONCILED"
        assert db.get(ConversationTurn, no_session_id).session_id is None
    with factory() as db:
        assert claim_conversation_session_turn(
            db, user_id=owner_id, session_id=session_id, turn_id=claim_owner_id,
            expected_session_version=1,
        )
        _reconcile(db, user_id=owner_id, turn_id=first_id)
        assert not db.in_transaction()
    with factory() as db:
        assert db.get(ConversationTurn, first_id).status == "RECONCILED"
        claim = db.get(ConversationSessionTurnClaim, session_id)
        assert claim is not None and claim.active_turn_id == claim_owner_id


def test_reconciliation_rejects_wrong_owner_stale_completed_and_reconciled_turns(turn_db):
    _engine, factory = turn_db
    owner_id = _user(factory)
    other_owner_id = _user(factory)
    session_id = _session(factory, owner_id)
    with factory.begin() as db:
        in_progress = _turn(
            user_id=owner_id, key=str(uuid4()),
            fingerprint=fingerprint_chat_request("in progress", session_id), session_id=session_id,
        )
        completed = _turn(
            user_id=owner_id, key=str(uuid4()),
            fingerprint=fingerprint_chat_request("completed", session_id), session_id=session_id,
            status="COMPLETED", response=_response(session_id),
        )
        reconciled = _turn(
            user_id=owner_id, key=str(uuid4()),
            fingerprint=fingerprint_chat_request("already reconciled", session_id),
            session_id=session_id, status="RECONCILED",
        )
        db.add_all([in_progress, completed, reconciled])
        db.flush()
        in_progress_id, completed_id, reconciled_id = in_progress.id, completed.id, reconciled.id

    with factory() as db:
        with pytest.raises(ConversationTurnNotFound):
            _reconcile(db, user_id=other_owner_id, turn_id=in_progress_id)
        assert not db.in_transaction()
        with pytest.raises(ConversationTurnNotFound):
            _reconcile(db, user_id=owner_id, turn_id=uuid4())
        assert not db.in_transaction()
        with pytest.raises(ConversationTurnReconciliationConflict):
            _reconcile(db, user_id=owner_id, turn_id=in_progress_id, expected_status="UNCERTAIN")
        assert not db.in_transaction()
        with pytest.raises(ConversationTurnReconciliationConflict):
            _reconcile(db, user_id=owner_id, turn_id=completed_id, expected_status="IN_PROGRESS")
        assert not db.in_transaction()
        with pytest.raises(InvalidConversationTurn):
            _reconcile(db, user_id=owner_id, turn_id=reconciled_id, expected_status="RECONCILED")
        assert not db.in_transaction()
        with pytest.raises(InvalidConversationTurn):
            _reconcile(db, user_id=owner_id, turn_id=in_progress_id, expected_status="COMPLETED")
        assert not db.in_transaction()
        with pytest.raises(InvalidConversationTurn):
            reconcile_conversation_turn(
                db, user_id=owner_id, turn_id=in_progress_id, expected_status=True,
                operator_id="operator-42", reason_code="MANUAL_REVIEW",
                evidence_reference="INC-2026-42",
            )
        assert not db.in_transaction()


def test_reconciliation_audit_insert_failure_rolls_back_status_and_claim(turn_db):
    engine, factory = turn_db
    owner_id = _user(factory)
    session_id = _session(factory, owner_id)
    with factory.begin() as db:
        turn = _turn(
            user_id=owner_id, key=str(uuid4()),
            fingerprint=fingerprint_chat_request("must roll back", session_id), session_id=session_id,
        )
        db.add(turn)
        db.flush()
        turn_id = turn.id
    with factory() as db:
        claim_conversation_session_turn(
            db, user_id=owner_id, session_id=session_id, turn_id=turn_id,
            expected_session_version=1,
        )
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TRIGGER fail_reconciliation_audit BEFORE INSERT "
            "ON conversation_turn_reconciliation_audits "
            "BEGIN SELECT RAISE(ABORT, 'forced audit insert failure'); END"
        ))
    with factory() as db:
        with pytest.raises(IntegrityError):
            _reconcile(db, user_id=owner_id, turn_id=turn_id)
        assert not db.in_transaction()
    with factory() as db:
        assert db.get(ConversationTurn, turn_id).status == "IN_PROGRESS"
        claim = db.get(ConversationSessionTurnClaim, session_id)
        assert claim is not None and claim.active_turn_id == turn_id
        assert db.scalar(select(ConversationTurnReconciliationAudit.id)) is None


def test_reconciliation_claim_release_failure_rolls_back_every_change(turn_db):
    engine, factory = turn_db
    owner_id = _user(factory)
    session_id = _session(factory, owner_id)
    with factory.begin() as db:
        turn = _turn(
            user_id=owner_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("claim release failure", session_id),
            session_id=session_id,
        )
        db.add(turn)
        db.flush()
        turn_id = turn.id
    with factory() as db:
        claim_conversation_session_turn(
            db,
            user_id=owner_id,
            session_id=session_id,
            turn_id=turn_id,
            expected_session_version=1,
        )
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TRIGGER fail_reconciliation_claim_release BEFORE DELETE "
            "ON conversation_session_turn_claims "
            "BEGIN SELECT RAISE(ABORT, 'forced claim release failure'); END"
        ))

    with factory() as db:
        with pytest.raises(IntegrityError):
            _reconcile(db, user_id=owner_id, turn_id=turn_id)
        assert not db.in_transaction()
    with factory() as db:
        turn = db.get(ConversationTurn, turn_id)
        claim = db.get(ConversationSessionTurnClaim, session_id)
        assert turn.status == "IN_PROGRESS"
        assert turn.completed_response is None
        assert claim is not None and claim.active_turn_id == turn_id
        assert db.scalar(select(ConversationTurnReconciliationAudit.id)) is None


def test_configured_sqlite_engine_enables_foreign_keys(turn_db):
    engine, _factory = turn_db
    with engine.connect() as connection:
        assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1


def test_concurrent_reconciliation_has_one_winner_and_audit_entry(turn_db, monkeypatch):
    _engine, factory = turn_db
    owner_id = _user(factory)
    session_id = _session(factory, owner_id)
    with factory.begin() as db:
        turn = _turn(
            user_id=owner_id, key=str(uuid4()),
            fingerprint=fingerprint_chat_request("race reconciliation", session_id), session_id=session_id,
            status="UNCERTAIN",
        )
        db.add(turn)
        db.flush()
        turn_id = turn.id
    barrier = Barrier(2)
    original_serialize = conversation_turns_service._serialize_session_fence_operations

    def synchronize_reconciliation_serialization(db, *, user_id, session_id):
        # Both independent transactions reach the common session-row lock point
        # before either attempts the write; the database then chooses one winner.
        barrier.wait(timeout=10)
        return original_serialize(db, user_id=user_id, session_id=session_id)

    monkeypatch.setattr(
        conversation_turns_service,
        "_serialize_session_fence_operations",
        synchronize_reconciliation_serialization,
    )

    def attempt():
        with factory() as db:
            try:
                _reconcile(db, user_id=owner_id, turn_id=turn_id, expected_status="UNCERTAIN")
                return "winner"
            except ConversationTurnReconciliationConflict:
                return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda _: attempt(), range(2)))
    assert outcomes.count("winner") == 1
    assert outcomes.count("conflict") == 1
    with factory() as db:
        turn = db.get(ConversationTurn, turn_id)
        assert turn.status == "RECONCILED"
        audits = db.scalars(select(ConversationTurnReconciliationAudit).where(
            ConversationTurnReconciliationAudit.turn_id == turn_id
        )).all()
        assert len(audits) == 1


def test_session_turn_claim_requires_owned_in_progress_turn(turn_db):
    _engine, factory = turn_db
    owner_id = _user(factory)
    other_owner_id = _user(factory)
    session_id = _session(factory, owner_id)
    same_owner_other_session_id = _session(factory, owner_id)
    with factory.begin() as db:
        valid = _turn(
            user_id=owner_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("valid", session_id),
            session_id=session_id,
        )
        completed = _turn(
            user_id=owner_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("completed", session_id),
            session_id=session_id,
            status="COMPLETED",
            response=_response(session_id),
        )
        uncertain = _turn(
            user_id=owner_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("uncertain", session_id),
            session_id=session_id,
            status="UNCERTAIN",
        )
        db.add_all([valid, completed, uncertain])
        db.flush()
        valid_id, completed_id, uncertain_id = valid.id, completed.id, uncertain.id

    with factory() as db:
        assert claim_conversation_session_turn(
            db, user_id=owner_id, session_id=session_id, turn_id=valid_id,
            expected_session_version=1,
        ) is True
        assert not db.in_transaction()
        with pytest.raises(ConversationSessionTurnClaimConflict):
            claim_conversation_session_turn(
                db, user_id=owner_id, session_id=session_id, turn_id=valid_id,
                expected_session_version=1,
            )
        assert not db.in_transaction()
        with pytest.raises(InvalidConversationTurn):
            claim_conversation_session_turn(
                db, user_id=other_owner_id, session_id=session_id, turn_id=valid_id,
                expected_session_version=1,
            )
        assert not db.in_transaction()
        with pytest.raises(InvalidConversationTurn):
            claim_conversation_session_turn(
                db, user_id=owner_id, session_id=uuid4(), turn_id=valid_id,
                expected_session_version=1,
            )
        assert not db.in_transaction()
        with pytest.raises(InvalidConversationTurn):
            claim_conversation_session_turn(
                db, user_id=owner_id, session_id=same_owner_other_session_id, turn_id=valid_id,
                expected_session_version=1,
            )
        assert not db.in_transaction()
        with pytest.raises(InvalidConversationTurn):
            claim_conversation_session_turn(
                db, user_id=owner_id, session_id=session_id, turn_id=uuid4(),
                expected_session_version=1,
            )
        assert not db.in_transaction()
        with pytest.raises(InvalidConversationTurn):
            claim_conversation_session_turn(
                db, user_id=owner_id, session_id=session_id, turn_id=completed_id,
                expected_session_version=1,
            )
        assert not db.in_transaction()
        with pytest.raises(InvalidConversationTurn):
            claim_conversation_session_turn(
                db, user_id=owner_id, session_id=session_id, turn_id=uncertain_id,
                expected_session_version=1,
            )
        assert not db.in_transaction()

    with factory() as db:
        claim = db.get(ConversationSessionTurnClaim, session_id)
        assert claim is not None and claim.active_turn_id == valid_id


def test_session_turn_claim_release_is_exact_and_conditional(turn_db):
    _engine, factory = turn_db
    user_id = _user(factory)
    session_id = _session(factory, user_id)
    with factory.begin() as db:
        turns = [
            _turn(
                user_id=user_id,
                key=str(uuid4()),
                fingerprint=fingerprint_chat_request(f"turn {index}", session_id),
                session_id=session_id,
            )
            for index in range(2)
        ]
        db.add_all(turns)
        db.flush()
        turn_a, turn_b = (row.id for row in turns)

    with factory() as db:
        claim_conversation_session_turn(
            db, user_id=user_id, session_id=session_id, turn_id=turn_a,
            expected_session_version=1,
        )
        with pytest.raises(ConversationSessionTurnClaimConflict):
            release_conversation_session_turn_claim(
                db, user_id=uuid4(), session_id=session_id, turn_id=turn_a
            )
        assert not db.in_transaction()
        with pytest.raises(ConversationSessionTurnClaimConflict):
            release_conversation_session_turn_claim(
                db, user_id=user_id, session_id=session_id, turn_id=turn_b
            )
        assert not db.in_transaction()
    with factory() as db:
        assert db.get(ConversationSessionTurnClaim, session_id).active_turn_id == turn_a
        db.rollback()
        assert release_conversation_session_turn_claim(
            db, user_id=user_id, session_id=session_id, turn_id=turn_a
        ) is True
        with pytest.raises(ConversationSessionTurnClaimConflict):
            release_conversation_session_turn_claim(
                db, user_id=user_id, session_id=session_id, turn_id=turn_a
            )
        assert not db.in_transaction()
        assert db.get(ConversationSessionTurnClaim, session_id) is None


def test_claim_requires_valid_version_and_rejects_stale_snapshot_atomically(turn_db):
    _engine, factory = turn_db
    user_id = _user(factory)
    session_id = _session(factory, user_id)
    with factory.begin() as db:
        turn = _turn(
            user_id=user_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("versioned claim", session_id),
            session_id=session_id,
        )
        db.add(turn)
        db.flush()
        turn_id = turn.id

    for invalid in (0, -1, True, None, "1", 1.0):
        with factory() as db, pytest.raises(InvalidConversationTurn):
            claim_conversation_session_turn(
                db,
                user_id=user_id,
                session_id=session_id,
                turn_id=turn_id,
                expected_session_version=invalid,
            )
        assert not db.in_transaction()

    with factory.begin() as db:
        db.execute(
            update(ConversationSession)
            .where(ConversationSession.id == session_id)
            .values(version=2)
        )
    with factory() as db:
        with pytest.raises(ConversationSessionTurnClaimConflict):
            claim_conversation_session_turn(
                db,
                user_id=user_id,
                session_id=session_id,
                turn_id=turn_id,
                expected_session_version=1,
            )
        assert not db.in_transaction()
    with factory() as db:
        assert db.get(ConversationSessionTurnClaim, session_id) is None

    with factory() as db:
        assert claim_conversation_session_turn(
            db,
            user_id=user_id,
            session_id=session_id,
            turn_id=turn_id,
            expected_session_version=2,
        ) is True
        assert not db.in_transaction()


def test_claim_operations_do_not_rollback_caller_owned_transaction(turn_db):
    _engine, factory = turn_db
    with factory() as db:
        unrelated_user = User()
        db.add(unrelated_user)
        db.flush()
        unrelated_id = unrelated_user.id
        assert db.in_transaction()
        with pytest.raises(ConversationTurnTransactionOwnershipError):
            claim_conversation_session_turn(
                db, user_id=uuid4(), session_id=uuid4(), turn_id=uuid4(),
                expected_session_version=1,
            )
        assert db.in_transaction()
        assert db.scalar(select(User.id).where(User.id == unrelated_id)) == unrelated_id
        with pytest.raises(ConversationTurnTransactionOwnershipError):
            release_conversation_session_turn_claim(
                db, user_id=uuid4(), session_id=uuid4(), turn_id=uuid4()
            )
        assert db.in_transaction()
        db.commit()
    with factory() as db:
        assert db.get(User, unrelated_id) is not None


def test_deleting_turn_cascades_its_active_claim(turn_db):
    _engine, factory = turn_db
    user_id = _user(factory)
    session_id = _session(factory, user_id)
    with factory.begin() as db:
        turn = _turn(
            user_id=user_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("delete turn", session_id),
            session_id=session_id,
        )
        db.add(turn)
        db.flush()
        turn_id = turn.id
    with factory() as db:
        claim_conversation_session_turn(
            db, user_id=user_id, session_id=session_id, turn_id=turn_id,
            expected_session_version=1,
        )
    with factory.begin() as db:
        db.delete(db.get(ConversationTurn, turn_id))
    with factory() as db:
        assert db.get(ConversationTurn, turn_id) is None
        assert db.get(ConversationSessionTurnClaim, session_id) is None


def test_deleting_user_cascades_sessions_turns_and_active_claim(turn_db):
    _engine, factory = turn_db
    user_id = _user(factory)
    session_id = _session(factory, user_id)
    with factory.begin() as db:
        turn = _turn(
            user_id=user_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("delete user", session_id),
            session_id=session_id,
        )
        db.add(turn)
        db.flush()
        turn_id = turn.id
    with factory() as db:
        claim_conversation_session_turn(
            db, user_id=user_id, session_id=session_id, turn_id=turn_id,
            expected_session_version=1,
        )
    with factory.begin() as db:
        db.delete(db.get(User, user_id))
    with factory() as db:
        assert db.get(User, user_id) is None
        assert db.get(ConversationSession, session_id) is None
        assert db.get(ConversationTurn, turn_id) is None
        assert db.get(ConversationSessionTurnClaim, session_id) is None


def test_claim_foreign_keys_reject_nonexistent_or_cross_owner_turn(turn_db):
    _engine, factory = turn_db
    owner_id = _user(factory)
    other_id = _user(factory)
    session_id = _session(factory, owner_id)
    other_session_id = _session(factory, other_id)
    with factory.begin() as db:
        turn = _turn(
            user_id=owner_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("valid", session_id),
            session_id=session_id,
        )
        db.add(turn)
        db.flush()
        turn_id = turn.id

    with factory() as db:
        db.add(ConversationSessionTurnClaim(
            session_id=other_session_id,
            user_id=other_id,
            active_turn_id=turn_id,
        ))
        with pytest.raises(IntegrityError):
            db.flush()
        db.rollback()
        db.add(ConversationSessionTurnClaim(
            session_id=session_id,
            user_id=owner_id,
            active_turn_id=uuid4(),
        ))
        with pytest.raises(IntegrityError):
            db.flush()
        db.rollback()


def test_concurrent_sqlite_claims_have_one_winner_and_no_overwrite(turn_db):
    _engine, factory = turn_db
    user_id = _user(factory)
    session_id = _session(factory, user_id)
    with factory.begin() as db:
        turns = [
            _turn(
                user_id=user_id,
                key=str(uuid4()),
                fingerprint=fingerprint_chat_request(f"concurrent {index}", session_id),
                session_id=session_id,
            )
            for index in range(2)
        ]
        db.add_all(turns)
        db.flush()
        turn_ids = [row.id for row in turns]

    barrier = Barrier(2)

    def attempt(turn_id: UUID) -> tuple[str, UUID]:
        with factory() as db:
            barrier.wait()
            try:
                claim_conversation_session_turn(
                    db, user_id=user_id, session_id=session_id, turn_id=turn_id,
                    expected_session_version=1,
                )
                return "claimed", turn_id
            except ConversationSessionTurnClaimConflict:
                assert not db.in_transaction()
                return "conflict", turn_id

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(attempt, turn_ids))
    winners = [turn_id for outcome, turn_id in outcomes if outcome == "claimed"]
    losers = [turn_id for outcome, turn_id in outcomes if outcome == "conflict"]
    assert len(winners) == len(losers) == 1
    with factory() as db:
        claim = db.get(ConversationSessionTurnClaim, session_id)
        assert claim is not None
        assert claim.active_turn_id == winners[0]
        assert claim.active_turn_id != losers[0]


def test_additive_turn_migration_preserves_existing_rows_and_schema(tmp_path, monkeypatch):
    db_path = tmp_path / "turn-migration.sqlite"
    url = f"sqlite+pysqlite:///{db_path.as_posix()}"
    engine = create_database_engine(url)
    try:
        Base.metadata.create_all(engine)
        ConversationExecutionFence.__table__.drop(engine)
        ConversationSessionTurnClaim.__table__.drop(engine)
        ConversationTurn.__table__.drop(engine)
        next(index for index in ConversationSession.__table__.indexes
             if index.name == "uq_conversation_sessions_id_user_id").drop(engine)
        factory = create_session_factory(engine)
        user_id = _user(factory)
        with factory.begin() as db:
            db.add(Restaurant(
                id="R001", name="Leaf", city="Pune", cuisine="South Indian", description="Test",
                lat="18.520400", lng="73.856700", rating="4.5", open_hours="10-22",
                is_open=True, price_band=2,
            ))
            db.add(Dish(
                id="D0001", restaurant_id="R001", name="Thali", veg_type="veg",
                jain_friendly=True, spice_level=0, allergens=[], price="250.00",
                prep_minutes=20, rating="4.5",
            ))
            db.add(Cart(user_id=user_id, restaurant_id="R001", status="active"))
            db.add(Order(
                user_id=user_id, restaurant_id="R001", status="PLACED", subtotal="250.00",
                delivery_fee="0.00", tax="0.00", total="250.00", currency="INR",
            ))
        session_id = _session(factory, user_id)
        table_names_before = set(inspect(engine).get_table_names())
        table_counts_before = {}
        with engine.connect() as connection:
            for table_name in ("users", "restaurants", "dishes", "carts", "orders", "conversation_sessions"):
                table_counts_before[table_name] = connection.execute(
                    text(f'SELECT count(*) FROM "{table_name}"')
                ).scalar_one()
        monkeypatch.setenv("DATABASE_URL", url)
        root = Path(__file__).resolve().parents[1]
        alembic = Config(str(root / "alembic.ini"))
        command.stamp(alembic, "20261224_03")
        command.upgrade(alembic, "20261225_05")

        # Model a legacy reservation created before the execution marker existed.
        legacy_turn_id = uuid4()
        legacy_key = str(uuid4())
        legacy_fingerprint = fingerprint_chat_request("legacy in progress", session_id)
        with engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO conversation_turns "
                "(id, user_id, idempotency_key, session_id, request_fingerprint, status, "
                "completed_response, created_at, updated_at) "
                "VALUES (:id, :user_id, :key, :session_id, :fingerprint, 'IN_PROGRESS', "
                "NULL, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            ), {
                "id": legacy_turn_id.hex,
                "user_id": user_id.hex,
                "key": legacy_key,
                "session_id": session_id.hex,
                "fingerprint": legacy_fingerprint,
            })
        command.upgrade(alembic, "20261225_06")

        inspector = inspect(engine)
        assert "conversation_turns" in inspector.get_table_names()
        columns = {column["name"] for column in inspector.get_columns("conversation_turns")}
        assert columns == {
            "id", "user_id", "idempotency_key", "session_id", "request_fingerprint",
            "status", "completed_response", "execution_started_at", "created_at", "updated_at",
        }
        fks = inspector.get_foreign_keys("conversation_turns")
        assert {tuple(fk["constrained_columns"]) for fk in fks} == {
            ("user_id",), ("session_id", "user_id")
        }
        unique = inspector.get_unique_constraints("conversation_turns")
        assert any(tuple(item["column_names"]) == ("user_id", "idempotency_key") for item in unique)
        indexes = {index["name"] for index in inspector.get_indexes("conversation_turns")}
        assert {"ix_conversation_turns_user_created_at", "ix_conversation_turns_session_created_at"} <= indexes
        session_indexes = {index["name"] for index in inspector.get_indexes("conversation_sessions")}
        assert "uq_conversation_sessions_id_user_id" in session_indexes
        assert "conversation_session_turn_claims" in inspector.get_table_names()
        claim_columns = {
            column["name"] for column in inspector.get_columns("conversation_session_turn_claims")
        }
        assert claim_columns == {"session_id", "user_id", "active_turn_id", "created_at"}
        claim_fks = inspector.get_foreign_keys("conversation_session_turn_claims")
        assert {tuple(fk["constrained_columns"]) for fk in claim_fks} == {
            ("session_id", "user_id"),
            ("active_turn_id", "session_id", "user_id"),
        }
        assert "uq_conversation_turns_id_session_user" in indexes
        with factory() as db:
            assert db.scalar(select(User.id).where(User.id == user_id)) == user_id
            assert db.scalar(select(ConversationSession.id).where(ConversationSession.id == session_id)) == session_id
            legacy_turn = db.get(ConversationTurn, legacy_turn_id)
            assert legacy_turn is not None
            assert legacy_turn.status == "IN_PROGRESS"
            assert legacy_turn.execution_started_at is not None
        assert {"users", "restaurants", "dishes", "carts", "orders", "conversation_sessions"} <= set(
            inspector.get_table_names()
        )
        assert table_names_before <= set(inspector.get_table_names())
        with engine.connect() as connection:
            for table_name, expected_count in table_counts_before.items():
                assert connection.execute(text(f'SELECT count(*) FROM "{table_name}"')).scalar_one() == expected_count
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "20261225_06"
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1

        # Verify the migrated composite FK rejects a turn associated with a
        # different owner's existing session, and that session deletion cascades.
        other_owner_id = _user(factory)
        with factory() as db:
            db.add(_turn(
                user_id=other_owner_id,
                key=str(uuid4()),
                fingerprint=fingerprint_chat_request("Cross-owner", session_id),
                session_id=session_id,
            ))
            with pytest.raises(IntegrityError):
                db.flush()
            db.rollback()

        with factory.begin() as db:
            migrated_turn = _turn(
                user_id=user_id,
                key=str(uuid4()),
                fingerprint=fingerprint_chat_request("Owned turn", session_id),
                session_id=session_id,
            )
            db.add(migrated_turn)
            db.flush()
            migrated_turn_id = migrated_turn.id
            migrated_claim = ConversationSessionTurnClaim(
                session_id=session_id,
                user_id=user_id,
                active_turn_id=migrated_turn_id,
            )
            db.add(migrated_claim)
        with factory.begin() as db:
            db.delete(db.get(ConversationSession, session_id))
        with factory() as db:
            assert db.get(ConversationTurn, migrated_turn_id) is None
            assert db.get(ConversationSessionTurnClaim, session_id) is None
    finally:
        engine.dispose()


def test_execution_started_revision_sqlite_upgrade_downgrade_reupgrade(tmp_path, monkeypatch):
    """Revision 06 round-trips on an isolated temporary SQLite database only."""
    db_path = (tmp_path / "revision-06-cycle.sqlite").resolve()
    project_root = Path(__file__).resolve().parents[1]
    assert db_path != (project_root / "twiggy_genie.db").resolve()
    assert tmp_path.resolve() in db_path.parents
    url = f"sqlite+pysqlite:///{db_path.as_posix()}"
    engine = create_database_engine(url)
    try:
        # Prepare a revision-03-compatible schema without turn/claim objects,
        # then let Alembic create revisions 04 and 05 through their real chain.
        Base.metadata.create_all(engine)
        ConversationExecutionFence.__table__.drop(engine)
        ConversationSessionTurnClaim.__table__.drop(engine)
        ConversationTurn.__table__.drop(engine)
        next(index for index in ConversationSession.__table__.indexes
             if index.name == "uq_conversation_sessions_id_user_id").drop(engine)
        factory = create_session_factory(engine)
        user_id = _user(factory)
        session_id = _session(factory, user_id)

        monkeypatch.setenv("DATABASE_URL", url)
        configured_path = Path(url.split(":///", 1)[1]).resolve()
        assert configured_path == db_path
        assert configured_path != (project_root / "twiggy_genie.db").resolve()
        alembic = Config(str(project_root / "alembic.ini"))
        command.stamp(alembic, "20261224_03")
        command.upgrade(alembic, "20261225_05")
        with engine.begin() as connection:
            turn_id = uuid4()
            connection.execute(text(
                "INSERT INTO conversation_turns "
                "(id,user_id,idempotency_key,session_id,request_fingerprint,status,"
                "completed_response,created_at,updated_at) "
                "VALUES (:id,:user_id,:key,:session_id,:fingerprint,'IN_PROGRESS',NULL,"
                "CURRENT_TIMESTAMP,CURRENT_TIMESTAMP)"
            ), {
                "id": turn_id.hex,
                "user_id": user_id.hex,
                "key": str(uuid4()),
                "session_id": session_id.hex,
                "fingerprint": fingerprint_chat_request("legacy before revision 06", session_id),
            })

        command.upgrade(alembic, "20261225_06")
        with engine.connect() as connection:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "20261225_06"
            upgraded_columns = {row["name"] for row in inspect(connection).get_columns("conversation_turns")}
            assert "execution_started_at" in upgraded_columns
            row = connection.execute(text(
                "SELECT id,user_id,session_id,status,created_at,execution_started_at "
                "FROM conversation_turns WHERE id=:id"
            ), {"id": turn_id.hex}).mappings().one()
            assert row["status"] == "IN_PROGRESS"
            assert row["execution_started_at"] == row["created_at"]

        command.downgrade(alembic, "20261225_05")
        with engine.connect() as connection:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "20261225_05"
            downgraded_columns = {row["name"] for row in inspect(connection).get_columns("conversation_turns")}
            assert "execution_started_at" not in downgraded_columns
            assert downgraded_columns == {
                "id", "user_id", "idempotency_key", "session_id", "request_fingerprint",
                "status", "completed_response", "created_at", "updated_at",
            }
            row = connection.execute(text(
                "SELECT id,user_id,session_id,status FROM conversation_turns WHERE id=:id"
            ), {"id": turn_id.hex}).mappings().one()
            assert row == {
                "id": turn_id.hex,
                "user_id": user_id.hex,
                "session_id": session_id.hex,
                "status": "IN_PROGRESS",
            }
            fk_shapes = {
                tuple(item["constrained_columns"])
                for item in inspect(connection).get_foreign_keys("conversation_turns")
            }
            assert fk_shapes == {("user_id",), ("session_id", "user_id")}
            indexes = {item["name"] for item in inspect(connection).get_indexes("conversation_turns")}
            assert {
                "ix_conversation_turns_user_created_at",
                "ix_conversation_turns_session_created_at",
                "uq_conversation_turns_id_session_user",
            } <= indexes
            assert connection.execute(text("PRAGMA integrity_check")).scalar_one() == "ok"
            assert connection.execute(text("PRAGMA foreign_key_check")).all() == []
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
            assert connection.execute(text(
                "SELECT user_id FROM conversation_sessions WHERE id=:id"
            ), {"id": session_id.hex}).scalar_one() == user_id.hex

        command.upgrade(alembic, "20261225_06")
        with engine.connect() as connection:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "20261225_06"
            marker = connection.execute(text(
                "SELECT execution_started_at FROM conversation_turns WHERE id=:id"
            ), {"id": turn_id.hex}).scalar_one()
            assert marker is not None
            assert connection.execute(text("PRAGMA integrity_check")).scalar_one() == "ok"
            assert connection.execute(text("PRAGMA foreign_key_check")).all() == []
    finally:
        engine.dispose()


def test_reconciliation_revision_preserves_all_prior_statuses_and_downgrades_safely(tmp_path, monkeypatch):
    db_path = (tmp_path / "revision-07-reconciliation.sqlite").resolve()
    project_root = Path(__file__).resolve().parents[1]
    assert db_path != (project_root / "twiggy_genie.db").resolve()
    url = f"sqlite+pysqlite:///{db_path.as_posix()}"
    engine = create_database_engine(url)
    try:
        Base.metadata.create_all(engine)
        ConversationExecutionFence.__table__.drop(engine)
        ConversationTurnReconciliationAudit.__table__.drop(engine)
        ConversationSessionTurnClaim.__table__.drop(engine)
        ConversationTurn.__table__.drop(engine)
        next(index for index in ConversationSession.__table__.indexes
             if index.name == "uq_conversation_sessions_id_user_id").drop(engine)
        factory = create_session_factory(engine)
        user_id = _user(factory)
        session_id = _session(factory, user_id)
        monkeypatch.setenv("DATABASE_URL", url)
        alembic = Config(str(project_root / "alembic.ini"))
        command.stamp(alembic, "20261224_03")
        command.upgrade(alembic, "20261225_06")

        markers = {
            "IN_PROGRESS": datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc),
            "UNCERTAIN": datetime(2026, 12, 25, 10, 1, tzinfo=timezone.utc),
            "COMPLETED": datetime(2026, 12, 25, 10, 2, tzinfo=timezone.utc),
        }
        original = {}
        with factory.begin() as db:
            for index, prior_status in enumerate(markers):
                turn = _turn(
                    user_id=user_id,
                    key=str(uuid4()),
                    fingerprint=fingerprint_chat_request(
                        f"preserve {prior_status.lower()} across migration {index}", session_id
                    ),
                    session_id=session_id,
                    status=prior_status,
                    response=_response(session_id) if prior_status == "COMPLETED" else None,
                )
                turn.execution_started_at = markers[prior_status]
                db.add(turn)
                db.flush()
                original[prior_status] = {
                    "id": turn.id,
                    "key": turn.idempotency_key,
                    "fingerprint": turn.request_fingerprint,
                    "session_id": turn.session_id,
                    "execution_started_at": turn.execution_started_at,
                }
        in_progress_id = original["IN_PROGRESS"]["id"]
        with factory() as db:
            claim_conversation_session_turn(
                db, user_id=user_id, session_id=session_id, turn_id=in_progress_id,
                expected_session_version=1,
            )

        command.upgrade(alembic, "20261225_07")
        with engine.connect() as connection:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "20261225_07"
            turn_sql = connection.execute(text(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='conversation_turns'"
            )).scalar_one()
            assert "RECONCILED" in turn_sql
            claim = connection.execute(text(
                "SELECT active_turn_id FROM conversation_session_turn_claims WHERE session_id=:id"
            ), {"id": session_id.hex}).scalar_one()
            assert claim == in_progress_id.hex
            assert connection.execute(text("PRAGMA foreign_key_check")).all() == []
        with factory() as db:
            assert db.scalar(select(User.id).where(User.id == user_id)) == user_id
            assert db.get(ConversationSession, session_id).user_id == user_id
            for prior_status, expected in original.items():
                saved = db.get(ConversationTurn, expected["id"])
                assert saved is not None
                assert saved.status == prior_status
                assert saved.idempotency_key == expected["key"]
                assert saved.request_fingerprint == expected["fingerprint"]
                assert saved.session_id == expected["session_id"]
                marker = saved.execution_started_at
                if marker is not None and marker.tzinfo is None:
                    marker = marker.replace(tzinfo=timezone.utc)
                assert marker == expected["execution_started_at"]
                assert saved.user_id == user_id

        # With no RECONCILED rows or audit records, downgrade must restore the
        # revision-06 checks without changing turn/session/user/claim records.
        command.downgrade(alembic, "20261225_06")
        with engine.connect() as connection:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "20261225_06"
            old_turn_sql = connection.execute(text(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='conversation_turns'"
            )).scalar_one()
            assert "RECONCILED" not in old_turn_sql
            assert "conversation_turn_reconciliation_audits" not in inspect(connection).get_table_names()
            assert connection.execute(text("PRAGMA integrity_check")).scalar_one() == "ok"
            assert connection.execute(text("PRAGMA foreign_key_check")).all() == []
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
        with factory() as db:
            assert db.scalar(select(User.id).where(User.id == user_id)) == user_id
            assert db.get(ConversationSession, session_id).user_id == user_id
            assert db.get(ConversationSessionTurnClaim, session_id).active_turn_id == in_progress_id
            for prior_status, expected in original.items():
                saved = db.get(ConversationTurn, expected["id"])
                assert saved.status == prior_status
                assert saved.idempotency_key == expected["key"]
                assert saved.request_fingerprint == expected["fingerprint"]
                marker = saved.execution_started_at
                if marker is not None and marker.tzinfo is None:
                    marker = marker.replace(tzinfo=timezone.utc)
                assert marker == expected["execution_started_at"]

        command.upgrade(alembic, "20261225_07")
        with engine.connect() as connection:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "20261225_07"
            assert "RECONCILED" in connection.execute(text(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='conversation_turns'"
            )).scalar_one()
            assert connection.execute(text("PRAGMA integrity_check")).scalar_one() == "ok"
            assert connection.execute(text("PRAGMA foreign_key_check")).all() == []

        with factory() as db:
            audit = reconcile_conversation_turn(
                db,
                user_id=user_id,
                turn_id=in_progress_id,
                expected_status="IN_PROGRESS",
                operator_id="operator-42",
                reason_code="OPERATOR_REVIEW_COMPLETE",
                evidence_reference="INC-2026-42",
            )
            assert audit.turn_id == in_progress_id
            assert set(ConversationTurnReconciliationAudit.__table__.columns.keys()) == {
                "id", "turn_id", "operator_id", "reconciled_at", "reason_code",
                "evidence_reference", "prior_status",
            }
        with factory() as db:
            saved = db.get(ConversationTurn, in_progress_id)
            assert saved.status == "RECONCILED"
            assert saved.completed_response is None
            marker = saved.execution_started_at
            if marker is not None and marker.tzinfo is None:
                marker = marker.replace(tzinfo=timezone.utc)
            assert marker == original["IN_PROGRESS"]["execution_started_at"]
            assert db.get(ConversationSessionTurnClaim, session_id) is None
            audit = db.scalar(select(ConversationTurnReconciliationAudit).where(
                ConversationTurnReconciliationAudit.turn_id == in_progress_id
            ))
            assert audit.operator_id == "operator-42"
            assert audit.prior_status == "IN_PROGRESS"

        with engine.begin() as connection:
            with pytest.raises(IntegrityError):
                connection.execute(text(
                    "UPDATE conversation_turn_reconciliation_audits "
                    "SET reason_code='ALTERED' WHERE turn_id=:id"
                ), {"id": in_progress_id.hex})
        with engine.begin() as connection:
            with pytest.raises(IntegrityError):
                connection.execute(text(
                    "DELETE FROM conversation_turn_reconciliation_audits WHERE turn_id=:id"
                ), {"id": in_progress_id.hex})
        with engine.connect() as connection:
            assert connection.execute(text("PRAGMA integrity_check")).scalar_one() == "ok"
            assert connection.execute(text("PRAGMA foreign_key_check")).all() == []
            assert connection.execute(text("SELECT count(*) FROM conversation_turn_reconciliation_audits")).scalar_one() == 1

        # The app's configured FK-enabled connections must prevent deleting the
        # reconciled turn directly or through either cascading parent.
        delete_attempts = (
            delete(ConversationTurn).where(ConversationTurn.id == in_progress_id),
            delete(ConversationSession).where(ConversationSession.id == session_id),
            delete(User).where(User.id == user_id),
        )
        for statement in delete_attempts:
            with factory.begin() as db:
                assert db.connection().exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
            with pytest.raises(IntegrityError):
                with factory.begin() as db:
                    db.execute(statement)
            with factory() as db:
                saved = db.get(ConversationTurn, in_progress_id)
                evidence = db.scalar(select(ConversationTurnReconciliationAudit).where(
                    ConversationTurnReconciliationAudit.turn_id == in_progress_id
                ))
                assert saved is not None and saved.status == "RECONCILED"
                assert saved.idempotency_key == original["IN_PROGRESS"]["key"]
                assert saved.request_fingerprint == original["IN_PROGRESS"]["fingerprint"]
                assert db.get(ConversationSession, session_id) is not None
                assert db.get(User, user_id) is not None
                assert evidence is not None
            with engine.connect() as connection:
                assert connection.execute(text("PRAGMA integrity_check")).scalar_one() == "ok"
                assert connection.execute(text("PRAGMA foreign_key_check")).all() == []

        # Downgrade must preserve durable audit evidence by refusing destructive reversal.
        with pytest.raises(RuntimeError, match="preserve the audit history"):
            command.downgrade(alembic, "20261225_06")
        with engine.connect() as connection:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "20261225_07"
            assert connection.execute(text("PRAGMA integrity_check")).scalar_one() == "ok"
            assert connection.execute(text("PRAGMA foreign_key_check")).all() == []
            assert connection.execute(text(
                "SELECT count(*) FROM conversation_turn_reconciliation_audits"
            )).scalar_one() == 1
        with factory() as db:
            saved = db.get(ConversationTurn, in_progress_id)
            assert saved.status == "RECONCILED"
            assert saved.idempotency_key == original["IN_PROGRESS"]["key"]
            assert saved.request_fingerprint == original["IN_PROGRESS"]["fingerprint"]
            assert db.get(ConversationTurnReconciliationAudit, audit.id) is not None
    finally:
        engine.dispose()


def test_execution_fence_activation_binds_claim_and_allocates_monotonic_session_generations(turn_db):
    _engine, factory = turn_db
    owner_id = _user(factory)
    session_id = _session(factory, owner_id)
    turns = []
    for label in ("first", "second"):
        with factory.begin() as db:
            turn = _turn(
                user_id=owner_id,
                key=str(uuid4()),
                fingerprint=fingerprint_chat_request(f"fence {label}", session_id),
                session_id=session_id,
            )
            db.add(turn)
            db.flush()
            turns.append(turn.id)

    first_id, second_id = turns
    with factory() as db:
        with pytest.raises(ConversationExecutionFenceConflict):
            activate_conversation_execution_fence(db, user_id=owner_id, turn_id=first_id, expected_session_version=1)
        assert not db.in_transaction()
        assert claim_conversation_session_turn(
            db, user_id=owner_id, session_id=session_id,
            turn_id=first_id, expected_session_version=1,
        )
        first = activate_conversation_execution_fence(db, user_id=owner_id, turn_id=first_id, expected_session_version=1)
        assert first.session_id == session_id
        assert first.generation == 1
        assert not db.in_transaction()
        saved_first = db.get(ConversationTurn, first_id)
        assert saved_first.execution_started_at is not None
        assert db.get(ConversationExecutionFence, first.execution_id).state == "ACTIVE"
        assert validate_conversation_execution_fence(
            db, user_id=owner_id, turn_id=first_id, execution_id=first.execution_id,
            generation=1, session_id=session_id,
        )
        db.rollback()
        with pytest.raises(ConversationExecutionFenceConflict):
            release_conversation_session_turn_claim(
                db, user_id=owner_id, session_id=session_id, turn_id=first_id
            )
        assert not db.in_transaction()

        with pytest.raises(ConversationExecutionFenceConflict):
            activate_conversation_execution_fence(db, user_id=owner_id, turn_id=first_id, expected_session_version=1)
        assert not db.in_transaction()
        assert not validate_conversation_execution_fence(
            db, user_id=uuid4(), turn_id=first_id, execution_id=first.execution_id,
            generation=1, session_id=session_id,
        )
        assert not validate_conversation_execution_fence(
            db, user_id=owner_id, turn_id=uuid4(), execution_id=first.execution_id,
            generation=1, session_id=session_id,
        )
        assert not validate_conversation_execution_fence(
            db, user_id=owner_id, turn_id=first_id, execution_id=first.execution_id,
            generation=2, session_id=session_id,
        )
        assert not validate_conversation_execution_fence(
            db, user_id=owner_id, turn_id=first_id, execution_id=first.execution_id,
            generation=1, session_id=uuid4(),
        )
        db.rollback()

        assert revoke_conversation_execution_fence(
            db, user_id=owner_id, turn_id=first_id, execution_id=first.execution_id,
            generation=1, session_id=session_id,
        )
        assert not validate_conversation_execution_fence(
            db, user_id=owner_id, turn_id=first_id, execution_id=first.execution_id,
            generation=1, session_id=session_id,
        )
        db.rollback()
        with pytest.raises(ConversationExecutionFenceConflict):
            revoke_conversation_execution_fence(
                db, user_id=owner_id, turn_id=first_id, execution_id=first.execution_id,
                generation=1, session_id=session_id,
            )
        assert not db.in_transaction()
        with pytest.raises(ConversationExecutionFenceConflict):
            activate_conversation_execution_fence(db, user_id=owner_id, turn_id=first_id, expected_session_version=1)
        assert not db.in_transaction()

        with factory.begin() as update_db:
            update_db.execute(update(ConversationTurn).where(
                ConversationTurn.id == first_id
            ).values(status="UNCERTAIN"))
        assert release_conversation_session_turn_claim(
            db, user_id=owner_id, session_id=session_id, turn_id=first_id
        )
        assert claim_conversation_session_turn(
            db, user_id=owner_id, session_id=session_id,
            turn_id=second_id, expected_session_version=1,
        )
        second = activate_conversation_execution_fence(db, user_id=owner_id, turn_id=second_id, expected_session_version=1)
        assert second.generation == 2
        assert second.execution_id != first.execution_id
        with factory() as verify:
            assert verify.get(ConversationSession, session_id).execution_generation == 2


def test_new_session_fence_is_turn_scoped_and_needs_no_claim(turn_db):
    _engine, factory = turn_db
    owner_id = _user(factory)
    ids = []
    with factory.begin() as db:
        for message in ("new session one", "new session two"):
            turn = _turn(
                user_id=owner_id,
                key=str(uuid4()),
                fingerprint=fingerprint_chat_request(message),
                session_id=None,
            )
            db.add(turn)
            db.flush()
            ids.append(turn.id)
    with factory() as db:
        first = activate_conversation_execution_fence(db, user_id=owner_id, turn_id=ids[0], expected_session_version=None)
        second = activate_conversation_execution_fence(db, user_id=owner_id, turn_id=ids[1], expected_session_version=None)
        assert first.session_id is None and second.session_id is None
        assert first.generation == second.generation == 1
        assert first.execution_id != second.execution_id
        first_row = db.get(ConversationExecutionFence, first.execution_id)
        second_row = db.get(ConversationExecutionFence, second.execution_id)
        assert first_row.generation_scope_kind == second_row.generation_scope_kind == "TURN"
        assert first_row.generation_scope_id == ids[0]
        assert second_row.generation_scope_id == ids[1]
        assert db.get(ConversationSessionTurnClaim, uuid4()) is None


def test_execution_fence_activation_requires_the_observed_session_version(turn_db):
    _engine, factory = turn_db
    owner_id = _user(factory)
    session_id = _session(factory, owner_id)
    with factory.begin() as db:
        turn = _turn(
            user_id=owner_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("stale activation version", session_id),
            session_id=session_id,
        )
        db.add(turn)
        db.flush()
        turn_id = turn.id
    with factory() as db:
        assert claim_conversation_session_turn(
            db, user_id=owner_id, session_id=session_id,
            turn_id=turn_id, expected_session_version=1,
        )
    with factory.begin() as db:
        db.execute(update(ConversationSession).where(
            ConversationSession.id == session_id
        ).values(version=2))
    with factory() as db:
        for invalid_version in (None, True, 0, -1, "2", 1):
            with pytest.raises(ConversationExecutionFenceConflict):
                activate_conversation_execution_fence(
                    db, user_id=owner_id, turn_id=turn_id,
                    expected_session_version=invalid_version,
                )
            assert not db.in_transaction()
    with factory() as db:
        assert db.get(ConversationTurn, turn_id).execution_started_at is None
        assert db.get(ConversationSession, session_id).execution_generation == 0
        claim = db.get(ConversationSessionTurnClaim, session_id)
        assert claim is not None and claim.active_turn_id == turn_id
        assert db.scalar(select(ConversationExecutionFence.execution_id)) is None


@pytest.mark.parametrize("status,marker", [
    ("IN_PROGRESS", datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)),
    ("UNCERTAIN", None),
    ("COMPLETED", None),
    ("RECONCILED", None),
])
def test_execution_fence_rejects_legacy_marker_wrong_owner_and_terminal_turns(
    turn_db, status, marker
):
    _engine, factory = turn_db
    owner_id = _user(factory)
    session_id = _session(factory, owner_id)
    with factory.begin() as db:
        turn = _turn(
            user_id=owner_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request(f"fence rejects {status}", session_id),
            session_id=session_id,
            status=status,
            response=_response(session_id) if status == "COMPLETED" else None,
        )
        turn.execution_started_at = marker
        db.add(turn)
        db.flush()
        turn_id = turn.id
    with factory() as db:
        with pytest.raises(ConversationExecutionFenceConflict):
            activate_conversation_execution_fence(db, user_id=uuid4(), turn_id=turn_id, expected_session_version=1)
        assert not db.in_transaction()
        with pytest.raises(ConversationExecutionFenceConflict):
            activate_conversation_execution_fence(db, user_id=owner_id, turn_id=turn_id, expected_session_version=1)
        assert not db.in_transaction()
        assert db.scalar(select(ConversationExecutionFence.execution_id)) is None
        assert db.get(ConversationSession, session_id).execution_generation == 0


def test_execution_fence_finish_is_conditional_and_terminal(turn_db):
    _engine, factory = turn_db
    owner_id = _user(factory)
    session_id = _session(factory, owner_id)
    with factory.begin() as db:
        turn = _turn(
            user_id=owner_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("finish fence", session_id),
            session_id=session_id,
        )
        db.add(turn)
        db.flush()
        turn_id = turn.id
    with factory() as db:
        claim_conversation_session_turn(
            db, user_id=owner_id, session_id=session_id,
            turn_id=turn_id, expected_session_version=1,
        )
        identity = activate_conversation_execution_fence(db, user_id=owner_id, turn_id=turn_id, expected_session_version=1)
        with pytest.raises(ConversationExecutionFenceConflict):
            finish_conversation_execution_fence(
                db, user_id=owner_id, turn_id=turn_id,
                execution_id=identity.execution_id, generation=identity.generation,
                session_id=session_id,
            )
        assert not db.in_transaction()
        with factory.begin() as update_db:
            update_db.execute(update(ConversationTurn).where(
                ConversationTurn.id == turn_id
            ).values(status="COMPLETED", completed_response=_response(session_id)))
        assert finish_conversation_execution_fence(
            db, user_id=owner_id, turn_id=turn_id,
            execution_id=identity.execution_id, generation=identity.generation,
            session_id=session_id,
        )
        assert db.get(ConversationExecutionFence, identity.execution_id).state == "FINISHED"
        db.rollback()
        with pytest.raises(ConversationExecutionFenceConflict):
            activate_conversation_execution_fence(db, user_id=owner_id, turn_id=turn_id, expected_session_version=1)
        assert not db.in_transaction()
        with pytest.raises(ConversationExecutionFenceConflict):
            revoke_conversation_execution_fence(
                db, user_id=owner_id, turn_id=turn_id,
                execution_id=identity.execution_id, generation=identity.generation,
                session_id=session_id,
            )
        assert not db.in_transaction()


def test_execution_fence_activation_failure_rolls_back_marker_and_generation(turn_db):
    engine, factory = turn_db
    owner_id = _user(factory)
    session_id = _session(factory, owner_id)
    with factory.begin() as db:
        turn = _turn(
            user_id=owner_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("rollback fence", session_id),
            session_id=session_id,
        )
        db.add(turn)
        db.flush()
        turn_id = turn.id
    with factory() as db:
        claim_conversation_session_turn(
            db, user_id=owner_id, session_id=session_id,
            turn_id=turn_id, expected_session_version=1,
        )
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TRIGGER fail_fence_insert BEFORE INSERT ON conversation_execution_fences "
            "BEGIN SELECT RAISE(ABORT, 'test fence insert failure'); END"
        ))
    with factory() as db:
        with pytest.raises(IntegrityError):
            activate_conversation_execution_fence(db, user_id=owner_id, turn_id=turn_id, expected_session_version=1)
        assert not db.in_transaction()
    with factory() as db:
        assert db.get(ConversationTurn, turn_id).execution_started_at is None
        assert db.get(ConversationSession, session_id).execution_generation == 0
        assert db.scalar(select(ConversationExecutionFence.execution_id)) is None


def test_reconciliation_atomically_revokes_matching_execution_fence(turn_db):
    _engine, factory = turn_db
    owner_id = _user(factory)
    session_id = _session(factory, owner_id)
    with factory.begin() as db:
        turn = _turn(
            user_id=owner_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("reconcile active fence", session_id),
            session_id=session_id,
        )
        db.add(turn)
        db.flush()
        turn_id = turn.id
    with factory() as db:
        claim_conversation_session_turn(
            db, user_id=owner_id, session_id=session_id,
            turn_id=turn_id, expected_session_version=1,
        )
        identity = activate_conversation_execution_fence(db, user_id=owner_id, turn_id=turn_id, expected_session_version=1)
        audit = reconcile_conversation_turn(
            db, user_id=owner_id, turn_id=turn_id, expected_status="IN_PROGRESS",
            operator_id="operator-42", reason_code="OPERATOR_REVIEW_COMPLETE",
            evidence_reference="INC-2026-42",
        )
        audit_id = audit.id
        assert audit.turn_id == turn_id
        assert db.get(ConversationExecutionFence, identity.execution_id).state == "REVOKED"
        assert db.get(ConversationSessionTurnClaim, session_id) is None
        assert db.get(ConversationTurn, turn_id).status == "RECONCILED"
        db.rollback()
    with factory() as db:
        assert db.get(ConversationExecutionFence, identity.execution_id).state == "REVOKED"
        assert db.get(ConversationSessionTurnClaim, session_id) is None
        assert db.get(ConversationTurn, turn_id).status == "RECONCILED"
        assert db.get(ConversationTurnReconciliationAudit, audit_id) is not None


def test_execution_fence_concurrent_duplicate_activation_has_one_winner(turn_db):
    _engine, factory = turn_db
    owner_id = _user(factory)
    session_id = _session(factory, owner_id)
    with factory.begin() as db:
        turn = _turn(
            user_id=owner_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("concurrent fence", session_id),
            session_id=session_id,
        )
        db.add(turn)
        db.flush()
        turn_id = turn.id
    with factory() as db:
        claim_conversation_session_turn(
            db, user_id=owner_id, session_id=session_id,
            turn_id=turn_id, expected_session_version=1,
        )
    barrier = Barrier(2)

    def attempt():
        with factory() as db:
            barrier.wait()
            try:
                return activate_conversation_execution_fence(db, user_id=owner_id, turn_id=turn_id, expected_session_version=1)
            except ConversationExecutionFenceConflict:
                return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _index: attempt(), range(2)))
    assert sum(result is not None for result in results) == 1
    with factory() as db:
        assert db.get(ConversationSession, session_id).execution_generation == 1
        assert db.scalar(select(ConversationExecutionFence.turn_id).where(
            ConversationExecutionFence.turn_id == turn_id
        )) == turn_id


@pytest.mark.parametrize("first_operation", ["activation", "release"])
def test_fence_activation_and_claim_release_serialize_without_active_fence_orphan(
    turn_db, monkeypatch, first_operation
):
    """Force both lock orderings with separate file-backed SQLite sessions.

    Events pause an operation only after it has acquired the shared session-row
    write lock. The other operation then reaches the same lock before the first
    is allowed to commit. No sleeps or scheduling assumptions are involved.
    """
    engine, factory = turn_db
    owner_id = _user(factory)
    session_id = _session(factory, owner_id)
    with factory.begin() as db:
        turn = _turn(
            user_id=owner_id,
            key=str(uuid4()),
            fingerprint=fingerprint_chat_request("activation release race", session_id),
            session_id=session_id,
        )
        db.add(turn)
        db.flush()
        turn_id = turn.id
    with factory() as db:
        assert claim_conversation_session_turn(
            db, user_id=owner_id, session_id=session_id,
            turn_id=turn_id, expected_session_version=1,
        )

    original_serialize = conversation_turns_service._serialize_session_fence_operations
    operation_context = local()
    first_has_lock = Event()
    other_is_waiting = Event()
    allow_first_to_finish = Event()

    def controlled_serialize(db, *, user_id, session_id):
        name = operation_context.operation
        if name == first_operation:
            original_serialize(db, user_id=user_id, session_id=session_id)
            first_has_lock.set()
            assert allow_first_to_finish.wait(timeout=10)
            return
        return original_serialize(db, user_id=user_id, session_id=session_id)

    def before_session_write(_connection, _cursor, statement, _parameters, _context, _many):
        normalized = statement.upper().replace(" ", "")
        if (
            operation_context.operation != first_operation
            and normalized.startswith("UPDATECONVERSATION_SESSIONSSETEXECUTION_GENERATION")
        ):
            # This callback runs immediately before the second connection issues
            # its database write, while the first worker still holds the row/
            # database writer lock.
            other_is_waiting.set()

    monkeypatch.setattr(
        conversation_turns_service,
        "_serialize_session_fence_operations",
        controlled_serialize,
    )
    event.listen(engine, "before_cursor_execute", before_session_write)

    def activate():
        operation_context.operation = "activation"
        with factory() as db:
            try:
                activate_conversation_execution_fence(db, user_id=owner_id, turn_id=turn_id, expected_session_version=1)
                assert not db.in_transaction()
                return "activated"
            except ConversationExecutionFenceConflict:
                assert not db.in_transaction()
                return "conflict"

    def release():
        operation_context.operation = "release"
        with factory() as db:
            try:
                release_conversation_session_turn_claim(
                    db, user_id=owner_id, session_id=session_id, turn_id=turn_id
                )
                assert not db.in_transaction()
                return "released"
            except ConversationExecutionFenceConflict:
                assert not db.in_transaction()
                return "conflict"
            except ConversationSessionTurnClaimConflict:
                assert not db.in_transaction()
                return "conflict"

    try:
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="race") as pool:
            if first_operation == "activation":
                first_future = pool.submit(activate)
                assert first_has_lock.wait(timeout=10)
                second_future = pool.submit(release)
                assert other_is_waiting.wait(timeout=10)
                allow_first_to_finish.set()
            else:
                first_future = pool.submit(release)
                assert first_has_lock.wait(timeout=10)
                second_future = pool.submit(activate)
                assert other_is_waiting.wait(timeout=10)
                allow_first_to_finish.set()
            results = (first_future.result(timeout=10), second_future.result(timeout=10))
    finally:
        event.remove(engine, "before_cursor_execute", before_session_write)

    with factory() as db:
        claim = db.get(ConversationSessionTurnClaim, session_id)
        fence = db.scalar(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == turn_id
        ))
        saved_turn = db.get(ConversationTurn, turn_id)
        session = db.get(ConversationSession, session_id)
        if first_operation == "activation":
            assert results == ("activated", "conflict")
            assert claim is not None and claim.active_turn_id == turn_id
            assert fence is not None and fence.state == "ACTIVE"
            assert saved_turn.execution_started_at is not None
            assert session.execution_generation == 1
        else:
            assert results == ("released", "conflict")
            assert claim is None
            assert fence is None
            assert saved_turn.execution_started_at is None
            assert saved_turn.status == "IN_PROGRESS"
            assert session.execution_generation == 0
        if fence is not None and fence.state == "ACTIVE":
            assert claim is not None
            assert claim.active_turn_id == fence.turn_id


def test_execution_fence_revision_08_migration_upgrade_downgrade_reupgrade(tmp_path, monkeypatch):
    db_path = (tmp_path / "revision-08-fences.sqlite").resolve()
    project_root = Path(__file__).resolve().parents[1]
    assert db_path != (project_root / "twiggy_genie.db").resolve()
    url = f"sqlite+pysqlite:///{db_path.as_posix()}"
    engine = create_database_engine(url)
    try:
        Base.metadata.create_all(engine)
        ConversationExecutionFence.__table__.drop(engine)
        next(index for index in ConversationTurn.__table__.indexes
             if index.name == "uq_conversation_turns_id_user_id").drop(engine)
        with engine.begin() as connection:
            operations = Operations(MigrationContext.configure(connection))
            with operations.batch_alter_table("conversation_sessions") as batch:
                batch.drop_constraint(
                    "ck_conversation_sessions_execution_generation_nonnegative",
                    type_="check",
                )
                batch.drop_column("execution_generation")
        factory = create_session_factory(engine)
        owner_id = _user(factory)
        session_id = uuid4()
        turn_id = uuid4()
        key = str(uuid4())
        fingerprint = fingerprint_chat_request("legacy fence migration", session_id)
        with engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO conversation_sessions "
                "(id,user_id,conversation_state,version,created_at,updated_at) "
                "VALUES (:id,:owner,'{\"messages\":[]}',1,CURRENT_TIMESTAMP,CURRENT_TIMESTAMP)"
            ), {"id": session_id.hex, "owner": owner_id.hex})
            connection.execute(text(
                "INSERT INTO conversation_turns "
                "(id,user_id,idempotency_key,session_id,request_fingerprint,status,"
                "execution_started_at,completed_response,created_at,updated_at) "
                "VALUES (:id,:owner,:key,:session,:fingerprint,'IN_PROGRESS',"
                "'2026-12-25 12:00:00',NULL,CURRENT_TIMESTAMP,CURRENT_TIMESTAMP)"
            ), {
                "id": turn_id.hex, "owner": owner_id.hex, "key": key,
                "session": session_id.hex, "fingerprint": fingerprint,
            })
        monkeypatch.setenv("DATABASE_URL", url)
        alembic = Config(str(project_root / "alembic.ini"))
        command.stamp(alembic, "20261225_07")
        command.upgrade(alembic, "20261225_08")
        with engine.connect() as connection:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "20261225_08"
            assert "execution_generation" in {
                column["name"] for column in inspect(connection).get_columns("conversation_sessions")
            }
            columns = {column["name"] for column in inspect(connection).get_columns("conversation_execution_fences")}
            assert columns == {
                "execution_id", "turn_id", "user_id", "session_id", "generation_scope_kind",
                "generation_scope_id", "generation", "state", "created_at", "updated_at",
            }
            fence_fks = inspect(connection).get_foreign_keys("conversation_execution_fences")
            assert {tuple(fk["constrained_columns"]) for fk in fence_fks} == {
                ("turn_id", "user_id"),
                ("session_id", "user_id"),
                ("turn_id", "session_id", "user_id"),
            }
            assert connection.execute(text("PRAGMA foreign_key_check")).all() == []
        with factory() as db:
            preserved = db.get(ConversationTurn, turn_id)
            assert preserved.status == "IN_PROGRESS"
            assert preserved.execution_started_at is not None
            assert db.scalar(select(ConversationExecutionFence.execution_id)) is None
            db.rollback()
            with pytest.raises(ConversationExecutionFenceConflict):
                activate_conversation_execution_fence(db, user_id=owner_id, turn_id=turn_id, expected_session_version=1)

        command.downgrade(alembic, "20261225_07")
        with engine.connect() as connection:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "20261225_07"
            assert "conversation_execution_fences" not in inspect(connection).get_table_names()
            assert "execution_generation" not in {
                column["name"] for column in inspect(connection).get_columns("conversation_sessions")
            }
            assert connection.execute(text("PRAGMA integrity_check")).scalar_one() == "ok"
            assert connection.execute(text("PRAGMA foreign_key_check")).all() == []
        with factory() as db:
            preserved = db.get(ConversationTurn, turn_id)
            assert preserved.status == "IN_PROGRESS"
            assert preserved.execution_started_at is not None

        command.upgrade(alembic, "20261225_08")
        with engine.connect() as connection:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "20261225_08"
            assert connection.execute(text("PRAGMA integrity_check")).scalar_one() == "ok"
            assert connection.execute(text("PRAGMA foreign_key_check")).all() == []
        with factory.begin() as db:
            live_turn = _turn(
                user_id=owner_id,
                key=str(uuid4()),
                fingerprint=fingerprint_chat_request("fence retained on downgrade", session_id),
                session_id=session_id,
            )
            db.add(live_turn)
            db.flush()
            live_turn_id = live_turn.id
        with factory() as db:
            assert claim_conversation_session_turn(
                db, user_id=owner_id, session_id=session_id,
                turn_id=live_turn_id, expected_session_version=1,
            )
            live_identity = activate_conversation_execution_fence(
                db, user_id=owner_id, turn_id=live_turn_id, expected_session_version=1
            )
        with pytest.raises(RuntimeError, match="execution-fence records exist"):
            command.downgrade(alembic, "20261225_07")
        with engine.connect() as connection:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "20261225_08"
            assert connection.execute(text("PRAGMA integrity_check")).scalar_one() == "ok"
            assert connection.execute(text("PRAGMA foreign_key_check")).all() == []
        with factory() as db:
            retained = db.get(ConversationExecutionFence, live_identity.execution_id)
            assert retained.state == "ACTIVE"
    finally:
        engine.dispose()
