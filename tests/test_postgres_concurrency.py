"""Opt-in PostgreSQL READ COMMITTED concurrency checks for chat turns/fences.

Each test uses the isolated, marked-schema fixture from
``test_postgres_migrations``. Workers use independent SQLAlchemy Sessions and
connections; no SQLite lock behavior is used as evidence for PostgreSQL.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier, Event, Lock, local
from uuid import UUID, uuid4

import pytest
from pydantic import SecretStr
from sqlalchemy import and_, create_engine, delete, event, select, text, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

pytest_plugins = ("test_postgres_migrations",)

from alembic import command

from backend.app.models import (
    Cart,
    CartItem,
    ConversationExecutionFence,
    ConversationSession,
    ConversationSessionTurnClaim,
    ConversationTurn,
    User,
)
from backend.app.config import Settings
from backend.app.services.commerce_execution_authorization import (
    CartExecutionGrantDenied,
    authorize_cart_mutation_in_transaction,
)
from backend.app.services import conversation_turns as turn_service
from backend.app.services.conversation_turns import (
    ConversationExecutionFenceConflict,
    ConversationSessionTurnClaimConflict,
    ConversationTurnAlreadyExists,
    ConversationTurnFingerprintConflict,
    activate_conversation_execution_fence,
    claim_conversation_session_turn,
    finish_conversation_execution_fence,
    finish_conversation_execution_fence_in_transaction,
    fingerprint_chat_request,
    mark_conversation_turn_uncertain_and_revoke_fence,
    reconcile_conversation_turn,
    release_conversation_session_turn_claim,
    release_conversation_session_turn_claim_in_transaction,
    reserve_conversation_turn,
    revoke_conversation_execution_fence,
    validate_conversation_execution_fence,
)
from backend.app.services.execution_grants import (
    issue_execution_grant,
    verify_execution_grant,
)


_GRANT_KEY_DIR = Path(__file__).parent / "fixtures" / "execution_grant_test_keys"
_GRANT_PRIVATE = (_GRANT_KEY_DIR / "signer_a_private.pem").read_text(encoding="ascii")
_GRANT_PUBLIC = (_GRANT_KEY_DIR / "signer_a_public.pem").read_text(encoding="ascii")
_CART_GRANT_SETTINGS = Settings(
    _env_file=None,
    jwt_secret_key=SecretStr("postgres-cart-fence-test-secret-32-bytes!"),
    execution_grant_private_key=SecretStr(_GRANT_PRIVATE),
    execution_grant_active_kid="postgres-cart-test",
    execution_grant_public_keys={"postgres-cart-test": _GRANT_PUBLIC},
)


@pytest.fixture
def postgres_chat_db(postgres_migration_context):
    context = postgres_migration_context
    command.upgrade(context.alembic, "head")
    assert context.engine.dialect.name == "postgresql"
    with context.engine.connect() as connection:
        assert connection.get_isolation_level() == "READ COMMITTED"
    factory = sessionmaker(bind=context.engine, expire_on_commit=False)
    return context.engine, factory


def _seed_owner_and_session(factory: sessionmaker) -> tuple[UUID, UUID]:
    user_id, session_id = uuid4(), uuid4()
    with factory.begin() as db:
        db.add(User(id=user_id))
        db.add(ConversationSession(
            id=session_id,
            user_id=user_id,
            conversation_state={"messages": []},
            version=1,
            execution_generation=0,
        ))
    return user_id, session_id


def _reserve(
    factory: sessionmaker,
    *,
    user_id: UUID,
    message: str,
    session_id: UUID | None,
    idempotency_key: UUID | None = None,
    expected_session_version: int = 1,
) -> UUID:
    with factory() as db:
        turn = reserve_conversation_turn(
            db,
            user_id=user_id,
            idempotency_key=idempotency_key or uuid4(),
            request_fingerprint=fingerprint_chat_request(message, session_id),
            session_id=session_id,
        )
        turn_id = turn.id
    if session_id is not None:
        # Record independently that the claim INSERT ... SELECT source has one
        # eligible row. This distinguishes fixture/predicate mistakes from a
        # driver result-reporting issue in the INSERT statement itself.
        with factory() as db:
            eligible = db.execute(
                select(
                    ConversationSession.id,
                    ConversationSession.version,
                    ConversationTurn.id,
                    ConversationTurn.status,
                )
                .select_from(ConversationSession)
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
            ).one_or_none()
            assert eligible == (session_id, expected_session_version, turn_id, "IN_PROGRESS")
    return turn_id


def _seed_active_execution(factory: sessionmaker) -> tuple[UUID, UUID, object, object]:
    user_id, session_id = _seed_owner_and_session(factory)
    turn_id = _reserve(
        factory,
        user_id=user_id,
        message="protected cart mutation",
        session_id=session_id,
    )
    with factory() as db:
        claim_conversation_session_turn(
            db,
            user_id=user_id,
            session_id=session_id,
            turn_id=turn_id,
            expected_session_version=1,
        )
    with factory() as db:
        identity = activate_conversation_execution_fence(
            db,
            user_id=user_id,
            turn_id=turn_id,
            expected_session_version=1,
        )
    with factory() as db:
        token = issue_execution_grant(
            db, identity=identity, settings=_CART_GRANT_SETTINGS
        )
    claims = verify_execution_grant(token, settings=_CART_GRANT_SETTINGS)
    return user_id, turn_id, identity, claims


def _postgres_connection_identity(db: Session) -> dict[str, object]:
    """Describe the physical PostgreSQL relation resolution without secrets."""
    row = db.execute(text(
        "SELECT pg_backend_pid() AS backend_pid, current_database() AS database_name, "
        "current_schema() AS schema_name, current_setting('search_path') AS search_path, "
        "current_setting('transaction_isolation') AS transaction_isolation, "
        "to_regclass(:table_name)::text AS claim_relation, "
        "to_regclass(:table_name)::oid::bigint AS claim_relation_oid"
    ), {"table_name": ConversationSessionTurnClaim.__tablename__}).mappings().one()
    return dict(row)


def _fresh_worker_session(engine):
    """Yield a Session that explicitly owns its dedicated worker connection."""
    @contextmanager
    def worker():
        with engine.connect() as connection:
            with Session(
                bind=connection,
                expire_on_commit=False,
                join_transaction_mode="control_fully",
            ) as db:
                yield db, id(connection.connection.driver_connection), connection
    return worker


def test_postgres_duplicate_idempotency_reservation_has_one_winner(postgres_chat_db):
    engine, factory = postgres_chat_db
    user_id = uuid4()
    with factory.begin() as db:
        db.add(User(id=user_id))
    key = uuid4()
    message = "parallel reservation fixture"
    fingerprint = fingerprint_chat_request(message)
    precheck_barrier = Barrier(2, timeout=8)
    connection_ids: set[int] = set()
    connection_ids_lock = Lock()
    precheck_count = 0
    precheck_count_lock = Lock()

    def synchronize_precheck(_connection, _cursor, statement, _parameters, _context, _many):
        nonlocal precheck_count
        normalized = statement.lower()
        if normalized.lstrip().startswith("select") and "conversation_turns" in normalized \
                and "idempotency_key" in normalized:
            with precheck_count_lock:
                first_two = precheck_count < 2
                if first_two:
                    precheck_count += 1
            if first_two:
                precheck_barrier.wait(timeout=8)

    event.listen(engine, "before_cursor_execute", synchronize_precheck)

    def reserve_worker():
        worker = _fresh_worker_session(engine)
        with worker() as (db, connection_id, _connection):
            # Event is only a lock-protected set guard; the DB barrier guarantees
            # both independent connections completed their initial key lookup.
            with connection_ids_lock:
                connection_ids.add(connection_id)
            try:
                turn = reserve_conversation_turn(
                    db,
                    user_id=user_id,
                    idempotency_key=key,
                    request_fingerprint=fingerprint,
                    session_id=None,
                )
                return ("created", turn.id)
            except ConversationTurnAlreadyExists:
                return ("duplicate", None)
            except ConversationTurnFingerprintConflict:
                return ("conflict", None)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(reserve_worker) for _ in range(2)]
            results = [future.result(timeout=12) for future in futures]
    finally:
        event.remove(engine, "before_cursor_execute", synchronize_precheck)

    assert len(connection_ids) == 2
    assert sorted(result[0] for result in results) == ["created", "duplicate"]
    with factory() as db:
        turns = db.scalars(select(ConversationTurn).where(
            ConversationTurn.user_id == user_id,
            ConversationTurn.idempotency_key == str(key),
        )).all()
        assert len(turns) == 1


def test_postgres_same_session_claim_contention_has_one_winner(postgres_chat_db):
    engine, factory = postgres_chat_db
    user_id, session_id = _seed_owner_and_session(factory)
    turn_ids = [
        _reserve(factory, user_id=user_id, message=f"claim {i}", session_id=session_id)
        for i in range(2)
    ]
    start = Barrier(2, timeout=8)
    connection_ids: set[int] = set()
    ids_lock = Lock()

    def claim_worker(turn_id: UUID):
        with _fresh_worker_session(engine)() as (db, connection_id, _connection):
            with ids_lock:
                connection_ids.add(connection_id)
            start.wait(timeout=8)
            try:
                claim_conversation_session_turn(
                    db,
                    user_id=user_id,
                    session_id=session_id,
                    turn_id=turn_id,
                    expected_session_version=1,
                )
                return ("claimed", turn_id)
            except ConversationSessionTurnClaimConflict:
                return ("conflict", turn_id)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(claim_worker, turn_id) for turn_id in turn_ids]
        results = [future.result(timeout=12) for future in futures]
    assert len(connection_ids) == 2
    assert [result[0] for result in results].count("claimed") == 1
    assert [result[0] for result in results].count("conflict") == 1
    with factory() as db:
        claim = db.get(ConversationSessionTurnClaim, session_id)
        assert claim is not None
        assert claim.active_turn_id in turn_ids


def test_postgres_stale_session_version_cannot_activate_fence(postgres_chat_db):
    _engine, factory = postgres_chat_db
    user_id, session_id = _seed_owner_and_session(factory)
    turn_id = _reserve(factory, user_id=user_id, message="stale activation", session_id=session_id)
    with factory() as db:
        assert claim_conversation_session_turn(
            db, user_id=user_id, session_id=session_id, turn_id=turn_id,
            expected_session_version=1,
        )
    with factory.begin() as db:
        changed = db.execute(update(ConversationSession).where(
            ConversationSession.id == session_id,
            ConversationSession.user_id == user_id,
        ).values(version=2))
        assert changed.rowcount == 1

    with factory() as db:
        with pytest.raises(ConversationExecutionFenceConflict):
            activate_conversation_execution_fence(
                db, user_id=user_id, turn_id=turn_id, expected_session_version=1
            )
        assert not db.in_transaction()
    with factory() as db:
        assert db.get(ConversationSession, session_id).version == 2
        assert db.get(ConversationSession, session_id).execution_generation == 0
        assert db.get(ConversationSessionTurnClaim, session_id).active_turn_id == turn_id
        turn = db.get(ConversationTurn, turn_id)
        assert turn.execution_started_at is None
        assert db.scalar(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == turn_id
        )) is None


def test_postgres_concurrent_activation_allocates_one_generation_per_turn(postgres_chat_db):
    engine, factory = postgres_chat_db
    user_id, session_id = _seed_owner_and_session(factory)
    turn_id = _reserve(factory, user_id=user_id, message="parallel activation", session_id=session_id)
    with factory() as db:
        claim_conversation_session_turn(
            db, user_id=user_id, session_id=session_id, turn_id=turn_id,
            expected_session_version=1,
        )

    start = Barrier(2, timeout=8)
    connection_ids: set[int] = set()
    ids_lock = Lock()

    def activate_worker():
        with _fresh_worker_session(engine)() as (db, connection_id, _connection):
            with ids_lock:
                connection_ids.add(connection_id)
            start.wait(timeout=8)
            try:
                return activate_conversation_execution_fence(
                    db, user_id=user_id, turn_id=turn_id, expected_session_version=1
                )
            except ConversationExecutionFenceConflict:
                return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(activate_worker) for _ in range(2)]
        identities = [future.result(timeout=12) for future in futures]
    assert len(connection_ids) == 2
    winners = [identity for identity in identities if identity is not None]
    assert len(winners) == 1
    assert winners[0].generation == 1
    with factory() as db:
        assert db.get(ConversationSession, session_id).execution_generation == 1
        fences = db.scalars(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == turn_id
        )).all()
        assert len(fences) == 1

        # Complete/release the winner atomically, then prove the next turn in
        # the same scope receives generation 2 rather than reusing generation 1.
        turn = db.get(ConversationTurn, turn_id)
        turn.status = "COMPLETED"
        turn.completed_response = {
            "session_id": str(session_id),
            "assistant_message": "PostgreSQL test response",
            "conversation_stage": None,
            "pending_clarification_question": None,
            "missing_required_information": [],
        }
        session = db.get(ConversationSession, session_id)
        session.version = 2
        session.conversation_state = {"messages": [{"role": "assistant"}]}
        finish_conversation_execution_fence_in_transaction(
            db,
            user_id=user_id,
            turn_id=turn_id,
            execution_id=winners[0].execution_id,
            generation=winners[0].generation,
            session_id=session_id,
        )
        release_conversation_session_turn_claim_in_transaction(
            db, user_id=user_id, session_id=session_id, turn_id=turn_id
        )
        db.commit()
    next_turn = _reserve(
        factory,
        user_id=user_id,
        message="next generation",
        session_id=session_id,
        expected_session_version=2,
    )
    with factory() as db:
        claim_conversation_session_turn(
            db, user_id=user_id, session_id=session_id, turn_id=next_turn,
            expected_session_version=2,
        )
        next_identity = activate_conversation_execution_fence(
            db, user_id=user_id, turn_id=next_turn, expected_session_version=2
        )
        assert next_identity.generation == 2
        assert next_identity.execution_id != winners[0].execution_id


@pytest.mark.parametrize("first_operation", ["activation", "release"])
def test_postgres_claim_release_and_activation_serialize_both_orders(
    postgres_chat_db, monkeypatch, first_operation: str,
):
    engine, factory = postgres_chat_db
    user_id, session_id = _seed_owner_and_session(factory)
    turn_id = _reserve(factory, user_id=user_id, message="release activation race", session_id=session_id)
    inspection_engine = create_engine(engine.url, poolclass=NullPool, pool_pre_ping=True)
    with factory() as db:
        claim_conversation_session_turn(
            db, user_id=user_id, session_id=session_id, turn_id=turn_id,
            expected_session_version=1,
        )
    with factory() as db:
        claim_before = db.get(ConversationSessionTurnClaim, session_id)
        session_before = db.get(ConversationSession, session_id)
        turn_before = db.get(ConversationTurn, turn_id)
        assert claim_before is not None
        assert claim_before.session_id == session_id
        assert claim_before.user_id == user_id
        assert claim_before.active_turn_id == turn_id
        initial_state = {
            "claim_session_id": claim_before.session_id,
            "claim_owner_id": claim_before.user_id,
            "claim_turn_id": claim_before.active_turn_id,
            "session_generation": session_before.execution_generation,
            "session_version": session_before.version,
            "turn_status": turn_before.status,
            "execution_started": turn_before.execution_started_at is not None,
        }

    original = turn_service._serialize_session_fence_operations
    original_scalar = Session.scalar
    operation = local()
    first_has_row_lock = Event()
    second_attempting_row_write = Event()
    second_acquired_row_lock = Event()
    allow_first_commit = Event()
    allow_second_to_check_claim = Event()
    release_delete_rowcounts: list[int] = []
    claim_insert_operations: list[str] = []
    event_order: list[dict[str, object]] = []
    connection_identities: dict[str, dict[str, object]] = {}
    diagnostic_lock = Lock()

    def record_event(name: str, **details: object) -> None:
        with diagnostic_lock:
            event_order.append({"event": name, **details})
    second_operation = "release" if first_operation == "activation" else "activation"

    def traced_scalar(db, statement, *args, **kwargs):
        result = original_scalar(db, statement, *args, **kwargs)
        sql_expression = str(statement).lower()
        if (
            getattr(operation, "name", None) == "activation"
            and "conversation_session_turn_claims" in sql_expression
        ):
            record_event(
                "activation_claim_scalar_result",
                is_none=result is None,
                matches_expected_turn=result == turn_id,
            )
        return result

    monkeypatch.setattr(Session, "scalar", traced_scalar)

    def controlled_serialization(db, *, user_id, session_id):
        original(db, user_id=user_id, session_id=session_id)
        current_operation = getattr(operation, "name", "unknown")
        record_event("session_lock_acquired", operation=current_operation)
        if current_operation == first_operation:
            first_has_row_lock.set()
            assert allow_first_commit.wait(timeout=8)
        elif current_operation == second_operation:
            second_acquired_row_lock.set()
            assert allow_second_to_check_claim.wait(timeout=8)

    def before_session_update(_connection, _cursor, statement, _parameters, _context, _many):
        normalized = "".join(statement.lower().split())
        serialization_statement = (
            normalized.startswith("updateconversation_sessionssetexecution_generation")
            or (
                normalized.startswith("selectconversation_sessions.idfromconversation_sessions")
                and "forupdate" in normalized
            )
        )
        current_operation = getattr(operation, "name", "unknown")
        if current_operation == second_operation and serialization_statement:
            record_event("session_lock_attempt", operation=current_operation)
            second_attempting_row_write.set()

    def after_sql(_connection, cursor, statement, _parameters, _context, _many):
        normalized = "".join(statement.lower().split())
        current_operation = getattr(operation, "name", "unknown")
        if current_operation == "release" and normalized.startswith(
            "deletefromconversation_session_turn_claims"
        ):
            with diagnostic_lock:
                release_delete_rowcounts.append(cursor.rowcount)
            record_event(
                "release_delete_executed",
                sql=statement,
                rowcount=cursor.rowcount,
                relation_oid=getattr(operation, "connection_identity", {}).get("claim_relation_oid"),
            )
        elif current_operation == "activation" and normalized.startswith(
            "selectconversation_session_turn_claims.active_turn_idfromconversation_session_turn_claims"
        ):
            record_event("activation_claim_query_executed")
        elif current_operation == "activation" and normalized.startswith(
            "updateconversation_sessionssetexecution_generation"
        ):
            record_event("activation_generation_update_executed")
        elif current_operation == "activation" and normalized.startswith(
            "insertintoconversation_execution_fences"
        ):
            record_event("activation_fence_insert_executed")
        elif current_operation == "activation" and normalized.startswith(
            "updateconversation_turns"
        ):
            record_event("activation_execution_marker_update_executed")
    monkeypatch.setattr(turn_service, "_serialize_session_fence_operations", controlled_serialization)
    event.listen(engine, "before_cursor_execute", before_session_update)
    event.listen(engine, "after_cursor_execute", after_sql)

    def worker(name: str):
        operation.name = name
        with _fresh_worker_session(engine)() as (db, _connection_id, _worker_connection):
            connection_identity = _postgres_connection_identity(db)
            db.commit()
            operation.connection_identity = connection_identity
            with diagnostic_lock:
                connection_identities[name] = connection_identity
            record_event("worker_connection_identity", operation=name, **connection_identity)
            try:
                if name == "activation":
                    identity = activate_conversation_execution_fence(
                        db, user_id=user_id, turn_id=turn_id, expected_session_version=1
                    )
                    assert not db.in_transaction()
                    record_event(
                        "activation_commit_returned",
                        generation=identity.generation,
                        execution_identity_issued=True,
                    )
                    return ("success", identity)
                else:
                    deleted_exact_claim = release_conversation_session_turn_claim(
                        db, user_id=user_id, session_id=session_id, turn_id=turn_id
                    )
                assert not db.in_transaction()
                record_event(
                    "release_commit_returned",
                    exact_claim_deleted=deleted_exact_claim,
                )
                return ("success", deleted_exact_claim)
            except (ConversationExecutionFenceConflict, ConversationSessionTurnClaimConflict):
                assert not db.in_transaction()
                record_event(f"{name}_conflict")
                return ("conflict", None)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(worker, first_operation)
            assert first_has_row_lock.wait(timeout=8)
            second = pool.submit(worker, second_operation)
            assert second_attempting_row_write.wait(timeout=8)
            allow_first_commit.set()
            assert second_acquired_row_lock.wait(timeout=8)
            # Wait for the first commit-owning service function to return before
            # allowing the second operation past its session lock. The second
            # worker is paused before its exact-claim lookup at this point.
            first_result = first.result(timeout=12)
            # Inspect through a distinct checked-out connection, after the
            # committed release and before the second worker checks the claim.
            with inspection_engine.connect() as inspection_connection:
                with Session(bind=inspection_connection, expire_on_commit=False) as db:
                    inspection_connection_identity = _postgres_connection_identity(db)
                    db.commit()
                    claim = db.get(ConversationSessionTurnClaim, session_id)
                    fence = db.scalar(select(ConversationExecutionFence).where(
                        ConversationExecutionFence.turn_id == turn_id
                    ))
                    turn = db.get(ConversationTurn, turn_id)
                    session = db.get(ConversationSession, session_id)
                    state_at_second_lock = {
                        "inspection_connection_identity": inspection_connection_identity,
                        "claim_present": claim is not None,
                        "claim_session_id": None if claim is None else claim.session_id,
                        "claim_owner_id": None if claim is None else claim.user_id,
                        "claim_turn_id": None if claim is None else claim.active_turn_id,
                        "fence_present": fence is not None,
                        "fence_state": None if fence is None else fence.state,
                        "session_generation": session.execution_generation,
                        "session_version": session.version,
                        "turn_status": turn.status,
                        "execution_started": turn.execution_started_at is not None,
                    }
            allow_second_to_check_claim.set()
            results = {
                first_operation: first_result,
                second_operation: second.result(timeout=12),
            }
    finally:
        allow_first_commit.set()
        allow_second_to_check_claim.set()
        event.remove(engine, "before_cursor_execute", before_session_update)
        event.remove(engine, "after_cursor_execute", after_sql)
        inspection_engine.dispose()

    with factory() as db:
        claim = db.get(ConversationSessionTurnClaim, session_id)
        fence = db.scalar(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == turn_id
        ))
        turn = db.get(ConversationTurn, turn_id)
        session = db.get(ConversationSession, session_id)
        durable_state = {
            "service_module_path": turn_service.__file__,
            "worker_connection_identities": connection_identities,
            "inspection_connection_identity": state_at_second_lock["inspection_connection_identity"],
            "initial_state": initial_state,
            "claim_before": {
                "session_id": claim_before.session_id,
                "owner_id": claim_before.user_id,
                "active_turn_id": claim_before.active_turn_id,
            },
            "release_delete_rowcounts": list(release_delete_rowcounts),
            "claim_insert_operations": list(claim_insert_operations),
            "event_order": list(event_order),
            "release_result": results["release"][0],
            "release_deleted_exact_claim": results["release"][1],
            "activation_result": results["activation"][0],
            "activation_identity_issued": results["activation"][1] is not None,
            "state_at_second_lock": state_at_second_lock,
            "claim_present": claim is not None,
            "claim_matches_turn": claim is not None and claim.active_turn_id == turn_id,
            "claim_session_id": None if claim is None else claim.session_id,
            "claim_owner_id": None if claim is None else claim.user_id,
            "claim_turn_id": None if claim is None else claim.active_turn_id,
            "fence_present": fence is not None,
            "fence_state": None if fence is None else fence.state,
            "session_generation": session.execution_generation,
            "session_version": session.version,
            "turn_status": turn.status,
            "execution_started": turn.execution_started_at is not None,
        }
    worker_identities = [connection_identities["release"], connection_identities["activation"]]
    inspection_identity = state_at_second_lock["inspection_connection_identity"]
    physical_identities = worker_identities + [inspection_identity]
    identity_keys = (
        "database_name", "schema_name", "search_path", "transaction_isolation",
        "claim_relation", "claim_relation_oid",
    )
    relations_resolved = all(
        identity["claim_relation"] is not None and identity["claim_relation_oid"] is not None
        for identity in physical_identities
    )
    same_relation_context = all(
        all(identity[key] == physical_identities[0][key] for key in identity_keys)
        for identity in physical_identities[1:]
    )
    distinct_backends = len({identity["backend_pid"] for identity in physical_identities}) == 3
    if not relations_resolved or not same_relation_context or not distinct_backends:
        durable_state["physical_identity_check"] = {
            "relations_resolved": relations_resolved,
            "same_relation_context": same_relation_context,
            "distinct_backend_pids": distinct_backends,
        }
        pytest.fail(
            "release, activation, and inspection did not use the intended isolated relation: "
            + json.dumps(durable_state, default=str, sort_keys=True),
            pytrace=False,
        )
    durable_state["physical_identity_check"] = {
            "relations_resolved": relations_resolved,
            "same_relation_context": same_relation_context,
        "distinct_backend_pids": distinct_backends,
    }
    if results[first_operation][0] != "success" or results[second_operation][0] != "conflict":
        pytest.fail(
            "release/activation race did not serialize as expected: "
            + json.dumps(durable_state, default=str, sort_keys=True),
            pytrace=False,
        )
    functional_state_at_second_lock = {
        key: value for key, value in state_at_second_lock.items()
        if key != "inspection_connection_identity"
    }
    if first_operation == "release":
        assert results["release"] == ("success", True), durable_state
        assert release_delete_rowcounts == [1], durable_state
        assert claim_insert_operations == [], durable_state
        assert initial_state == {
            "claim_session_id": session_id,
            "claim_owner_id": user_id,
            "claim_turn_id": turn_id,
            "session_generation": 0,
            "session_version": 1,
            "turn_status": "IN_PROGRESS",
            "execution_started": False,
        }, durable_state
        assert functional_state_at_second_lock == {
            "claim_present": False,
            "claim_session_id": None,
            "claim_owner_id": None,
            "claim_turn_id": None,
            "fence_present": False,
            "fence_state": None,
            "session_generation": 0,
            "session_version": 1,
            "turn_status": "IN_PROGRESS",
            "execution_started": False,
        }, durable_state
    else:
        assert results["release"] == ("conflict", None), durable_state
        assert release_delete_rowcounts == [], durable_state
        assert claim_insert_operations == [], durable_state
        assert functional_state_at_second_lock == {
            "claim_present": True,
            "claim_session_id": session_id,
            "claim_owner_id": user_id,
            "claim_turn_id": turn_id,
            "fence_present": True,
            "fence_state": "ACTIVE",
            "session_generation": 1,
            "session_version": 1,
            "turn_status": "IN_PROGRESS",
            "execution_started": True,
        }, durable_state
    with factory() as db:
        claim = db.get(ConversationSessionTurnClaim, session_id)
        fence = db.scalar(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == turn_id
        ))
        turn = db.get(ConversationTurn, turn_id)
        session = db.get(ConversationSession, session_id)
        assert session.version == 1
        if first_operation == "activation":
            assert claim is not None and claim.active_turn_id == turn_id
            assert fence is not None and fence.state == "ACTIVE"
            assert turn.execution_started_at is not None
            assert session.execution_generation == 1
        else:
            assert claim is None
            assert fence is None
            assert turn.execution_started_at is None
            assert session.execution_generation == 0
    if first_operation == "release":
        # A committed release must not authorize a later activation just
        # because this request observed the same session version earlier.
        with factory() as db:
            with pytest.raises(ConversationExecutionFenceConflict):
                activate_conversation_execution_fence(
                    db, user_id=user_id, turn_id=turn_id, expected_session_version=1
                )
            assert not db.in_transaction()


def test_postgres_claim_delete_commit_visibility_direct_and_service(postgres_chat_db):
    engine, factory = postgres_chat_db
    user_id, session_id = _seed_owner_and_session(factory)
    turn_id = _reserve(factory, user_id=user_id, message="delete visibility", session_id=session_id)
    with factory() as db:
        assert claim_conversation_session_turn(
            db, user_id=user_id, session_id=session_id, turn_id=turn_id,
            expected_session_version=1,
        )

    inspection_engine = create_engine(engine.url, poolclass=NullPool, pool_pre_ping=True)
    delete_observations: list[dict[str, object]] = []
    transaction_events: list[dict[str, object]] = []
    transaction_lock = Lock()

    def record_transaction_event(name: str, connection, **details: object) -> None:
        operation_name = connection.info.get("visibility_operation")
        if operation_name:
            with transaction_lock:
                transaction_events.append({
                    "event": name,
                    "operation": operation_name,
                    "backend_pid": connection.info.get("visibility_backend_pid"),
                    "transaction_id": connection.info.get("visibility_transaction_id"),
                    **details,
                })

    def on_commit(connection):
        record_transaction_event("connection_commit", connection)

    def on_rollback(connection):
        record_transaction_event("connection_rollback", connection)

    def on_savepoint(connection, name):
        record_transaction_event("savepoint_created", connection, savepoint=name)

    def on_release_savepoint(connection, name, _context):
        record_transaction_event("savepoint_released", connection, savepoint=name)

    def on_rollback_savepoint(connection, name, _context):
        record_transaction_event("savepoint_rolled_back", connection, savepoint=name)

    def after_delete(connection, cursor, statement, _parameters, _context, _many):
        normalized = "".join(statement.lower().split())
        operation_name = connection.info.get("visibility_operation")
        if operation_name and normalized.startswith(
            "deletefromconversation_session_turn_claims"
        ):
            root_transaction = connection.get_transaction()
            nested_transaction = connection.get_nested_transaction()
            driver_connection = connection.connection.driver_connection
            xid_cursor = driver_connection.cursor()
            try:
                xid_cursor.execute("SELECT txid_current()::text")
                transaction_id = xid_cursor.fetchone()[0]
            finally:
                xid_cursor.close()
            connection.info["visibility_transaction_id"] = transaction_id
            delete_observations.append({
                "operation": operation_name,
                "backend_pid": connection.info.get("visibility_backend_pid"),
                "statement": statement,
                "rowcount": cursor.rowcount,
                "transaction_id": transaction_id,
                "root_transaction_active": root_transaction is not None,
                "savepoint_active": nested_transaction is not None,
                "resolved_relation_oid": connection.info.get("claim_relation_oid"),
            })

    listeners = (
        ("commit", on_commit),
        ("rollback", on_rollback),
        ("savepoint", on_savepoint),
        ("release_savepoint", on_release_savepoint),
        ("rollback_savepoint", on_rollback_savepoint),
        ("after_cursor_execute", after_delete),
    )
    for event_name, listener in listeners:
        event.listen(engine, event_name, listener)

    def inspect_fresh_connection():
        with inspection_engine.connect() as connection:
            with Session(
                bind=connection,
                expire_on_commit=False,
                join_transaction_mode="control_fully",
            ) as db:
                identity = _postgres_connection_identity(db)
                db.commit()
                claim = db.get(ConversationSessionTurnClaim, session_id)
                claim_identity = None if claim is None else {
                    "session_id": claim.session_id,
                    "user_id": claim.user_id,
                    "active_turn_id": claim.active_turn_id,
                }
                return identity, claim_identity

    try:
        with _fresh_worker_session(engine)() as (db, _connection_id, connection_a):
            direct_identity = _postgres_connection_identity(db)
            db.commit()
            connection_a.info["visibility_operation"] = "direct_delete"
            connection_a.info["visibility_backend_pid"] = direct_identity["backend_pid"]
            connection_a.info["claim_relation_oid"] = direct_identity["claim_relation_oid"]
            assert not db.in_transaction()
            assert not connection_a.in_transaction()
            direct_delete = db.execute(delete(ConversationSessionTurnClaim).where(
                ConversationSessionTurnClaim.session_id == session_id,
                ConversationSessionTurnClaim.user_id == user_id,
                ConversationSessionTurnClaim.active_turn_id == turn_id,
            ))
            assert direct_delete.rowcount == 1
            db.commit()
            assert not db.in_transaction()
            assert not connection_a.in_transaction()
        direct_reader_identity, direct_claim = inspect_fresh_connection()
        assert direct_claim is None
        assert direct_identity["claim_relation"] is not None
        assert direct_identity["claim_relation_oid"] is not None
        assert direct_identity["claim_relation_oid"] == direct_reader_identity["claim_relation_oid"]
        assert direct_identity["backend_pid"] != direct_reader_identity["backend_pid"]
        assert direct_identity["transaction_isolation"] == "read committed"
        assert direct_reader_identity["transaction_isolation"] == "read committed"

        # Recreate the fixture claim explicitly so the service path is tested
        # independently. No activation or cleanup helper performs this INSERT.
        with factory() as db:
            assert claim_conversation_session_turn(
                db, user_id=user_id, session_id=session_id, turn_id=turn_id,
                expected_session_version=1,
            )

        with _fresh_worker_session(engine)() as (db, _connection_id, release_connection):
            service_identity = _postgres_connection_identity(db)
            db.commit()
            release_connection.info["visibility_operation"] = "service_release"
            release_connection.info["visibility_backend_pid"] = service_identity["backend_pid"]
            release_connection.info["claim_relation_oid"] = service_identity["claim_relation_oid"]
            assert not db.in_transaction()
            assert not release_connection.in_transaction()
            assert release_conversation_session_turn_claim(
                db, user_id=user_id, session_id=session_id, turn_id=turn_id
            ) is True
            assert not db.in_transaction()
            assert not release_connection.in_transaction()
        # The worker Session and its Connection context have both closed before
        # this NullPool connection is created and checks committed visibility.
        service_reader_identity, service_claim = inspect_fresh_connection()
        assert service_claim is None
        assert service_identity["claim_relation_oid"] == service_reader_identity["claim_relation_oid"]
        assert service_identity["backend_pid"] != service_reader_identity["backend_pid"]
        assert service_identity["transaction_isolation"] == "read committed"
        assert service_reader_identity["transaction_isolation"] == "read committed"
        assert direct_identity["database_name"] == direct_reader_identity["database_name"] == service_identity["database_name"] == service_reader_identity["database_name"]
        assert direct_identity["schema_name"] == direct_reader_identity["schema_name"] == service_identity["schema_name"] == service_reader_identity["schema_name"]
        assert direct_identity["search_path"] == direct_reader_identity["search_path"] == service_identity["search_path"] == service_reader_identity["search_path"]
        assert direct_identity["claim_relation_oid"] == service_identity["claim_relation_oid"]
        assert len({direct_identity["backend_pid"], direct_reader_identity["backend_pid"]}) == 2
        assert len({service_identity["backend_pid"], service_reader_identity["backend_pid"]}) == 2
        assert all(item["transaction_id"] is not None for item in delete_observations)
        assert all(item["transaction_id"] is not None for item in transaction_events if item["event"] == "connection_commit" and item["operation"] in {"direct_delete", "service_release"})
        assert not any(item["event"] == "connection_rollback" for item in transaction_events)
        assert [item["rowcount"] for item in delete_observations] == [1, 1]
        assert all(item["root_transaction_active"] for item in delete_observations)
        assert all(not item["savepoint_active"] for item in delete_observations)
        assert [item["operation"] for item in delete_observations] == [
            "direct_delete", "service_release"
        ]
        assert any(
            item["event"] == "connection_commit" and item["operation"] == "direct_delete"
            for item in transaction_events
        )
        assert any(
            item["event"] == "connection_commit" and item["operation"] == "service_release"
            for item in transaction_events
        )
        assert not any(
            item["event"] in {"savepoint_created", "savepoint_released", "savepoint_rolled_back"}
            for item in transaction_events
        )
    finally:
        for event_name, listener in listeners:
            event.remove(engine, event_name, listener)
        inspection_engine.dispose()

def test_postgres_reconciliation_cannot_release_newer_active_turn_claim(postgres_chat_db):
    engine, factory = postgres_chat_db
    user_id, session_id = _seed_owner_and_session(factory)
    old_turn = _reserve(factory, user_id=user_id, message="uncertain earlier turn", session_id=session_id)
    with factory() as db:
        claim_conversation_session_turn(
            db, user_id=user_id, session_id=session_id, turn_id=old_turn,
            expected_session_version=1,
        )
        old_identity = activate_conversation_execution_fence(
            db, user_id=user_id, turn_id=old_turn, expected_session_version=1
        )
        mark_conversation_turn_uncertain_and_revoke_fence(
            db, user_id=user_id, turn_id=old_turn, execution_identity=old_identity
        )
        release_conversation_session_turn_claim(
            db, user_id=user_id, session_id=session_id, turn_id=old_turn
        )
    new_turn = _reserve(factory, user_id=user_id, message="new active turn", session_id=session_id)
    with factory() as db:
        claim_conversation_session_turn(
            db, user_id=user_id, session_id=session_id, turn_id=new_turn,
            expected_session_version=1,
        )
        new_identity = activate_conversation_execution_fence(
            db, user_id=user_id, turn_id=new_turn, expected_session_version=1
        )
    start = Barrier(2, timeout=8)

    def reconcile_old():
        with factory() as db:
            start.wait(timeout=8)
            audit = reconcile_conversation_turn(
                db, user_id=user_id, turn_id=old_turn, expected_status="UNCERTAIN",
                operator_id="pg-test-operator", reason_code="TEST_RECONCILIATION",
                evidence_reference="test-case-5d2d",
            )
            return audit.id

    def release_new():
        with factory() as db:
            start.wait(timeout=8)
            try:
                release_conversation_session_turn_claim(
                    db, user_id=user_id, session_id=session_id, turn_id=new_turn
                )
                return "released"
            except ConversationExecutionFenceConflict:
                assert not db.in_transaction()
                return "active-fence-conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        reconcile_future = pool.submit(reconcile_old)
        release_future = pool.submit(release_new)
        audit_id = reconcile_future.result(timeout=12)
        release_result = release_future.result(timeout=12)
    assert release_result == "active-fence-conflict"
    with factory() as db:
        assert db.get(ConversationTurn, old_turn).status == "RECONCILED"
        assert db.get(ConversationTurn, new_turn).status == "IN_PROGRESS"
        assert db.get(ConversationSessionTurnClaim, session_id).active_turn_id == new_turn
        new_fence = db.get(ConversationExecutionFence, new_identity.execution_id)
        assert new_fence.state == "ACTIVE"
        assert new_fence.generation == 2
        assert db.get(ConversationTurn, new_turn).execution_started_at is not None
        assert db.get(turn_service.ConversationTurnReconciliationAudit, audit_id) is not None


def test_postgres_failed_completion_transaction_is_fully_rolled_back(postgres_chat_db):
    _engine, factory = postgres_chat_db
    user_id, session_id = _seed_owner_and_session(factory)
    turn_id = _reserve(factory, user_id=user_id, message="rollback finalization", session_id=session_id)
    with factory() as db:
        claim_conversation_session_turn(
            db, user_id=user_id, session_id=session_id, turn_id=turn_id,
            expected_session_version=1,
        )
        identity = activate_conversation_execution_fence(
            db, user_id=user_id, turn_id=turn_id, expected_session_version=1
        )

    response = {
        "session_id": str(session_id),
        "assistant_message": "Rollback-only PostgreSQL test response",
        "conversation_stage": None,
        "pending_clarification_question": None,
        "missing_required_information": [],
    }
    with factory() as db:
        with pytest.raises(RuntimeError, match="injected completion rollback"):
            with db.begin():
                changed = db.execute(update(ConversationTurn).where(
                    ConversationTurn.id == turn_id,
                    ConversationTurn.user_id == user_id,
                    ConversationTurn.status == "IN_PROGRESS",
                ).values(status="COMPLETED", completed_response=response))
                assert changed.rowcount == 1
                db.execute(update(ConversationSession).where(
                    ConversationSession.id == session_id,
                    ConversationSession.user_id == user_id,
                    ConversationSession.version == 1,
                ).values(version=2, conversation_state={"messages": [{"role": "assistant"}] }))
                finish_conversation_execution_fence_in_transaction(
                    db, user_id=user_id, turn_id=turn_id,
                    execution_id=identity.execution_id, generation=identity.generation,
                    session_id=session_id,
                )
                release_conversation_session_turn_claim_in_transaction(
                    db, user_id=user_id, session_id=session_id, turn_id=turn_id
                )
                raise RuntimeError("injected completion rollback")
        assert not db.in_transaction()

    with factory() as db:
        turn = db.get(ConversationTurn, turn_id)
        session = db.get(ConversationSession, session_id)
        fence = db.get(ConversationExecutionFence, identity.execution_id)
        claim = db.get(ConversationSessionTurnClaim, session_id)
        assert turn.status == "IN_PROGRESS" and turn.completed_response is None
        assert turn.execution_started_at is not None
        assert session.version == 1 and session.conversation_state == {"messages": []}
        assert session.execution_generation == 1
        assert fence.state == "ACTIVE"
        assert claim is not None and claim.active_turn_id == turn_id


def test_postgres_lock_timeout_rolls_back_without_retry_or_partial_fence(postgres_chat_db):
    engine, factory = postgres_chat_db
    user_id, session_id = _seed_owner_and_session(factory)
    turn_id = _reserve(factory, user_id=user_id, message="lock timeout activation", session_id=session_id)
    with factory() as db:
        claim_conversation_session_turn(
            db, user_id=user_id, session_id=session_id, turn_id=turn_id,
            expected_session_version=1,
        )

    # Hold the same session row that fence activation must write. The worker
    # connection has a bounded PostgreSQL lock timeout and must fail closed.
    with engine.connect() as blocker:
        tx = blocker.begin()
        try:
            blocker.execute(text(
                "SELECT id FROM conversation_sessions WHERE id=:id FOR UPDATE"
            ), {"id": session_id})
            with engine.connect() as worker_connection:
                worker_connection.exec_driver_sql("SET lock_timeout = '300ms'")
                worker_connection.commit()
                with Session(bind=worker_connection, expire_on_commit=False) as worker_db:
                    with pytest.raises(OperationalError):
                        activate_conversation_execution_fence(
                            worker_db,
                            user_id=user_id,
                            turn_id=turn_id,
                            expected_session_version=1,
                        )
                    assert not worker_db.in_transaction()
            tx.rollback()
        finally:
            if tx.is_active:
                tx.rollback()

    with factory() as db:
        turn = db.get(ConversationTurn, turn_id)
        assert turn.status == "IN_PROGRESS"
        assert turn.execution_started_at is None
        assert db.get(ConversationSession, session_id).execution_generation == 0
        assert db.get(ConversationSessionTurnClaim, session_id).active_turn_id == turn_id
        assert db.scalar(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == turn_id
        )) is None


@pytest.mark.parametrize("session_scoped", [False, True])
@pytest.mark.parametrize("terminal_state", ["REVOKED", "FINISHED"])
def test_postgres_fence_transitions_handle_nullable_session_id(
    postgres_chat_db, session_scoped: bool, terminal_state: str,
):
    _engine, factory = postgres_chat_db
    user_id = uuid4()
    session_id = None
    if session_scoped:
        user_id, session_id = _seed_owner_and_session(factory)
    else:
        with factory.begin() as db:
            db.add(User(id=user_id))
    turn_id = _reserve(
        factory,
        user_id=user_id,
        message=f"{terminal_state} nullable-session transition",
        session_id=session_id,
        expected_session_version=1,
    )
    if session_id is not None:
        with factory() as db:
            claim_conversation_session_turn(
                db, user_id=user_id, session_id=session_id, turn_id=turn_id,
                expected_session_version=1,
            )
    with factory() as db:
        identity = activate_conversation_execution_fence(
            db,
            user_id=user_id,
            turn_id=turn_id,
            expected_session_version=1 if session_id is not None else None,
        )
        assert identity.session_id == session_id
        assert validate_conversation_execution_fence(
            db,
            user_id=user_id,
            turn_id=turn_id,
            execution_id=identity.execution_id,
            generation=identity.generation,
            session_id=session_id,
        )

    if terminal_state == "FINISHED":
        completed_session_id = session_id
        if completed_session_id is None:
            completed_session_id = uuid4()
            with factory.begin() as db:
                db.add(ConversationSession(
                    id=completed_session_id,
                    user_id=user_id,
                    conversation_state={"messages": []},
                    version=1,
                    execution_generation=0,
                ))
        response = {
            "session_id": str(completed_session_id),
            "assistant_message": "PostgreSQL fence completion fixture",
            "conversation_stage": None,
            "pending_clarification_question": None,
            "missing_required_information": [],
        }
        with factory.begin() as db:
            changed = db.execute(update(ConversationTurn).where(
                ConversationTurn.id == turn_id,
                ConversationTurn.user_id == user_id,
            ).values(
                session_id=completed_session_id,
                status="COMPLETED",
                completed_response=response,
            ))
            assert changed.rowcount == 1
        with factory() as db:
            assert finish_conversation_execution_fence(
                db,
                user_id=user_id,
                turn_id=turn_id,
                execution_id=identity.execution_id,
                generation=identity.generation,
                session_id=None if not session_scoped else session_id,
            )
            assert not db.in_transaction()
    else:
        with factory() as db:
            assert revoke_conversation_execution_fence(
                db,
                user_id=user_id,
                turn_id=turn_id,
                execution_id=identity.execution_id,
                generation=identity.generation,
                session_id=session_id,
            )
            assert not db.in_transaction()

    with factory() as db:
        fence = db.get(ConversationExecutionFence, identity.execution_id)
        assert fence is not None and fence.state == terminal_state
        assert fence.session_id == session_id
        assert not validate_conversation_execution_fence(
            db,
            user_id=user_id,
            turn_id=turn_id,
            execution_id=identity.execution_id,
            generation=identity.generation,
            session_id=session_id,
        )


def test_postgres_cart_write_then_revocation_serializes_mutation_first(
    postgres_chat_db, monkeypatch
):
    engine, factory = postgres_chat_db
    user_id, turn_id, identity, claims = _seed_active_execution(factory)
    mutation_authorized = Event()
    allow_mutation_commit = Event()
    revocation_attempted_session_lock = Event()
    original_serialize = turn_service._serialize_session_fence_operations
    connection_ids: set[int] = set()
    ids_lock = Lock()

    def signal_revocation_lock(db, **kwargs):
        revocation_attempted_session_lock.set()
        return original_serialize(db, **kwargs)

    monkeypatch.setattr(
        turn_service,
        "_serialize_session_fence_operations",
        signal_revocation_lock,
    )

    def mutate_worker():
        with _fresh_worker_session(engine)() as (db, connection_id, _connection):
            with ids_lock:
                connection_ids.add(connection_id)
            db.begin()
            authorize_cart_mutation_in_transaction(db, user_id=user_id, claims=claims)
            mutation_authorized.set()
            if not allow_mutation_commit.wait(timeout=8):
                raise AssertionError("cart mutation barrier timed out")
            db.add(Cart(user_id=user_id, status="active"))
            db.commit()

    def revoke_worker():
        with _fresh_worker_session(engine)() as (db, connection_id, _connection):
            with ids_lock:
                connection_ids.add(connection_id)
            mark_conversation_turn_uncertain_and_revoke_fence(
                db,
                user_id=user_id,
                turn_id=turn_id,
                execution_identity=identity,
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        mutation = pool.submit(mutate_worker)
        assert mutation_authorized.wait(timeout=8)
        revocation = pool.submit(revoke_worker)
        assert revocation_attempted_session_lock.wait(timeout=8)
        allow_mutation_commit.set()
        mutation.result(timeout=12)
        revocation.result(timeout=12)

    assert len(connection_ids) == 2
    with factory() as db:
        turn = db.get(ConversationTurn, turn_id)
        fence = db.scalar(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == turn_id
        ))
        assert turn is not None and turn.status == "UNCERTAIN"
        assert fence is not None and fence.state == "REVOKED"
        assert db.scalar(select(Cart.id).where(Cart.user_id == user_id)) is not None


def test_postgres_revocation_then_cart_write_rejects_mutation(
    postgres_chat_db, monkeypatch
):
    engine, factory = postgres_chat_db
    user_id, turn_id, identity, claims = _seed_active_execution(factory)
    revocation_holds_session = Event()
    allow_revocation_commit = Event()
    cart_guard_attempted = Event()
    mutation_authorized = Event()
    original_transition = turn_service._transition_execution_fence
    connection_ids: set[int] = set()
    ids_lock = Lock()
    backend_pids: dict[str, int] = {}

    def hold_before_fence_transition(db, **kwargs):
        # The turn is UNCERTAIN and the session serialization row is held here.
        with ids_lock:
            backend_pids["revocation"] = db.scalar(text("SELECT pg_backend_pid()"))
        revocation_holds_session.set()
        if not allow_revocation_commit.wait(timeout=8):
            raise AssertionError("revocation barrier timed out")
        return original_transition(db, **kwargs)

    monkeypatch.setattr(turn_service, "_transition_execution_fence", hold_before_fence_transition)

    def revoke_worker():
        with _fresh_worker_session(engine)() as (db, connection_id, _connection):
            with ids_lock:
                connection_ids.add(connection_id)
            mark_conversation_turn_uncertain_and_revoke_fence(
                db,
                user_id=user_id,
                turn_id=turn_id,
                execution_identity=identity,
            )

    def mutate_worker():
        with _fresh_worker_session(engine)() as (db, connection_id, _connection):
            with ids_lock:
                connection_ids.add(connection_id)
            db.begin()
            with ids_lock:
                backend_pids["mutation"] = db.scalar(text("SELECT pg_backend_pid()"))
            original_scalar = db.scalar

            def signal_session_lock(statement, *args, **kwargs):
                # For a session-scoped grant, the guard's first scalar query is
                # SELECT session.execution_generation ... FOR UPDATE. Signal at
                # this pre-execution boundary: the call may now block on the
                # lock held by revocation, before any later guard hook can run.
                cart_guard_attempted.set()
                return original_scalar(statement, *args, **kwargs)

            db.scalar = signal_session_lock
            authorize_cart_mutation_in_transaction(db, user_id=user_id, claims=claims)
            mutation_authorized.set()
            db.add(Cart(user_id=user_id, status="active"))
            db.commit()

    with ThreadPoolExecutor(max_workers=2) as pool:
        revocation = pool.submit(revoke_worker)
        revocation_ready = revocation_holds_session.wait(timeout=8)
        mutation = pool.submit(mutate_worker)
        guard_attempted = cart_guard_attempted.wait(timeout=8)
        postgres_waits: list[dict[str, object]] = []
        if not guard_attempted or not revocation_ready:
            # Inspect while the controlled revocation barrier is still held so
            # pg_stat_activity can show a real row-lock wait if one exists.
            with factory() as observer:
                for pid in backend_pids.values():
                    row = observer.execute(text(
                        "SELECT pid, state, wait_event_type, wait_event "
                        "FROM pg_stat_activity WHERE pid=:pid"
                    ), {"pid": pid}).mappings().one_or_none()
                    if row is not None:
                        postgres_waits.append(dict(row))
        # Always release the controlled revocation barrier before collecting
        # either Future so a broken worker cannot strand the other thread.
        allow_revocation_commit.set()
        worker_errors: dict[str, str] = {}
        worker_results: dict[str, object] = {}
        for name, future in (("revocation", revocation), ("mutation", mutation)):
            try:
                worker_results[name] = future.result(timeout=12)
            except BaseException as exc:
                worker_errors[name] = f"{type(exc).__name__}: {exc}"

        assert revocation_ready, (
            "revocation did not reach its held session-lock boundary; "
            f"events={{'revocation_holds_session': {revocation_holds_session.is_set()}, "
            f"'allow_revocation_commit': {allow_revocation_commit.is_set()}, "
            f"'cart_guard_attempted': {cart_guard_attempted.is_set()}, "
            f"'mutation_authorized': {mutation_authorized.is_set()}}}; "
            f"backend_pids={backend_pids}; pg_waits={postgres_waits}; "
            f"worker_errors={worker_errors}"
        )
        assert guard_attempted, (
            "cart worker did not reach the pre-lock Session.scalar boundary; "
            f"events={{'revocation_holds_session': {revocation_holds_session.is_set()}, "
            f"'allow_revocation_commit': {allow_revocation_commit.is_set()}, "
            f"'cart_guard_attempted': {cart_guard_attempted.is_set()}, "
            f"'mutation_authorized': {mutation_authorized.is_set()}}}; "
            f"backend_pids={backend_pids}; pg_waits={postgres_waits}; "
            f"worker_errors={worker_errors}"
        )
        assert "revocation" not in worker_errors, worker_errors
        assert isinstance(worker_errors.get("mutation"), str) and (
            "CartExecutionGrantDenied" in worker_errors["mutation"]
        ), worker_errors
        assert not mutation_authorized.is_set()

    assert len(connection_ids) == 2
    with factory() as db:
        turn = db.get(ConversationTurn, turn_id)
        session = db.get(ConversationSession, identity.session_id)
        claim = db.get(ConversationSessionTurnClaim, identity.session_id)
        fence = db.scalar(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == turn_id
        ))
        assert turn is not None and turn.status == "UNCERTAIN"
        assert session is not None and session.version == 1
        assert session.execution_generation == identity.generation
        assert claim is not None and claim.active_turn_id == turn_id
        assert fence is not None and fence.state == "REVOKED"
        assert db.scalar(select(Cart.id).where(Cart.user_id == user_id)) is None
        assert db.scalar(select(CartItem.id)) is None
