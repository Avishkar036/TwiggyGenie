"""SQLite transaction-order tests for cart writes racing execution revocation."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest
from pydantic import SecretStr

from backend.app.config import Settings
from backend.app.database import create_database_engine, create_session_factory
from backend.app.models import (
    Base,
    Cart,
    ConversationExecutionFence,
    ConversationSession,
    ConversationTurn,
    User,
)
from backend.app.services import conversation_turns
from backend.app.services.commerce_execution_authorization import (
    CartExecutionGrantDenied,
    authorize_cart_mutation_in_transaction,
)
from backend.app.services.conversation_turns import (
    activate_conversation_execution_fence,
    claim_conversation_session_turn,
    mark_conversation_turn_uncertain_and_revoke_fence,
)
from backend.app.services.execution_grants import (
    issue_execution_grant,
    verify_execution_grant,
)


_KEY_DIR = Path(__file__).parent / "fixtures" / "execution_grant_test_keys"
_PRIVATE = (_KEY_DIR / "signer_a_private.pem").read_text(encoding="ascii")
_PUBLIC = (_KEY_DIR / "signer_a_public.pem").read_text(encoding="ascii")
_KID = "cart-race-test"
_SETTINGS = Settings(
    _env_file=None,
    jwt_secret_key=SecretStr("cart-fence-race-test-secret-32-bytes!!"),
    execution_grant_private_key=SecretStr(_PRIVATE),
    execution_grant_active_kid=_KID,
    execution_grant_public_keys={_KID: _PUBLIC},
)


@pytest.fixture
def active_execution(tmp_path):
    database_path = tmp_path / "cart-fence-race.sqlite3"
    engine = create_database_engine(f"sqlite+pysqlite:///{database_path}")
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)

    with factory.begin() as db:
        user = User()
        db.add(user)
        db.flush()
        session = ConversationSession(
            user_id=user.id,
            conversation_state={"messages": []},
            execution_generation=0,
        )
        db.add(session)
        db.flush()
        turn = ConversationTurn(
            user_id=user.id,
            session_id=session.id,
            idempotency_key=uuid4(),
            request_fingerprint=hashlib.sha256(str(uuid4()).encode()).hexdigest(),
        )
        db.add(turn)
        db.flush()
        user_id, session_id, turn_id = user.id, session.id, turn.id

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
        token = issue_execution_grant(db, identity=identity, settings=_SETTINGS)
    claims = verify_execution_grant(token, settings=_SETTINGS)

    try:
        yield factory, user_id, session_id, turn_id, identity, claims
    finally:
        engine.dispose()


def _mark_uncertain(factory, user_id, turn_id, identity):
    with factory() as db:
        mark_conversation_turn_uncertain_and_revoke_fence(
            db,
            user_id=user_id,
            turn_id=turn_id,
            execution_identity=identity,
        )


def test_cart_write_wins_when_it_locks_before_revocation(active_execution, monkeypatch):
    factory, user_id, _session_id, turn_id, identity, claims = active_execution
    mutation_authorized = Event()
    allow_mutation_commit = Event()
    revocation_lock_attempted = Event()
    original_serialize = conversation_turns._serialize_session_fence_operations

    def observe_revocation_lock(db, **kwargs):
        revocation_lock_attempted.set()
        return original_serialize(db, **kwargs)

    monkeypatch.setattr(
        conversation_turns,
        "_serialize_session_fence_operations",
        observe_revocation_lock,
    )

    def mutate_cart():
        with factory() as db:
            db.begin()
            authorize_cart_mutation_in_transaction(db, user_id=user_id, claims=claims)
            mutation_authorized.set()
            if not allow_mutation_commit.wait(timeout=5):
                raise AssertionError("cart mutation release barrier timed out")
            db.add(Cart(user_id=user_id, status="active"))
            db.commit()

    with ThreadPoolExecutor(max_workers=2) as pool:
        mutation = pool.submit(mutate_cart)
        assert mutation_authorized.wait(timeout=5)
        revocation = pool.submit(_mark_uncertain, factory, user_id, turn_id, identity)
        assert revocation_lock_attempted.wait(timeout=5)
        allow_mutation_commit.set()
        mutation.result(timeout=5)
        revocation.result(timeout=5)

    with factory() as db:
        turn = db.get(ConversationTurn, turn_id)
        fence = db.get(ConversationExecutionFence, identity.execution_id)
        assert turn is not None and turn.status == "UNCERTAIN"
        assert fence is not None and fence.state == "REVOKED"
        assert db.query(Cart).filter(Cart.user_id == user_id).count() == 1


def test_revocation_wins_when_it_locks_before_cart_write(active_execution, monkeypatch):
    factory, user_id, _session_id, turn_id, identity, claims = active_execution
    revocation_holds_writer = Event()
    allow_revocation_commit = Event()
    cart_write_attempted = Event()
    original_transition = conversation_turns._transition_execution_fence

    def hold_revocation(db, **kwargs):
        revocation_holds_writer.set()
        if not allow_revocation_commit.wait(timeout=5):
            raise AssertionError("revocation release barrier timed out")
        return original_transition(db, **kwargs)

    monkeypatch.setattr(conversation_turns, "_transition_execution_fence", hold_revocation)

    def mutate_cart():
        with factory() as db:
            db.begin()
            original_execute = db.execute

            def observe_write(statement, *args, **kwargs):
                cart_write_attempted.set()
                return original_execute(statement, *args, **kwargs)

            db.execute = observe_write
            authorize_cart_mutation_in_transaction(db, user_id=user_id, claims=claims)
            db.add(Cart(user_id=user_id, status="active"))
            db.commit()

    with ThreadPoolExecutor(max_workers=2) as pool:
        revocation = pool.submit(_mark_uncertain, factory, user_id, turn_id, identity)
        assert revocation_holds_writer.wait(timeout=5)
        mutation = pool.submit(mutate_cart)
        assert cart_write_attempted.wait(timeout=5)
        allow_revocation_commit.set()
        revocation.result(timeout=5)
        with pytest.raises(CartExecutionGrantDenied):
            mutation.result(timeout=5)

    with factory() as db:
        turn = db.get(ConversationTurn, turn_id)
        fence = db.get(ConversationExecutionFence, identity.execution_id)
        assert turn is not None and turn.status == "UNCERTAIN"
        assert fence is not None and fence.state == "REVOKED"
        assert db.query(Cart).filter(Cart.user_id == user_id).count() == 0
