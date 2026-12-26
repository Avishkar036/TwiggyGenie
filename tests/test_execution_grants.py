from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
import logging
from pathlib import Path
import time
from uuid import uuid4

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from pydantic import SecretStr, ValidationError

from backend.app.config import Settings
from backend.app.database import create_database_engine, create_session_factory
from backend.app.models import Base, ConversationSession, ConversationTurn, User
from backend.app.services.conversation_turns import (
    ConversationExecutionIdentity,
    activate_conversation_execution_fence,
    claim_conversation_session_turn,
    finish_conversation_execution_fence,
    fingerprint_chat_request,
    reserve_conversation_turn,
    revoke_conversation_execution_fence,
)
from backend.app.services.execution_grants import (
    EXECUTION_GRANT_ALGORITHM,
    EXECUTION_GRANT_MAX_KEY_OVERLAP_SECONDS,
    EXECUTION_GRANT_VERSION,
    ExecutionGrantConfigurationError,
    ExecutionGrantTransactionOwnershipError,
    InvalidExecutionGrant,
    issue_execution_grant,
    verify_execution_grant,
    _GrantConfiguration,
    _is_key_currently_trusted,
)

# These fixed RSA key pairs exist only for deterministic security tests.
_FIXTURE_DIR = Path(__file__).parent / "fixtures" / "execution_grant_test_keys"
_PRIVATE_A = (_FIXTURE_DIR / "signer_a_private.pem").read_text(encoding="ascii")
_PUBLIC_A = (_FIXTURE_DIR / "signer_a_public.pem").read_text(encoding="ascii")
_PRIVATE_B = (_FIXTURE_DIR / "signer_b_private.pem").read_text(encoding="ascii")
_PUBLIC_B = (_FIXTURE_DIR / "signer_b_public.pem").read_text(encoding="ascii")
_WEAK_PRIVATE = (_FIXTURE_DIR / "weak_private.pem").read_text(encoding="ascii")
_WEAK_PUBLIC = (_FIXTURE_DIR / "weak_public.pem").read_text(encoding="ascii")
_TEST_JWT_SECRET = "n7F!q2L@v5R#x8C$k1M%p4W^z9B&h6D*"
KID_A = "grant-test-2026a"
KID_B = "grant-test-2026b"


def _settings(
    *,
    private_key: str | None = _PRIVATE_A,
    active_kid: str | None = KID_A,
    public_keys: dict[str, str] | None = None,
    retired_at: dict[str, int] | None = None,
    lifetime: int = 120,
    jwt_secret: str = _TEST_JWT_SECRET,
) -> Settings:
    if public_keys is None:
        public_keys = {KID_A: _PUBLIC_A}
    return Settings(
        _env_file=None,
        jwt_secret_key=SecretStr(jwt_secret),
        execution_grant_private_key=(
            None if private_key is None else SecretStr(private_key)
        ),
        execution_grant_active_kid=active_kid,
        execution_grant_public_keys=public_keys,
        execution_grant_retired_at=retired_at or {},
        execution_grant_lifetime_seconds=lifetime,
    )


@pytest.fixture
def grant_db(tmp_path):
    engine = create_database_engine(
        f"sqlite+pysqlite:///{tmp_path / 'execution-grants.sqlite'}"
    )
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)
    try:
        yield factory
    finally:
        engine.dispose()


def _activate(factory, *, session_scoped: bool = False) -> ConversationExecutionIdentity:
    with factory.begin() as db:
        user = User()
        db.add(user)
        db.flush()
        user_id = user.id
        session_id = None
        if session_scoped:
            session = ConversationSession(
                user_id=user_id,
                conversation_state={"messages": []},
            )
            db.add(session)
            db.flush()
            session_id = session.id

    with factory() as db:
        turn = reserve_conversation_turn(
            db,
            user_id=user_id,
            idempotency_key=uuid4(),
            request_fingerprint=fingerprint_chat_request("Grant test"),
            session_id=session_id,
        )
        turn_id = turn.id

    if session_id is not None:
        with factory() as db:
            claim_conversation_session_turn(
                db,
                user_id=user_id,
                session_id=session_id,
                turn_id=turn_id,
                expected_session_version=1,
            )
    with factory() as db:
        return activate_conversation_execution_fence(
            db,
            user_id=user_id,
            turn_id=turn_id,
            expected_session_version=1 if session_id is not None else None,
        )


def _payload(token: str) -> dict[str, object]:
    return jwt.decode(token, options={"verify_signature": False, "verify_exp": False})


def _private_key(pem: str):
    return serialization.load_pem_private_key(pem.encode("ascii"), password=None)


def _signed(
    payload: dict[str, object],
    *,
    private_pem: str = _PRIVATE_A,
    kid: str | None = KID_A,
    algorithm: str = "RS256",
    extra_headers: dict[str, object] | None = None,
) -> str:
    headers: dict[str, object] = {"typ": "JWT"}
    if kid is not None:
        headers["kid"] = kid
    if extra_headers:
        headers.update(extra_headers)
    if algorithm == "none":
        return jwt.encode(payload, key=None, algorithm="none", headers=headers)
    if algorithm == "HS256":
        return jwt.encode(payload, _TEST_JWT_SECRET, algorithm=algorithm, headers=headers)
    return jwt.encode(payload, _private_key(private_pem), algorithm=algorithm, headers=headers)


def _resign(token: str, **updates: object) -> str:
    payload = _payload(token)
    payload.update(updates)
    return _signed(payload)


def _issued_token(factory, identity, settings: Settings) -> str:
    with factory() as db:
        token = issue_execution_grant(db, identity=identity, settings=settings)
        assert not db.in_transaction()
        return token


def test_rs256_session_and_turn_scope_grants_round_trip(grant_db) -> None:
    settings = _settings()
    for session_scoped in (False, True):
        identity = _activate(grant_db, session_scoped=session_scoped)
        token = _issued_token(grant_db, identity, settings)
        header = jwt.get_unverified_header(token)
        claims = verify_execution_grant(token, settings=settings)
        assert header == {"alg": "RS256", "typ": "JWT", "kid": KID_A}
        assert claims.key_id == KID_A
        assert claims.execution_id == identity.execution_id
        assert claims.turn_id == identity.turn_id
        assert claims.user_id == identity.user_id
        assert claims.session_id == identity.session_id
        assert claims.generation == identity.generation
        assert claims.token_version == EXECUTION_GRANT_VERSION
        assert claims.issuer == "twiggy-genie-execution-grants"
        assert claims.audience == "twiggy-genie-execution-worker"
        assert int((claims.expires_at - claims.issued_at).total_seconds()) == 120
        assert claims.generation_scope_kind == ("SESSION" if session_scoped else "TURN")
        assert claims.generation_scope_id == (
            identity.session_id if session_scoped else identity.turn_id
        )


@pytest.mark.parametrize("identity_field", ["user_id", "turn_id", "session_id", "generation"])
def test_cross_identity_or_generation_cannot_issue(identity_field: str, grant_db) -> None:
    identity = _activate(grant_db, session_scoped=identity_field == "session_id")
    if identity_field == "generation":
        changed = replace(identity, generation=identity.generation + 1)
    elif identity_field == "session_id":
        changed = replace(identity, session_id=uuid4())
    else:
        changed = replace(identity, **{identity_field: uuid4()})
    with grant_db() as db:
        with pytest.raises(InvalidExecutionGrant):
            issue_execution_grant(db, identity=changed, settings=_settings())
        assert not db.in_transaction()


def test_issue_requires_committed_exact_active_fence(grant_db) -> None:
    with grant_db.begin() as db:
        user = User()
        db.add(user)
        db.flush()
        user_id = user.id
    with grant_db() as db:
        turn = reserve_conversation_turn(
            db,
            user_id=user_id,
            idempotency_key=uuid4(),
            request_fingerprint=fingerprint_chat_request("Not activated"),
            session_id=None,
        )
        forged = ConversationExecutionIdentity(
            execution_id=uuid4(),
            generation=1,
            user_id=user_id,
            turn_id=turn.id,
            session_id=None,
        )
    with grant_db() as db:
        with pytest.raises(InvalidExecutionGrant):
            issue_execution_grant(db, identity=forged, settings=_settings())
        assert not db.in_transaction()


def test_revoked_fence_cannot_issue_a_grant(grant_db) -> None:
    identity = _activate(grant_db)
    with grant_db() as db:
        assert revoke_conversation_execution_fence(
            db,
            user_id=identity.user_id,
            turn_id=identity.turn_id,
            execution_id=identity.execution_id,
            generation=identity.generation,
            session_id=identity.session_id,
        )
    with grant_db() as db:
        with pytest.raises(InvalidExecutionGrant):
            issue_execution_grant(db, identity=identity, settings=_settings())


def test_finished_fence_cannot_issue_a_grant(grant_db) -> None:
    identity = _activate(grant_db, session_scoped=True)
    with grant_db.begin() as db:
        turn = db.get(ConversationTurn, identity.turn_id)
        assert turn is not None
        turn.status = "COMPLETED"
        turn.completed_response = {
            "session_id": str(identity.session_id),
            "assistant_message": "Test completed turn.",
            "conversation_stage": "responding",
            "pending_clarification_question": None,
            "missing_required_information": [],
        }
    with grant_db() as db:
        assert finish_conversation_execution_fence(
            db,
            user_id=identity.user_id,
            turn_id=identity.turn_id,
            execution_id=identity.execution_id,
            generation=identity.generation,
            session_id=identity.session_id,
        )
    with grant_db() as db:
        with pytest.raises(InvalidExecutionGrant):
            issue_execution_grant(db, identity=identity, settings=_settings())


@pytest.mark.parametrize("part", ["payload", "signature"])
def test_tampered_grants_fail_closed(part: str, grant_db) -> None:
    identity = _activate(grant_db)
    token = _issued_token(grant_db, identity, _settings())
    pieces = token.split(".")
    index = 1 if part == "payload" else 2
    pieces[index] = ("A" if pieces[index][0] != "A" else "B") + pieces[index][1:]
    with pytest.raises(InvalidExecutionGrant):
        verify_execution_grant(".".join(pieces), settings=_settings())


def test_expired_and_future_issued_grants_are_rejected(grant_db) -> None:
    identity = _activate(grant_db)
    token = _issued_token(grant_db, identity, _settings())
    claims = _payload(token)
    now = int(time.time())
    with pytest.raises(InvalidExecutionGrant):
        verify_execution_grant(
            _signed({**claims, "iat": now - 180, "exp": now - 60}),
            settings=_settings(),
        )
    with pytest.raises(InvalidExecutionGrant):
        verify_execution_grant(
            _signed({**claims, "iat": now + 600, "exp": now + 720}),
            settings=_settings(),
        )


@pytest.mark.parametrize("updates", [
    {"iss": "wrong-issuer"},
    {"aud": "wrong-audience"},
    {"token_version": 2},
    {"generation": True},
    {"generation": 0},
    {"iat": True},
    {"exp": "future"},
])
def test_wrong_issuer_audience_version_and_claim_types_fail_closed(grant_db, updates) -> None:
    identity = _activate(grant_db)
    token = _issued_token(grant_db, identity, _settings())
    with pytest.raises(InvalidExecutionGrant):
        verify_execution_grant(_resign(token, **updates), settings=_settings())


@pytest.mark.parametrize("updates", [
    {"execution_id": "not-a-uuid"},
    {"user_id": 7},
    {"scope": {"kind": "TURN", "id": str(uuid4())}},
    {"scope": {"kind": [], "id": str(uuid4())}},
    {"scope": {"kind": "TURN", "id": []}},
    {"session_id": str(uuid4())},
])
def test_malformed_and_inconsistent_claims_are_rejected(grant_db, updates) -> None:
    identity = _activate(grant_db, session_scoped=updates.get("scope") is not None)
    token = _issued_token(grant_db, identity, _settings())
    with pytest.raises(InvalidExecutionGrant):
        verify_execution_grant(_resign(token, **updates), settings=_settings())


@pytest.mark.parametrize("header", [
    {},
    {"kid": ""},
    {"kid": "../untrusted"},
    {"kid": "unknown-kid"},
    {"kid": KID_A, "jwk": {"kty": "RSA", "n": "untrusted", "e": "AQAB"}},
    {"kid": KID_A, "jku": "https://untrusted.example/keys"},
    {"kid": KID_A, "x5u": "https://untrusted.example/cert"},
    {"kid": KID_A, "crit": ["jku"]},
])
def test_missing_malformed_unknown_or_untrusted_header_is_rejected(header, grant_db) -> None:
    identity = _activate(grant_db)
    token = _issued_token(grant_db, identity, _settings())
    payload = _payload(token)
    token = _signed(payload, kid=None, extra_headers=header)
    with pytest.raises(InvalidExecutionGrant):
        verify_execution_grant(token, settings=_settings())


@pytest.mark.parametrize("algorithm", ["HS256", "none", "PS256"])
def test_only_rs256_is_accepted(algorithm: str, grant_db) -> None:
    identity = _activate(grant_db)
    claims = _payload(_issued_token(grant_db, identity, _settings()))
    token = _signed(claims, algorithm=algorithm)
    with pytest.raises(InvalidExecutionGrant):
        verify_execution_grant(token, settings=_settings())


def test_public_key_only_verifier_can_verify_but_cannot_issue(grant_db) -> None:
    identity = _activate(grant_db)
    signer = _settings()
    token = _issued_token(grant_db, identity, signer)
    verifier = _settings(private_key=None)
    assert verify_execution_grant(token, settings=verifier).key_id == KID_A
    with grant_db() as db:
        with pytest.raises(ExecutionGrantConfigurationError):
            issue_execution_grant(db, identity=identity, settings=verifier)
        assert not db.in_transaction()


def test_wrong_public_key_and_mismatched_signing_pair_fail_closed(grant_db) -> None:
    identity = _activate(grant_db)
    token = _issued_token(grant_db, identity, _settings())
    wrong_verifier = _settings(private_key=None, public_keys={KID_A: _PUBLIC_B})
    with pytest.raises(InvalidExecutionGrant):
        verify_execution_grant(token, settings=wrong_verifier)
    mismatch = _settings(public_keys={KID_A: _PUBLIC_B})
    with grant_db() as db:
        with pytest.raises(ExecutionGrantConfigurationError):
            issue_execution_grant(db, identity=identity, settings=mismatch)
        assert not db.in_transaction()


def test_weak_rsa_keys_are_rejected_for_signing_and_verification(grant_db) -> None:
    identity = _activate(grant_db)
    weak_settings = _settings(
        private_key=_WEAK_PRIVATE,
        public_keys={KID_A: _WEAK_PUBLIC},
    )
    with grant_db() as db:
        with pytest.raises(ExecutionGrantConfigurationError):
            issue_execution_grant(db, identity=identity, settings=weak_settings)
        assert not db.in_transaction()
    with pytest.raises(ExecutionGrantConfigurationError):
        verify_execution_grant("synthetic", settings=weak_settings)


def test_verified_signature_does_not_imply_fence_is_still_active(grant_db) -> None:
    identity = _activate(grant_db)
    settings = _settings()
    token = _issued_token(grant_db, identity, settings)
    with grant_db() as db:
        assert revoke_conversation_execution_fence(
            db,
            user_id=identity.user_id,
            turn_id=identity.turn_id,
            execution_id=identity.execution_id,
            generation=identity.generation,
            session_id=identity.session_id,
        )
    # Cryptographic verification intentionally does not replace the live-fence
    # check a future MCP/Commerce enforcement boundary must perform.
    claims = verify_execution_grant(token, settings=settings)
    assert claims.execution_id == identity.execution_id


def test_active_key_signs_and_old_key_verifies_only_during_bounded_overlap(grant_db) -> None:
    identity = _activate(grant_db)
    old_settings = _settings()
    old_token = _issued_token(grant_db, identity, old_settings)
    retired = int(time.time())
    rotated = _settings(
        private_key=_PRIVATE_B,
        active_kid=KID_B,
        public_keys={KID_A: _PUBLIC_A, KID_B: _PUBLIC_B},
        retired_at={KID_A: retired},
    )
    new_token = _issued_token(grant_db, identity, rotated)
    assert jwt.get_unverified_header(new_token)["kid"] == KID_B
    assert verify_execution_grant(old_token, settings=rotated).key_id == KID_A
    assert verify_execution_grant(new_token, settings=rotated).key_id == KID_B
    assert EXECUTION_GRANT_MAX_KEY_OVERLAP_SECONDS == 300
    retired_private_cannot_sign_under_the_new_active_kid = _settings(
        private_key=_PRIVATE_A,
        active_kid=KID_B,
        public_keys={KID_A: _PUBLIC_A, KID_B: _PUBLIC_B},
        retired_at={KID_A: retired},
    )
    with grant_db() as db:
        with pytest.raises(ExecutionGrantConfigurationError):
            issue_execution_grant(
                db,
                identity=identity,
                settings=retired_private_cannot_sign_under_the_new_active_kid,
            )


def test_retired_key_window_boundaries_are_exact_and_deterministic() -> None:
    retired = 1_800_000_000
    config = _GrantConfiguration(
        private_key_pem=None,
        active_kid=KID_B,
        public_key_pems={KID_A: _PUBLIC_A, KID_B: _PUBLIC_B},
        retired_at={KID_A: retired},
        lifetime_seconds=EXECUTION_GRANT_MAX_KEY_OVERLAP_SECONDS,
    )
    args = {"config": config, "kid": KID_A, "issued_at": retired,
            "expires_at": retired + EXECUTION_GRANT_MAX_KEY_OVERLAP_SECONDS}
    assert _is_key_currently_trusted(**args, now=retired + 300)
    assert not _is_key_currently_trusted(**args, now=retired + 301)
    assert not _is_key_currently_trusted(
        config,
        kid=KID_A,
        issued_at=retired + 1,
        expires_at=retired + 300,
        now=retired + 1,
    )
    assert not _is_key_currently_trusted(
        config,
        kid=KID_A,
        issued_at=retired,
        expires_at=retired + 301,
        now=retired + 300,
    )


def test_removed_or_expired_old_key_cannot_verify(grant_db) -> None:
    identity = _activate(grant_db)
    old_token = _issued_token(grant_db, identity, _settings())
    removed = _settings(
        private_key=None,
        active_kid=KID_B,
        public_keys={KID_B: _PUBLIC_B},
    )
    with pytest.raises(InvalidExecutionGrant):
        verify_execution_grant(old_token, settings=removed)

    now = int(time.time())
    claims = _payload(old_token)
    expired_overlap = _settings(
        private_key=None,
        active_kid=KID_B,
        public_keys={KID_A: _PUBLIC_A, KID_B: _PUBLIC_B},
        retired_at={KID_A: now - EXECUTION_GRANT_MAX_KEY_OVERLAP_SECONDS - 1},
    )
    reissued_after_retirement = _signed(
        {**claims, "iat": now - 10, "exp": now + 110},
        kid=KID_A,
    )
    with pytest.raises(InvalidExecutionGrant):
        verify_execution_grant(reissued_after_retirement, settings=expired_overlap)


def test_no_grant_configuration_never_falls_back_to_customer_jwt_key(grant_db) -> None:
    identity = _activate(grant_db)
    unconfigured = _settings(private_key=None, active_kid=None, public_keys={})
    with grant_db() as db:
        with pytest.raises(ExecutionGrantConfigurationError):
            issue_execution_grant(db, identity=identity, settings=unconfigured)
        assert not db.in_transaction()
    with pytest.raises(ExecutionGrantConfigurationError):
        verify_execution_grant("not-a-token", settings=unconfigured)


def test_execution_signing_key_cannot_be_customer_jwt_secret() -> None:
    with pytest.raises(ValidationError):
        _settings(jwt_secret=_PRIVATE_A)


def test_settings_reject_malformed_and_unbounded_key_registry() -> None:
    with pytest.raises(ValidationError):
        _settings(active_kid="", public_keys={})
    with pytest.raises(ValidationError):
        _settings(public_keys={KID_A: _PRIVATE_A})
    with pytest.raises(ValidationError):
        _settings(
            active_kid=KID_B,
            public_keys={KID_A: _PUBLIC_A, KID_B: _PUBLIC_B},
            retired_at={},
        )
    with pytest.raises(ValidationError):
        _settings(
            active_kid=KID_B,
            public_keys={KID_A: _PUBLIC_A, KID_B: _PUBLIC_B},
            retired_at={KID_A: int(time.time()) + 60},
        )


def test_malformed_key_material_and_private_key_errors_are_generic(grant_db, caplog) -> None:
    identity = _activate(grant_db)
    malformed_registry = _settings(private_key=None, public_keys={KID_A: "not a public key"})
    with pytest.raises(ExecutionGrantConfigurationError):
        verify_execution_grant("synthetic", settings=malformed_registry)

    malformed_private = _settings(private_key="not a private key")
    with grant_db() as db:
        with pytest.raises(ExecutionGrantConfigurationError) as error:
            issue_execution_grant(db, identity=identity, settings=malformed_private)
    assert _PRIVATE_A not in str(error.value)
    assert "not a private key" not in str(error.value)
    caplog.set_level(logging.DEBUG)
    assert _PRIVATE_A not in caplog.text


def test_exception_messages_and_logs_do_not_contain_tokens_or_private_keys(grant_db, caplog) -> None:
    identity = _activate(grant_db)
    token = _issued_token(grant_db, identity, _settings())
    caplog.set_level(logging.DEBUG)
    with pytest.raises(InvalidExecutionGrant) as error:
        verify_execution_grant(token + "tampered", settings=_settings())
    assert token not in str(error.value)
    assert _PRIVATE_A not in str(error.value)
    assert token not in caplog.text
    assert _PRIVATE_A not in caplog.text


def test_existing_transaction_is_rejected_without_rollback(grant_db) -> None:
    identity = _activate(grant_db)
    with grant_db() as db:
        db.get(User, identity.user_id)
        with pytest.raises(ExecutionGrantTransactionOwnershipError):
            issue_execution_grant(db, identity=identity, settings=_settings())
        assert db.in_transaction()
        db.rollback()
