"""Internal RS256 credentials for durable chat execution fences.

A signed grant is an internal credential, not proof that its durable fence is
still ACTIVE. Consumers must check the authoritative fence at each protected
side-effect boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import re
import time
from typing import TYPE_CHECKING, Literal
from uuid import UUID, uuid4

import jwt
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from backend.app.config import Settings
    from backend.app.services.conversation_turns import ConversationExecutionIdentity

EXECUTION_GRANT_ALGORITHM = "RS256"
EXECUTION_GRANT_ISSUER = "twiggy-genie-execution-grants"
EXECUTION_GRANT_AUDIENCE = "twiggy-genie-execution-worker"
EXECUTION_GRANT_VERSION = 1
EXECUTION_GRANT_MAX_TTL_SECONDS = 300
EXECUTION_GRANT_CLOCK_SKEW_SECONDS = 0
EXECUTION_GRANT_MAX_KEY_OVERLAP_SECONDS = (
    EXECUTION_GRANT_MAX_TTL_SECONDS + EXECUTION_GRANT_CLOCK_SKEW_SECONDS
)
MAX_EXECUTION_GRANT_CHARS = 4096
_KID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_REQUIRED_NON_NULL_CLAIMS = frozenset({
    "aud", "exp", "execution_id", "generation", "iat", "iss", "jti",
    "scope", "token_version", "turn_id", "user_id",
})


class ExecutionGrantError(RuntimeError):
    """Base type for safe internal execution-grant failures."""


class ExecutionGrantConfigurationError(ExecutionGrantError):
    """Signing or verification-key configuration is unavailable or invalid."""


class ExecutionGrantTransactionOwnershipError(ExecutionGrantError):
    """Grant issuance requires a clean database session."""


class InvalidExecutionGrant(ExecutionGrantError):
    """A grant or its associated durable execution identity is invalid."""


@dataclass(frozen=True)
class VerifiedExecutionGrant:
    """Claims validated cryptographically; this does not imply a live fence."""

    execution_id: UUID
    turn_id: UUID
    user_id: UUID
    session_id: UUID | None
    generation_scope_kind: Literal["SESSION", "TURN"]
    generation_scope_id: UUID
    generation: int
    issuer: str
    audience: str
    issued_at: datetime
    expires_at: datetime
    token_version: int
    token_id: UUID
    key_id: str


@dataclass(frozen=True)
class _GrantConfiguration:
    private_key_pem: str | None
    active_kid: str
    public_key_pems: dict[str, str]
    retired_at: dict[str, int]
    lifetime_seconds: int


def _configuration(settings: Settings) -> _GrantConfiguration:
    # Verifier-only services intentionally have no private-key setting at all.
    private_value = getattr(settings, "execution_grant_private_key", None)
    private_key_pem = None if private_value is None else private_value.get_secret_value()
    active_kid = settings.execution_grant_active_kid
    public_key_pems = settings.execution_grant_public_keys
    retired_at = settings.execution_grant_retired_at
    lifetime = settings.execution_grant_lifetime_seconds

    if (
        not isinstance(active_kid, str)
        or _KID_PATTERN.fullmatch(active_kid) is None
        or not isinstance(public_key_pems, dict)
        or active_kid not in public_key_pems
        or type(lifetime) is not int
        or not 30 <= lifetime <= EXECUTION_GRANT_MAX_TTL_SECONDS
    ):
        raise ExecutionGrantConfigurationError(
            "Execution-grant key configuration is unavailable or invalid."
        )
    if any(
        not isinstance(kid, str)
        or _KID_PATTERN.fullmatch(kid) is None
        or not isinstance(pem, str)
        or not pem.strip()
        or "PRIVATE KEY" in pem
        for kid, pem in public_key_pems.items()
    ):
        raise ExecutionGrantConfigurationError(
            "Execution-grant key configuration is unavailable or invalid."
        )
    if (
        not isinstance(retired_at, dict)
        or set(retired_at) != set(public_key_pems) - {active_kid}
        or any(type(value) is not int or value <= 0 for value in retired_at.values())
        or any(value > int(time.time()) for value in retired_at.values())
    ):
        raise ExecutionGrantConfigurationError(
            "Execution-grant key configuration is unavailable or invalid."
        )
    return _GrantConfiguration(
        private_key_pem=private_key_pem,
        active_kid=active_kid,
        public_key_pems=dict(public_key_pems),
        retired_at=dict(retired_at),
        lifetime_seconds=lifetime,
    )


def _identity_scope(
    identity: ConversationExecutionIdentity,
) -> tuple[Literal["SESSION", "TURN"], UUID]:
    try:
        valid = (
            isinstance(identity.execution_id, UUID)
            and isinstance(identity.turn_id, UUID)
            and isinstance(identity.user_id, UUID)
            and (
                identity.session_id is None
                or isinstance(identity.session_id, UUID)
            )
            and type(identity.generation) is int
            and identity.generation >= 1
        )
    except AttributeError:
        valid = False
    if not valid:
        raise InvalidExecutionGrant("The execution identity is invalid.")
    if identity.session_id is None:
        return "TURN", identity.turn_id
    return "SESSION", identity.session_id


def _load_rsa_public_key(pem: str) -> rsa.RSAPublicKey:
    try:
        key = serialization.load_pem_public_key(pem.encode("utf-8"))
    except (ValueError, TypeError, UnsupportedAlgorithm):
        raise ExecutionGrantConfigurationError(
            "Execution-grant public-key configuration is invalid."
        ) from None
    if not isinstance(key, rsa.RSAPublicKey) or not 2048 <= key.key_size <= 8192:
        raise ExecutionGrantConfigurationError(
            "Execution-grant public-key configuration is invalid."
        )
    return key


def _load_public_registry(config: _GrantConfiguration) -> dict[str, rsa.RSAPublicKey]:
    return {
        kid: _load_rsa_public_key(pem)
        for kid, pem in config.public_key_pems.items()
    }


def _load_signing_key(config: _GrantConfiguration) -> rsa.RSAPrivateKey:
    if config.private_key_pem is None:
        raise ExecutionGrantConfigurationError(
            "Execution-grant signing is not configured."
        )
    try:
        key = serialization.load_pem_private_key(
            config.private_key_pem.encode("utf-8"),
            password=None,
        )
    except (ValueError, TypeError, UnsupportedAlgorithm):
        raise ExecutionGrantConfigurationError(
            "Execution-grant private-key configuration is invalid."
        ) from None
    if not isinstance(key, rsa.RSAPrivateKey) or not 2048 <= key.key_size <= 8192:
        raise ExecutionGrantConfigurationError(
            "Execution-grant private-key configuration is invalid."
        )
    return key


def _assert_active_key_pair(
    config: _GrantConfiguration,
    private_key: rsa.RSAPrivateKey,
    public_keys: dict[str, rsa.RSAPublicKey],
) -> None:
    if (
        private_key.public_key().public_numbers()
        != public_keys[config.active_kid].public_numbers()
    ):
        raise ExecutionGrantConfigurationError(
            "Active execution-grant signing and verification keys do not match."
        )


def _is_key_currently_trusted(
    config: _GrantConfiguration,
    *,
    kid: str,
    issued_at: int,
    expires_at: int,
    now: int,
) -> bool:
    if kid == config.active_kid:
        return True
    retired = config.retired_at.get(kid)
    if retired is None:
        return False
    overlap_ends = retired + EXECUTION_GRANT_MAX_KEY_OVERLAP_SECONDS
    return (
        issued_at <= retired
        and expires_at <= overlap_ends
        and now <= overlap_ends
    )


def issue_execution_grant(
    db: Session,
    *,
    identity: ConversationExecutionIdentity,
    settings: Settings,
) -> str:
    """Sign only an identity backed by the exact persisted ACTIVE fence.

    A clean Session is required. This function owns and rolls back its short
    read transaction before signing. Private-key-only configuration cannot issue
    unless the matching active public key is also in the trusted registry.
    """
    config = _configuration(settings)
    private_key = _load_signing_key(config)
    public_keys = _load_public_registry(config)
    _assert_active_key_pair(config, private_key, public_keys)
    scope_kind, scope_id = _identity_scope(identity)
    if db.in_transaction():
        raise ExecutionGrantTransactionOwnershipError(
            "Execution-grant issuance requires a clean database session."
        )
    try:
        # Keep the verifier importable by the standalone MCP package without
        # making that service depend on the ORM or database stack.
        from backend.app.services.conversation_turns import validate_conversation_execution_fence

        active = validate_conversation_execution_fence(
            db,
            user_id=identity.user_id,
            turn_id=identity.turn_id,
            execution_id=identity.execution_id,
            generation=identity.generation,
            session_id=identity.session_id,
        )
        if not active:
            raise InvalidExecutionGrant(
                "The execution identity is not backed by an active fence."
            )
    finally:
        if db.in_transaction():
            db.rollback()

    issued_seconds = int(datetime.now(UTC).timestamp())
    payload = {
        "iss": EXECUTION_GRANT_ISSUER,
        "aud": EXECUTION_GRANT_AUDIENCE,
        "iat": issued_seconds,
        "exp": issued_seconds + config.lifetime_seconds,
        "token_version": EXECUTION_GRANT_VERSION,
        "jti": str(uuid4()),
        "execution_id": str(identity.execution_id),
        "turn_id": str(identity.turn_id),
        "user_id": str(identity.user_id),
        "session_id": None if identity.session_id is None else str(identity.session_id),
        "scope": {"kind": scope_kind, "id": str(scope_id)},
        "generation": identity.generation,
    }
    try:
        return jwt.encode(
            payload,
            private_key,
            algorithm=EXECUTION_GRANT_ALGORITHM,
            headers={"typ": "JWT", "kid": config.active_kid},
        )
    except Exception:
        raise ExecutionGrantConfigurationError(
            "Execution-grant signing failed."
        ) from None


def _uuid_claim(
    payload: dict[str, object],
    name: str,
    *,
    nullable: bool = False,
) -> UUID | None:
    value = payload.get(name)
    if nullable and value is None:
        return None
    if not isinstance(value, str):
        raise InvalidExecutionGrant("The execution grant is invalid.")
    try:
        parsed = UUID(value)
    except (ValueError, TypeError, AttributeError):
        raise InvalidExecutionGrant("The execution grant is invalid.") from None
    if str(parsed) != value:
        raise InvalidExecutionGrant("The execution grant is invalid.")
    return parsed


def verify_execution_grant(
    token: str,
    *,
    settings: Settings,
) -> VerifiedExecutionGrant:
    """Verify signature and claims; callers must separately check the live fence."""
    config = _configuration(settings)
    public_keys = _load_public_registry(config)
    if not isinstance(token, str) or not token or len(token) > MAX_EXECUTION_GRANT_CHARS:
        raise InvalidExecutionGrant("The execution grant is invalid.")
    try:
        header = jwt.get_unverified_header(token)
    except jwt.InvalidTokenError:
        raise InvalidExecutionGrant("The execution grant is invalid.") from None
    if (
        set(header) != {"alg", "typ", "kid"}
        or header.get("alg") != EXECUTION_GRANT_ALGORITHM
        or header.get("typ") != "JWT"
    ):
        raise InvalidExecutionGrant("The execution grant is invalid.")
    kid = header.get("kid")
    if not isinstance(kid, str) or _KID_PATTERN.fullmatch(kid) is None:
        raise InvalidExecutionGrant("The execution grant is invalid.")
    public_key = public_keys.get(kid)
    if public_key is None:
        raise InvalidExecutionGrant("The execution grant is invalid.")
    try:
        payload = jwt.decode(
            token,
            public_key,
            algorithms=[EXECUTION_GRANT_ALGORITHM],
            issuer=EXECUTION_GRANT_ISSUER,
            audience=EXECUTION_GRANT_AUDIENCE,
            leeway=0,
            options={"require": sorted(_REQUIRED_NON_NULL_CLAIMS), "strict_aud": True},
        )
    except (jwt.InvalidTokenError, TypeError, ValueError, OverflowError):
        raise InvalidExecutionGrant("The execution grant is invalid or expired.") from None

    expected_claims = _REQUIRED_NON_NULL_CLAIMS | {"session_id"}
    if not isinstance(payload, dict) or set(payload) != expected_claims:
        raise InvalidExecutionGrant("The execution grant is invalid.")
    if (
        type(payload.get("iss")) is not str
        or payload["iss"] != EXECUTION_GRANT_ISSUER
        or type(payload.get("aud")) is not str
        or payload["aud"] != EXECUTION_GRANT_AUDIENCE
        or type(payload.get("token_version")) is not int
        or payload["token_version"] != EXECUTION_GRANT_VERSION
        or type(payload.get("generation")) is not int
        or payload["generation"] < 1
        or type(payload.get("iat")) is not int
        or type(payload.get("exp")) is not int
    ):
        raise InvalidExecutionGrant("The execution grant is invalid.")

    issued_seconds = payload["iat"]
    expires_seconds = payload["exp"]
    if (
        expires_seconds <= issued_seconds
        or expires_seconds - issued_seconds > config.lifetime_seconds
        or not _is_key_currently_trusted(
            config,
            kid=kid,
            issued_at=issued_seconds,
            expires_at=expires_seconds,
            now=int(time.time()),
        )
    ):
        raise InvalidExecutionGrant("The execution grant is invalid or expired.")

    execution_id = _uuid_claim(payload, "execution_id")
    turn_id = _uuid_claim(payload, "turn_id")
    user_id = _uuid_claim(payload, "user_id")
    session_id = _uuid_claim(payload, "session_id", nullable=True)
    token_id = _uuid_claim(payload, "jti")
    scope = payload.get("scope")
    if not isinstance(scope, dict) or set(scope) != {"kind", "id"}:
        raise InvalidExecutionGrant("The execution grant is invalid.")
    scope_kind = scope.get("kind")
    scope_id_value = scope.get("id")
    if (
        not isinstance(scope_kind, str)
        or scope_kind not in {"SESSION", "TURN"}
        or not isinstance(scope_id_value, str)
    ):
        raise InvalidExecutionGrant("The execution grant is invalid.")
    try:
        scope_id = UUID(scope_id_value)
    except (ValueError, TypeError, AttributeError):
        raise InvalidExecutionGrant("The execution grant is invalid.") from None
    if str(scope_id) != scope_id_value:
        raise InvalidExecutionGrant("The execution grant is invalid.")
    consistent = (
        scope_kind == "TURN" and session_id is None and scope_id == turn_id
    ) or (
        scope_kind == "SESSION" and session_id is not None and scope_id == session_id
    )
    if not consistent:
        raise InvalidExecutionGrant("The execution grant is invalid.")

    return VerifiedExecutionGrant(
        execution_id=execution_id,
        turn_id=turn_id,
        user_id=user_id,
        session_id=session_id,
        generation_scope_kind=scope_kind,
        generation_scope_id=scope_id,
        generation=payload["generation"],
        issuer=payload["iss"],
        audience=payload["aud"],
        issued_at=datetime.fromtimestamp(issued_seconds, UTC),
        expires_at=datetime.fromtimestamp(expires_seconds, UTC),
        token_version=payload["token_version"],
        token_id=token_id,
        key_id=kid,
    )


__all__ = [
    "EXECUTION_GRANT_ALGORITHM",
    "EXECUTION_GRANT_AUDIENCE",
    "EXECUTION_GRANT_CLOCK_SKEW_SECONDS",
    "EXECUTION_GRANT_ISSUER",
    "EXECUTION_GRANT_MAX_KEY_OVERLAP_SECONDS",
    "EXECUTION_GRANT_MAX_TTL_SECONDS",
    "EXECUTION_GRANT_VERSION",
    "ExecutionGrantConfigurationError",
    "ExecutionGrantError",
    "ExecutionGrantTransactionOwnershipError",
    "InvalidExecutionGrant",
    "VerifiedExecutionGrant",
    "issue_execution_grant",
    "verify_execution_grant",
]
