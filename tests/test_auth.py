"""Authentication and evaluation-token tests using isolated SQLite databases."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import UUID, uuid4

import jwt
import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from sqlalchemy import func, select

from backend.app import auth as auth_module
from backend.app.auth import get_current_user
from backend.app.config import Settings
from backend.app.database import create_database_engine, create_session_factory, get_db
from backend.app.models import Base, DietaryProfile, User
from backend.app.routers import eval_auth
from backend.app.auth import get_auth_settings
from backend.app.main import app

TEST_SECRET = "n7F!q2L@v5R#x8C$k1M%p4W^z9B&h6D*"
TEST_SETTINGS = Settings(
    _env_file=None,
    environment="development",
    jwt_secret_key=SecretStr(TEST_SECRET),
)
ISSUER = TEST_SETTINGS.jwt_issuer
AUDIENCE = TEST_SETTINGS.jwt_audience


@pytest.fixture
def auth_context():
    engine = create_database_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    session_factory = create_session_factory(engine)

    def override_db():
        with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_auth_settings] = lambda: TEST_SETTINGS
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client, session_factory, TEST_SETTINGS
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
        engine.dispose()


def _claims(user_id: UUID, **overrides: object) -> dict[str, object]:
    now = datetime.now(UTC)
    values: dict[str, object] = {
        "sub": str(user_id),
        "iat": now,
        "exp": now + timedelta(minutes=5),
        "iss": ISSUER,
        "aud": AUDIENCE,
    }
    values.update(overrides)
    return values


def _token(user_id: UUID, secret: str = TEST_SECRET, **claim_overrides: object) -> str:
    return jwt.encode(_claims(user_id, **claim_overrides), secret, algorithm="HS256")


def _authenticate(db, token: str | None, scheme: str = "Bearer", settings: Settings = TEST_SETTINGS):
    credentials = None if token is None else HTTPAuthorizationCredentials(scheme=scheme, credentials=token)
    return get_current_user(credentials=credentials, db=db, settings=settings)


def _assert_unauthorized(action) -> None:
    with pytest.raises(HTTPException) as error:
        action()
    assert error.value.status_code == 401
    assert error.value.headers == {"WWW-Authenticate": "Bearer"}


def test_eval_token_creates_fresh_user_profile_and_standard_token(auth_context) -> None:
    client, session_factory, settings = auth_context
    payload = {
        "diet": "jain",
        "allergens": ["peanut", "tree_nut"],
        "city": "Bengaluru",
        "budget": 450.25,
    }

    first_response = client.post("/api/eval/token", json=payload)
    second_response = client.post("/api/eval/token", json=payload)

    assert first_response.status_code == 200
    assert second_response.status_code == 200
    first = first_response.json()
    second = second_response.json()
    assert set(first) == {"access_token", "token_type", "expires_in"}
    assert first["token_type"] == "bearer"
    assert first["expires_in"] == settings.jwt_access_token_expire_seconds
    assert first["access_token"] != second["access_token"]

    claims = jwt.decode(
        first["access_token"], TEST_SECRET, algorithms=["HS256"], issuer=ISSUER, audience=AUDIENCE
    )
    assert set(claims) == {"sub", "iat", "exp", "iss", "aud"}
    assert claims["exp"] - claims["iat"] == first["expires_in"]
    first_user_id = UUID(claims["sub"])

    with session_factory() as db:
        users = list(db.scalars(select(User).order_by(User.created_at, User.id)))
        profiles = list(db.scalars(select(DietaryProfile)))
        assert len(users) == len(profiles) == 2
        assert len({user.id for user in users}) == 2
        profile = db.get(DietaryProfile, first_user_id)
        assert profile is not None
        assert profile.diet == "jain"
        assert profile.allergens == payload["allergens"]
        assert profile.city == payload["city"]
        assert profile.budget == Decimal("450.25")


@pytest.mark.parametrize("environment", ["production", "staging", "test"])
def test_eval_token_is_hidden_outside_explicit_development(auth_context, environment: str) -> None:
    client, session_factory, _ = auth_context
    settings = Settings(
        _env_file=None,
        environment=environment,
        jwt_secret_key=SecretStr(TEST_SECRET),
    )
    app.dependency_overrides[get_auth_settings] = lambda: settings

    response = client.post(
        "/api/eval/token",
        json={"diet": "veg", "allergens": [], "city": "Pune"},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Not found"}
    with session_factory() as db:
        assert db.scalar(select(func.count()).select_from(User)) == 0


def test_application_environment_defaults_to_production() -> None:
    settings = Settings(
        _env_file=None,
        jwt_secret_key=SecretStr(TEST_SECRET),
    )
    assert settings.environment == "production"


@pytest.mark.parametrize("diet", ["veg", "jain", "eggetarian", "nonveg"])
def test_eval_token_accepts_each_supported_diet(auth_context, diet: str) -> None:
    client, _, _ = auth_context
    response = client.post(
        "/api/eval/token", json={"diet": diet, "allergens": [], "city": "Pune"}
    )
    assert response.status_code == 200


@pytest.mark.parametrize("budget", [-1, "NaN", "Infinity", "-Infinity"])
def test_eval_token_rejects_negative_or_nonfinite_budget(auth_context, budget: object) -> None:
    client, session_factory, _ = auth_context
    response = client.post(
        "/api/eval/token",
        json={"diet": "veg", "allergens": [], "city": "Pune", "budget": budget},
    )
    assert response.status_code == 422
    with session_factory() as db:
        assert db.scalar(select(func.count()).select_from(User)) == 0


def test_eval_token_rejects_invalid_fields_and_client_identity(auth_context) -> None:
    client, session_factory, _ = auth_context
    invalid_payloads = [
        {"diet": "pescatarian", "allergens": [], "city": "Pune"},
        {"diet": "veg", "allergens": [12], "city": "Pune"},
        {"diet": "veg", "allergens": [], "city": "   "},
        {"diet": "veg", "allergens": [], "city": "Pune", "user_id": str(uuid4())},
    ]
    for payload in invalid_payloads:
        assert client.post("/api/eval/token", json=payload).status_code == 422
    with session_factory() as db:
        assert db.scalar(select(func.count()).select_from(User)) == 0


def test_missing_or_wrong_scheme_credentials_use_consistent_401(auth_context) -> None:
    _, session_factory, settings = auth_context
    with session_factory() as db:
        _assert_unauthorized(lambda: _authenticate(db, None, settings=settings))
        _assert_unauthorized(lambda: _authenticate(db, "anything", scheme="Basic", settings=settings))


@pytest.mark.parametrize("bad_token", ["not-a-jwt", "a.b", "", "..."])
def test_malformed_tokens_are_rejected_consistently(auth_context, bad_token: str) -> None:
    _, session_factory, settings = auth_context
    with session_factory() as db:
        _assert_unauthorized(lambda: _authenticate(db, bad_token, settings=settings))


def test_expired_wrong_signature_issuer_audience_and_algorithm_are_rejected(auth_context) -> None:
    _, session_factory, settings = auth_context
    user_id = uuid4()
    expired = _token(
        user_id,
        iat=datetime.now(UTC) - timedelta(minutes=10),
        exp=datetime.now(UTC) - timedelta(minutes=5),
    )
    wrong_signature = _token(
        user_id, secret="another-key-with-more-than-48-bytes-for-hs384-test-123456789"
    )
    wrong_issuer = _token(user_id, iss="someone-else")
    wrong_audience = _token(user_id, aud="someone-else")
    wrong_algorithm = jwt.encode(
        _claims(user_id), TEST_SECRET + "hs384-extra-key-material-1234567890", algorithm="HS384"
    )

    with session_factory() as db:
        for bad_token in [expired, wrong_signature, wrong_issuer, wrong_audience, wrong_algorithm]:
            _assert_unauthorized(lambda token=bad_token: _authenticate(db, token, settings=settings))


@pytest.mark.parametrize("missing_claim", ["sub", "exp", "iat", "iss", "aud"])
def test_required_jwt_claims_are_enforced(auth_context, missing_claim: str) -> None:
    _, session_factory, settings = auth_context
    claims = _claims(uuid4())
    claims.pop(missing_claim)
    token = jwt.encode(claims, TEST_SECRET, algorithm="HS256")
    with session_factory() as db:
        _assert_unauthorized(lambda: _authenticate(db, token, settings=settings))


def test_malformed_subject_nonexistent_and_inactive_users_are_rejected(auth_context) -> None:
    _, session_factory, settings = auth_context
    malformed_subject = _token(uuid4(), sub="not-a-uuid")
    nonexistent = _token(uuid4())
    with session_factory() as db:
        _assert_unauthorized(lambda: _authenticate(db, malformed_subject, settings=settings))
        _assert_unauthorized(lambda: _authenticate(db, nonexistent, settings=settings))
        inactive = User(is_active=False)
        db.add(inactive)
        db.commit()
        _assert_unauthorized(lambda: _authenticate(db, _token(inactive.id), settings=settings))


def test_bearer_identity_is_resolved_from_signed_subject(auth_context) -> None:
    _, session_factory, settings = auth_context
    first_user, second_user = User(), User()
    with session_factory() as db:
        db.add_all([first_user, second_user])
        db.commit()
        first_id, second_id = first_user.id, second_user.id
        authenticated_first = _authenticate(db, _token(first_id), settings=settings)
        authenticated_second = _authenticate(db, _token(second_id), settings=settings)
        assert authenticated_first.id == first_id
        assert authenticated_second.id == second_id
        assert authenticated_first.id != authenticated_second.id


def test_token_creation_failure_rolls_back_user_and_profile(auth_context, monkeypatch) -> None:
    client, session_factory, _ = auth_context

    def fail_signing(*args, **kwargs):
        raise RuntimeError("simulated signer failure")

    monkeypatch.setattr(eval_auth, "create_access_token", fail_signing)
    response = client.post(
        "/api/eval/token", json={"diet": "veg", "allergens": [], "city": "Pune"}
    )
    assert response.status_code == 500
    with session_factory() as db:
        assert db.scalar(select(func.count()).select_from(User)) == 0
        assert db.scalar(select(func.count()).select_from(DietaryProfile)) == 0


@pytest.mark.parametrize(
    "secret",
    ["short", "x" * 48, "change-me-" + "R" * 40, "placeholder-" + "n" * 40],
)
def test_jwt_secret_rejects_short_repeated_or_placeholder_values(secret: str) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, jwt_secret_key=SecretStr(secret))


def test_jwt_secret_is_mandatory(monkeypatch) -> None:
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_missing_jwt_configuration_returns_service_unavailable(auth_context, monkeypatch) -> None:
    client, _, _ = auth_context
    # The process may have production JWT settings. Exercise the missing-key
    # path explicitly while keeping this unrestricted endpoint in development,
    # where it reaches the authentication-configuration dependency.
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setattr(
        auth_module,
        "get_settings",
        lambda: Settings(_env_file=None, environment="development"),
    )
    app.dependency_overrides[get_auth_settings] = lambda: auth_module.get_auth_settings()
    response = client.post(
        "/api/eval/token", json={"diet": "veg", "allergens": [], "city": "Pune"}
    )
    assert response.status_code == 503
