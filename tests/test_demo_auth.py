"""Restricted demo login and synthetic profile tests using isolated SQLite."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
from uuid import UUID
from uuid import uuid4

import jwt
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import func, select

from backend.app.auth import create_access_token, get_auth_settings
from backend.app.config import Settings
from backend.app.database import create_database_engine, create_session_factory, get_db
from backend.app.main import app
from backend.app.models import Base, Cart, DemoAuthRateLimit, DietaryProfile, Order, User
from backend.app.services.demo_auth import global_bucket_key


JWT_SECRET = "demo-auth-test-secret-32-bytes-minimum!"
ACCESS_CODE = "synthetic-demo-access-code-for-tests"
VERIFIER = sha256(ACCESS_CODE.encode()).hexdigest()


@pytest.fixture
def demo_auth_context():
    engine = create_database_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)
    settings = Settings(
        _env_file=None,
        environment="production",
        jwt_secret_key=SecretStr(JWT_SECRET),
        demo_auth_enabled=True,
        demo_auth_access_code_sha256=VERIFIER,
        demo_auth_max_failures=2,
        demo_auth_window_seconds=300,
        demo_auth_token_expire_seconds=300,
    )

    def override_db():
        with factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_auth_settings] = lambda: settings
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client, factory, settings
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
        engine.dispose()


def _login(client: TestClient, code: str = ACCESS_CODE):
    return client.post("/api/auth/demo-login", json={"access_code": code})


def test_missing_and_incorrect_codes_are_generic_and_durably_rate_limited(demo_auth_context):
    client, factory, _ = demo_auth_context
    missing = client.post("/api/auth/demo-login", json={})
    incorrect = _login(client, "wrong-code")
    throttled = _login(client)

    assert missing.status_code == incorrect.status_code == 401
    assert missing.json() == incorrect.json() == {"detail": "Demo access could not be verified."}
    assert throttled.status_code == 429
    assert throttled.json() == {"detail": "Demo access is temporarily unavailable. Try again later."}
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(User)) == 0
        bucket = db.scalar(select(DemoAuthRateLimit))
        assert bucket is not None and bucket.failed_attempts == 2


def test_global_rate_limit_ignores_forged_forwarded_headers_and_caller_identity(demo_auth_context):
    _, factory, _ = demo_auth_context
    callers = [
        TestClient(app, client=("10.0.0.8", 51001)),
        TestClient(app, client=("10.0.0.8", 51002)),
        TestClient(app, client=("10.0.0.9", 51003)),
    ]
    forwarded_values = ["198.51.100.11", "203.0.113.77", "192.0.2.90"]
    try:
        failures = [
            caller.post(
                "/api/auth/demo-login",
                json={"access_code": "incorrect-code"},
                headers={"X-Forwarded-For": forwarded},
            )
            for caller, forwarded in zip(callers[:2], forwarded_values[:2], strict=True)
        ]
        blocked = callers[2].post(
            "/api/auth/demo-login",
            json={"access_code": ACCESS_CODE},
            headers={"X-Forwarded-For": forwarded_values[2]},
        )
        assert [response.status_code for response in failures] == [401, 401]
        assert blocked.status_code == 429
        with factory() as db:
            buckets = db.scalars(select(DemoAuthRateLimit)).all()
            assert len(buckets) == 1
            assert buckets[0].failed_attempts == 2
            assert buckets[0].bucket_key == global_bucket_key(VERIFIER)
    finally:
        for caller in callers:
            caller.close()


def test_global_bucket_is_opaque_and_scoped_to_verifier():
    first = global_bucket_key(VERIFIER)
    assert len(first) == 64
    assert first == global_bucket_key(VERIFIER)
    assert first != global_bucket_key("f" * 64)
    assert ACCESS_CODE not in first


def test_short_code_is_rejected_and_counted_as_failed_attempt(demo_auth_context):
    client, factory, _ = demo_auth_context
    response = _login(client, "weak")
    assert response.status_code == 401
    assert response.json() == {"detail": "Demo access could not be verified."}
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(User)) == 0
        assert db.scalar(select(DemoAuthRateLimit.failed_attempts)) == 1


def test_malformed_or_oversized_login_body_never_echoes_submitted_text(demo_auth_context):
    client, _, _ = demo_auth_context
    secret_text = "credential-value-must-not-echo"
    malformed = client.post(
        "/api/auth/demo-login",
        content=f'{{"access_code":"{secret_text}"',
        headers={"Content-Type": "application/json"},
    )
    oversized = _login(client, "x" * 513)
    for response in (malformed, oversized):
        assert response.status_code == 401
        assert secret_text not in response.text


def test_correct_code_issues_short_lived_unique_synthetic_users(demo_auth_context):
    client, factory, settings = demo_auth_context
    first = _login(client)
    second = _login(client)
    assert first.status_code == second.status_code == 200
    first_body, second_body = first.json(), second.json()
    assert first_body["expires_in"] == settings.demo_auth_token_expire_seconds == 300
    assert first_body["access_token"] != second_body["access_token"]
    claims = [jwt.decode(item["access_token"], JWT_SECRET, algorithms=["HS256"], audience=settings.jwt_audience,
                         issuer=settings.jwt_issuer) for item in (first_body, second_body)]
    user_ids = [UUID(item["sub"]) for item in claims]
    assert user_ids[0] != user_ids[1]
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(User)) == 2
        assert db.scalar(select(func.count()).select_from(DietaryProfile)) == 2
        assert all(db.get(DietaryProfile, user_id).city == "Pune" for user_id in user_ids)
        assert db.scalar(select(func.count()).select_from(Order)) == 0


def test_demo_login_disabled_by_default_returns_404_without_creating_user(demo_auth_context):
    client, factory, _ = demo_auth_context
    app.dependency_overrides[get_auth_settings] = lambda: Settings(
        _env_file=None, jwt_secret_key=SecretStr(JWT_SECRET), demo_auth_enabled=False,
        demo_auth_access_code_sha256=VERIFIER,
    )
    response = _login(client)
    assert response.status_code == 404
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(User)) == 0


def test_production_eval_token_remains_hidden_when_demo_login_is_enabled(demo_auth_context):
    client, factory, _ = demo_auth_context
    response = client.post("/api/eval/token", json={"diet": "veg", "allergens": [], "city": "Pune"})
    assert response.status_code == 404
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(User)) == 0


def test_authenticated_profile_location_is_owner_scoped_and_not_echoed(demo_auth_context):
    client, factory, _ = demo_auth_context
    first = _login(client).json()["access_token"]
    second = _login(client).json()["access_token"]
    first_user_id = UUID(jwt.decode(first, JWT_SECRET, algorithms=["HS256"], audience="twiggy-genie-client",
                                    issuer="twiggy-genie-api")["sub"])
    second_user_id = UUID(jwt.decode(second, JWT_SECRET, algorithms=["HS256"], audience="twiggy-genie-client",
                                     issuer="twiggy-genie-api")["sub"])

    saved = client.put("/api/profile/delivery-location", headers={"Authorization": f"Bearer {first}"}, json={
        "delivery_latitude": 18.5204, "delivery_longitude": 73.8567,
    })
    assert saved.status_code == 204
    assert saved.content == b""
    with factory() as db:
        first_profile = db.get(DietaryProfile, first_user_id)
        second_profile = db.get(DietaryProfile, second_user_id)
        assert first_profile.delivery_latitude is not None and first_profile.delivery_longitude is not None
        assert second_profile.delivery_latitude is second_profile.delivery_longitude is None


def test_expired_demo_jwt_cannot_update_profile_and_no_order_is_created(demo_auth_context):
    client, factory, settings = demo_auth_context
    response = _login(client)
    user_id = UUID(jwt.decode(response.json()["access_token"], JWT_SECRET, algorithms=["HS256"],
                              audience=settings.jwt_audience, issuer=settings.jwt_issuer)["sub"])
    expired = create_access_token(user_id, settings, now=datetime.now(UTC) - timedelta(hours=1))
    rejected = client.put("/api/profile/delivery-location", headers={"Authorization": f"Bearer {expired}"}, json={
        "delivery_latitude": 18.5204, "delivery_longitude": 73.8567,
    })
    assert rejected.status_code == 401
    with factory() as db:
        assert db.get(DietaryProfile, user_id).delivery_latitude is None
        assert db.scalar(select(func.count()).select_from(Order)) == 0


def test_demo_identity_cannot_place_order_without_confirmation_and_execution_grant(demo_auth_context):
    client, factory, _ = demo_auth_context
    token = _login(client).json()["access_token"]
    denied = client.post("/api/orders", headers={"Authorization": f"Bearer {token}"}, json={
        "confirmation_id": str(uuid4()),
    })
    assert denied.status_code == 403
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(Order)) == 0


def test_authenticated_users_read_only_their_own_cart(demo_auth_context):
    client, factory, settings = demo_auth_context
    tokens = [_login(client).json()["access_token"] for _ in range(2)]
    user_ids = [UUID(jwt.decode(token, JWT_SECRET, algorithms=["HS256"], audience=settings.jwt_audience,
                               issuer=settings.jwt_issuer)["sub"]) for token in tokens]
    with factory() as db:
        carts = [Cart(user_id=user_id, status="active") for user_id in user_ids]
        db.add_all(carts)
        db.commit()
        cart_ids = [str(cart.id) for cart in carts]
    responses = [client.get("/api/cart", headers={"Authorization": f"Bearer {token}"}) for token in tokens]
    assert [response.status_code for response in responses] == [200, 200]
    assert [response.json()["user_id"] for response in responses] == [str(value) for value in user_ids]
    assert [response.json()["id"] for response in responses] == cart_ids
