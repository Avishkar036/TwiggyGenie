from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from backend.app.auth import get_auth_settings
from backend.app.config import CorsSettings, Settings, get_cors_settings
from backend.app.database import get_db
from backend.app.main import create_app


TEST_SETTINGS = Settings(_env_file=None, jwt_secret_key=SecretStr("cors-test-secret-with-enough-entropy-32-bytes!"))
FRONTEND_ORIGIN = "http://localhost:5173"


@pytest.mark.parametrize(
    "origin",
    ["*", "ftp://localhost:5173", "http://user:pass@localhost:5173", "http://localhost:bad", "http://localhost:5173/path", "http://localhost:5173?x=1", "http://localhost:"],
)
def test_cors_settings_reject_malformed_or_wildcard_origins(origin: str) -> None:
    with pytest.raises(ValidationError):
        CorsSettings(_env_file=None, cors_allowed_origins=(origin,))


def test_cors_settings_normalizes_and_rejects_duplicate_origins() -> None:
    settings = CorsSettings(_env_file=None, cors_allowed_origins=("HTTP://LOCALHOST:5173",))
    assert settings.cors_allowed_origins == (FRONTEND_ORIGIN,)
    with pytest.raises(ValidationError):
        CorsSettings(_env_file=None, cors_allowed_origins=(FRONTEND_ORIGIN, "http://LOCALHOST:5173"))


def test_cors_environment_configuration_is_validated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", '["http://localhost:5173"]')
    get_cors_settings.cache_clear()
    try:
        assert get_cors_settings().cors_allowed_origins == (FRONTEND_ORIGIN,)
        monkeypatch.setenv("CORS_ALLOWED_ORIGINS", '["http://localhost:bad"]')
        get_cors_settings.cache_clear()
        with pytest.raises(ValidationError):
            get_cors_settings()
    finally:
        get_cors_settings.cache_clear()


def test_cors_allows_only_configured_origin_and_chat_headers() -> None:
    application = create_app(cors_allowed_origins=(FRONTEND_ORIGIN,))
    application.dependency_overrides[get_auth_settings] = lambda: TEST_SETTINGS
    application.dependency_overrides[get_db] = lambda: None
    try:
        with TestClient(application) as client:
            allowed = client.options(
                "/api/agent/chat",
                headers={
                    "Origin": FRONTEND_ORIGIN,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "authorization,content-type,idempotency-key",
                },
            )
            assert allowed.status_code == 200
            assert allowed.headers["access-control-allow-origin"] == FRONTEND_ORIGIN
            assert allowed.headers.get("access-control-allow-credentials") != "true"
            for header in ("authorization", "content-type", "idempotency-key"):
                assert header in allowed.headers["access-control-allow-headers"].lower()

            profile_update = client.options(
                "/api/profile/delivery-location",
                headers={
                    "Origin": FRONTEND_ORIGIN,
                    "Access-Control-Request-Method": "PUT",
                    "Access-Control-Request-Headers": "authorization,content-type",
                },
            )
            assert profile_update.status_code == 200
            assert "PUT" in profile_update.headers["access-control-allow-methods"]

            disallowed = client.options(
                "/api/agent/chat",
                headers={
                    "Origin": "http://attacker.example",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "authorization,content-type,idempotency-key",
                },
            )
            assert disallowed.status_code == 400
            assert "access-control-allow-origin" not in disallowed.headers

            # CORS only controls browser access; it does not replace JWT auth.
            unauthorized = client.post(
                "/api/agent/chat",
                headers={"Origin": FRONTEND_ORIGIN, "Idempotency-Key": "a5a92fc7-b3a1-488d-86fc-18d1a7d31130"},
                json={"message": "hello"},
            )
            assert unauthorized.status_code == 401
            assert unauthorized.headers["access-control-allow-origin"] == FRONTEND_ORIGIN

            for method, path, requested_headers in (
                ("GET", "/api/cart/panel", "authorization"),
                ("PATCH", "/api/cart/items/00000000-0000-4000-8000-000000000001", "authorization,content-type"),
                ("DELETE", "/api/cart/items/00000000-0000-4000-8000-000000000001", "authorization"),
            ):
                cart_preflight = client.options(
                    path,
                    headers={
                        "Origin": FRONTEND_ORIGIN,
                        "Access-Control-Request-Method": method,
                        "Access-Control-Request-Headers": requested_headers,
                    },
                )
                assert cart_preflight.status_code == 200
                assert cart_preflight.headers["access-control-allow-origin"] == FRONTEND_ORIGIN
                assert method in cart_preflight.headers["access-control-allow-methods"]
                assert "authorization" in cart_preflight.headers["access-control-allow-headers"].lower()
                if "content-type" in requested_headers:
                    assert "content-type" in cart_preflight.headers["access-control-allow-headers"].lower()
    finally:
        application.dependency_overrides.clear()
