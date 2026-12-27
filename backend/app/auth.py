"""JWT creation and reusable bearer-token authentication dependency."""

from datetime import UTC, datetime, timedelta
from uuid import UUID

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import ValidationError
from pydantic_settings import SettingsError
from sqlalchemy.orm import Session

from backend.app.config import Settings, get_settings
from backend.app.database import get_db
from backend.app.models import User

JWT_ALGORITHM = "HS256"
bearer_scheme = HTTPBearer(auto_error=False)


def get_auth_settings() -> Settings:
    """Load validated settings or fail closed when JWT configuration is absent."""
    try:
        return get_settings()
    except (ValidationError, SettingsError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is not configured",
        ) from exc


def create_access_token(
    user_id: UUID,
    settings: Settings,
    *,
    now: datetime | None = None,
    expires_in_seconds: int | None = None,
) -> str:
    """Sign a minimal token containing only identity and validation claims."""
    issued_at = now or datetime.now(UTC)
    lifetime = settings.jwt_access_token_expire_seconds if expires_in_seconds is None else expires_in_seconds
    expires_at = issued_at + timedelta(seconds=lifetime)
    claims = {
        "sub": str(user_id),
        "iat": issued_at,
        "exp": expires_at,
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
    }
    return jwt.encode(
        claims,
        settings.jwt_secret_key.get_secret_value(),
        algorithm=JWT_ALGORITHM,
    )


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired bearer token",
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_auth_settings),
) -> User:
    """Validate a bearer JWT and return its active database user."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise _unauthorized()

    try:
        claims = jwt.decode(
            credentials.credentials,
            settings.jwt_secret_key.get_secret_value(),
            algorithms=[JWT_ALGORITHM],
            issuer=settings.jwt_issuer,
            audience=settings.jwt_audience,
            options={"require": ["sub", "exp", "iat", "iss", "aud"]},
        )
        subject = claims.get("sub")
        if not isinstance(subject, str):
            raise _unauthorized()
        user_id = UUID(subject)
    except (jwt.InvalidTokenError, ValueError, TypeError) as exc:
        raise _unauthorized() from exc

    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise _unauthorized()
    return user
