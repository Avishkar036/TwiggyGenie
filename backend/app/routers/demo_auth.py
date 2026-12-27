"""Restricted demo authentication and authenticated profile setup."""

import hmac
import json
from datetime import UTC, datetime
from hashlib import sha256

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from backend.app.auth import create_access_token, get_auth_settings, get_current_user
from backend.app.config import Settings
from backend.app.database import get_db
from backend.app.models import DietaryProfile, User
from backend.app.schemas import TokenResponse
from backend.app.services.demo_auth import client_bucket_key, lock_rate_limit_bucket


router = APIRouter(prefix="/api", tags=["demo-authentication"])
GENERIC_LOGIN_DETAIL = "Demo access could not be verified."


@router.post("/auth/demo-login", response_model=TokenResponse)
async def demo_login(
    http_request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_auth_settings),
) -> TokenResponse:
    """Verify a server-held access-code digest, rate-limit failures, then issue a fresh identity."""
    verifier_hex = settings.demo_auth_access_code_sha256
    if not settings.demo_auth_enabled or verifier_hex is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")

    # Parse manually so validation errors never reflect the supplied access code
    # back in FastAPI's default 422 response body.
    body = bytearray()
    too_large = False
    async for chunk in http_request.stream():
        if len(body) + len(chunk) > 4096:
            too_large = True
        elif not too_large:
            body.extend(chunk)
    try:
        payload = json.loads(body) if not too_large else None
    except (json.JSONDecodeError, UnicodeDecodeError):
        payload = None

    verifier = bytes.fromhex(verifier_hex)
    bucket_key = client_bucket_key(
        http_request.client.host if http_request.client is not None else None,
        verifier_hex,
    )
    raw_candidate = payload.get("access_code") if isinstance(payload, dict) else None
    candidate = raw_candidate if isinstance(raw_candidate, str) and len(raw_candidate) <= 512 else ""
    candidate_digest = sha256(candidate.encode("utf-8")).digest()
    digest_matches = hmac.compare_digest(candidate_digest, verifier)
    accepted = digest_matches and len(candidate) >= 32
    now = datetime.now(UTC)

    token: str | None = None
    throttled = False
    with db.begin():
        bucket = lock_rate_limit_bucket(db, bucket_key, now, settings.demo_auth_window_seconds)
        if bucket.failed_attempts >= settings.demo_auth_max_failures:
            throttled = True
        elif not accepted:
            bucket.failed_attempts += 1
        else:
            bucket.failed_attempts = 0
            user = User(dietary_profile=DietaryProfile(
                diet="veg",
                allergens=[],
                city=settings.demo_auth_default_city,
            ))
            db.add(user)
            db.flush()
            token = create_access_token(
                user.id, settings, expires_in_seconds=settings.demo_auth_token_expire_seconds
            )

    if throttled:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Demo access is temporarily unavailable. Try again later.",
            headers={"Retry-After": "60"},
        )
    if token is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=GENERIC_LOGIN_DETAIL)
    return TokenResponse(access_token=token, expires_in=settings.demo_auth_token_expire_seconds)
