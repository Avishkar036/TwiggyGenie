"""Evaluation-user token issuance route."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.auth import create_access_token, get_auth_settings
from backend.app.config import Settings
from backend.app.database import get_db
from backend.app.models import DietaryProfile, User
from backend.app.schemas import EvalTokenRequest, TokenResponse

router = APIRouter(prefix="/api/eval", tags=["evaluation-auth"])


@router.post("/token", response_model=TokenResponse)
def create_evaluation_token(
    request: EvalTokenRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_auth_settings),
) -> TokenResponse:
    """Create a fresh evaluation user/profile and return its signed bearer token."""
    if settings.environment.strip().casefold() != "development":
        # This endpoint creates arbitrary authenticated identities and is only
        # intended for an explicitly configured local development environment.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")

    user = User()
    user.dietary_profile = DietaryProfile(
        diet=request.diet,
        allergens=request.allergens,
        city=request.city,
        budget=request.budget,
        delivery_latitude=request.delivery_latitude,
        delivery_longitude=request.delivery_longitude,
    )

    with db.begin():
        db.add(user)
        db.flush()
        access_token = create_access_token(user.id, settings)

    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        expires_in=settings.jwt_access_token_expire_seconds,
    )
