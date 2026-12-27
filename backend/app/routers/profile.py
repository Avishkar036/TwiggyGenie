"""Authenticated owner-scoped synthetic profile settings."""

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.orm import Session

from backend.app.auth import get_current_user
from backend.app.database import get_db
from backend.app.models import DietaryProfile, User
from backend.app.schemas import DeliveryLocationUpdate


router = APIRouter(prefix="/api/profile", tags=["profile"])


@router.put("/delivery-location", status_code=status.HTTP_204_NO_CONTENT)
def update_delivery_location(
    request: DeliveryLocationUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> Response:
    """Save a validated location for the authenticated profile; never echo coordinates."""
    profile = user.dietary_profile
    if profile is None:
        profile = DietaryProfile(user_id=user.id, diet="veg", allergens=[])
        db.add(profile)
    profile.delivery_latitude = request.delivery_latitude
    profile.delivery_longitude = request.delivery_longitude
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
