"""Authenticated restaurant discovery endpoints."""

from decimal import Decimal
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.auth import get_current_user
from backend.app.database import get_db
from backend.app.models import Dish, Restaurant, User
from backend.app.schemas import RestaurantMenuRead, RestaurantRead

router = APIRouter(prefix="/api/restaurants", tags=["restaurants"])


@router.get("", response_model=list[RestaurantRead])
def list_restaurants(
    city: Annotated[str | None, Query(min_length=1, max_length=80, pattern=r".*\S.*")] = None,
    cuisine: Annotated[str | None, Query(min_length=1, max_length=80, pattern=r".*\S.*")] = None,
    veg_available: bool | None = None,
    min_rating: Annotated[Decimal | None, Query(ge=0, le=5)] = None,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
) -> list[Restaurant]:
    """Return a paginated restaurant page, applying only supplied filters."""
    statement = select(Restaurant)

    if city is not None:
        statement = statement.where(func.lower(Restaurant.city) == city.strip().lower())
    if cuisine is not None:
        statement = statement.where(func.lower(Restaurant.cuisine) == cuisine.strip().lower())
    if min_rating is not None:
        statement = statement.where(Restaurant.rating >= min_rating)
    if veg_available is not None:
        has_vegetarian_dish = (
            select(Dish.id)
            .where(Dish.restaurant_id == Restaurant.id, Dish.veg_type == "veg")
            .exists()
        )
        statement = statement.where(
            has_vegetarian_dish if veg_available else ~has_vegetarian_dish
        )

    statement = statement.order_by(Restaurant.id).offset(skip).limit(limit)
    return list(db.scalars(statement).all())


@router.get("/{restaurant_id}/menu", response_model=RestaurantMenuRead)
def get_restaurant_menu(
    restaurant_id: Annotated[str, Path(min_length=4, max_length=4, pattern=r"^R[0-9]{3}$")],
    veg_type: Annotated[Literal["veg", "egg", "nonveg"] | None, Query()] = None,
    jain_friendly: bool | None = None,
    max_price: Annotated[Decimal | None, Query(ge=0)] = None,
    max_spice_level: Annotated[int | None, Query(ge=0, le=5)] = None,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
) -> RestaurantMenuRead:
    """Return restaurant details and a filtered, paginated page of its menu."""
    restaurant = db.get(Restaurant, restaurant_id)
    if restaurant is None:
        raise HTTPException(status_code=404, detail="Restaurant not found")

    statement = select(Dish).where(Dish.restaurant_id == restaurant_id)
    if veg_type is not None:
        statement = statement.where(Dish.veg_type == veg_type)
    if jain_friendly is not None:
        statement = statement.where(Dish.jain_friendly.is_(jain_friendly))
    if max_price is not None:
        statement = statement.where(Dish.price <= max_price)
    if max_spice_level is not None:
        statement = statement.where(Dish.spice_level <= max_spice_level)

    dishes = db.scalars(statement.order_by(Dish.id).offset(skip).limit(limit)).all()
    return RestaurantMenuRead(restaurant=restaurant, dishes=list(dishes))
