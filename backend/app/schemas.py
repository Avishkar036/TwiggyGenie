"""Pydantic API schemas kept separate from SQLAlchemy entities."""

from datetime import datetime
from decimal import Decimal
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class ORMReadSchema(BaseModel):
    """Base for response schemas constructed from ORM attributes."""

    model_config = ConfigDict(from_attributes=True)


class UserRead(ORMReadSchema):
    id: UUID
    is_active: bool
    created_at: datetime
    updated_at: datetime


class DietaryProfileRead(ORMReadSchema):
    user_id: UUID
    diet: Literal["veg", "jain", "eggetarian", "nonveg"]
    allergens: list[str]
    city: str | None = None
    budget: Decimal | None = Field(default=None, ge=0)


class RestaurantRead(ORMReadSchema):
    id: str
    name: str
    city: str
    cuisine: str
    description: str
    lat: Decimal
    lng: Decimal
    rating: Decimal
    open_hours: str
    is_open: bool
    price_band: int


class DishRead(ORMReadSchema):
    id: str
    restaurant_id: str
    name: str
    veg_type: Literal["veg", "egg", "nonveg"]
    jain_friendly: bool
    spice_level: int = Field(ge=0, le=5, description="0 means unknown or unspecified")
    allergens: list[str]
    price: Decimal = Field(ge=0)
    prep_minutes: int = Field(gt=0)
    rating: Decimal = Field(ge=0, le=5)


class CartItemRead(ORMReadSchema):
    id: UUID
    dish_id: str
    quantity: int = Field(gt=0)
    unit_price: Decimal = Field(ge=0)


class CartRead(ORMReadSchema):
    id: UUID
    user_id: UUID
    restaurant_id: str | None
    status: str
    version: int
    items: list[CartItemRead]
    created_at: datetime
    updated_at: datetime


class OrderItemRead(ORMReadSchema):
    id: UUID
    dish_id: str
    quantity: int = Field(gt=0)
    unit_price: Decimal = Field(ge=0)
    dish_name_snapshot: str


class OrderRead(ORMReadSchema):
    id: UUID
    user_id: UUID
    restaurant_id: str
    status: str
    delivery_address_snapshot: dict[str, Any] | None
    subtotal: Decimal = Field(ge=0)
    delivery_fee: Decimal = Field(ge=0)
    tax: Decimal = Field(ge=0)
    total: Decimal = Field(ge=0)
    currency: str
    items: list[OrderItemRead]
    created_at: datetime
    updated_at: datetime


class OrderConfirmationRead(ORMReadSchema):
    id: UUID
    user_id: UUID
    cart_id: UUID
    cart_version_snapshot: int
    cart_snapshot: dict[str, Any]
    cart_snapshot_hash: str
    expires_at: datetime
    consumed_at: datetime | None
    created_at: datetime


class EvalTokenRequest(BaseModel):
    """Dietary profile supplied when creating an evaluation user and token."""

    model_config = ConfigDict(extra="forbid")

    diet: Literal["veg", "jain", "eggetarian", "nonveg"]
    allergens: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]] = Field(
        max_length=32
    )
    city: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
    budget: Decimal | None = Field(default=None, ge=0, allow_inf_nan=False, max_digits=10, decimal_places=2)


class TokenResponse(BaseModel):
    """Standard OAuth-style bearer token response."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(gt=0)
