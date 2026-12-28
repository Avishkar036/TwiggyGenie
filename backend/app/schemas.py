"""Pydantic API schemas kept separate from SQLAlchemy entities."""

from datetime import datetime
from decimal import Decimal
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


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


class RestaurantMenuRead(ORMReadSchema):
    """Restaurant summary with a page of matching menu dishes."""

    restaurant: RestaurantRead
    dishes: list[DishRead]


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


class CartValidationWarning(BaseModel):
    """A catalog attribute is unknown and cannot be treated as verified safe."""

    dish_id: str
    dish_name: str
    code: Literal["spice_level_unknown"]
    message: str


class LiveCartPanelItem(BaseModel):
    """Authenticated display projection for one active cart line."""

    id: UUID
    dish_id: str
    dish_name: str
    quantity: int = Field(gt=0)
    unit_price: Decimal = Field(ge=0)
    line_total: Decimal = Field(ge=0)
    veg_type: Literal["veg", "egg", "nonveg"]
    jain_friendly: bool
    allergens: list[str]
    spice_level: int = Field(ge=0, le=5)


class LiveCartPanelResponse(BaseModel):
    """Read-only cart panel response, including an explicit empty cart."""

    cart_id: UUID | None
    restaurant_name: str | None
    items: list[LiveCartPanelItem]
    subtotal: Decimal = Field(ge=0)
    validation_warnings: list[CartValidationWarning] = Field(default_factory=list)


class CartResponse(CartRead):
    """Cart details with snapshot subtotal and explicit safety uncertainty notices."""

    subtotal: Decimal = Field(ge=0)
    validation_warnings: list[CartValidationWarning] = Field(default_factory=list)


class CartAddItemRequest(BaseModel):
    """Dish and quantity to add; price is always sourced from the catalog."""

    model_config = ConfigDict(extra="forbid")

    dish_id: Annotated[str, StringConstraints(min_length=5, max_length=5, pattern=r"^D[0-9]{4}$")]
    quantity: int = Field(gt=0, strict=True)


class CartQuantityUpdateRequest(BaseModel):
    """Replacement quantity for an existing cart line."""

    model_config = ConfigDict(extra="forbid")

    quantity: int = Field(gt=0, strict=True)


class OrderPreviewRequest(BaseModel):
    """Destination and explicit acknowledgment used to create a cart confirmation."""

    model_config = ConfigDict(extra="forbid")

    high_value_confirmed: bool = False
    delivery_latitude: Decimal = Field(ge=-90, le=90, allow_inf_nan=False)
    delivery_longitude: Decimal = Field(ge=-180, le=180, allow_inf_nan=False)


class OrderPreviewItem(BaseModel):
    dish_id: str
    dish_name: str
    quantity: int = Field(gt=0)
    unit_price: Decimal = Field(ge=0)
    line_total: Decimal = Field(ge=0)


class OrderPreviewResponse(BaseModel):
    restaurant: RestaurantRead
    items: list[OrderPreviewItem]
    subtotal: Decimal = Field(ge=0)
    currency: Literal["INR"] = "INR"
    requires_explicit_confirmation: bool
    delivery_latitude: Decimal = Field(ge=-90, le=90)
    delivery_longitude: Decimal = Field(ge=-180, le=180)
    confirmation_id: UUID | None = None
    confirmation_expires_at: datetime | None = None


class OrderPlacementRequest(BaseModel):
    """Backend-issued preview confirmation required for order placement."""

    model_config = ConfigDict(extra="forbid")

    confirmation_id: UUID


class OrderItemRead(ORMReadSchema):
    id: UUID
    dish_id: str
    quantity: int = Field(gt=0)
    unit_price: Decimal = Field(ge=0)
    dish_name_snapshot: str


OrderStatus = Literal[
    "PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED", "CANCELLED"
]


class OrderRead(ORMReadSchema):
    id: UUID
    user_id: UUID
    restaurant_id: str
    status: OrderStatus
    delivery_address_snapshot: dict[str, Any] | None
    subtotal: Decimal = Field(ge=0)
    delivery_fee: Decimal = Field(ge=0)
    tax: Decimal = Field(ge=0)
    total: Decimal = Field(ge=0)
    currency: str
    items: list[OrderItemRead]
    created_at: datetime
    updated_at: datetime


class OrderPlacementResponse(BaseModel):
    id: UUID
    status: OrderStatus
    restaurant: RestaurantRead
    items: list[OrderItemRead]
    subtotal: Decimal = Field(ge=0)
    total: Decimal = Field(ge=0)
    currency: Literal["INR"] = "INR"
    created_at: datetime
    eta_minutes: int | None = Field(default=None, ge=0)


class OrderPlacementStatusResponse(BaseModel):
    status: Literal["NO_PENDING_CONFIRMATION", "AWAITING_CONFIRMATION", "EXPIRED", "PLACED", "UNAVAILABLE"]
    order: OrderPlacementResponse | None = None


class OrderTrackingResponse(BaseModel):
    id: UUID
    status: OrderStatus
    restaurant: RestaurantRead
    items: list[OrderItemRead]
    subtotal: Decimal = Field(ge=0)
    delivery_fee: Decimal = Field(ge=0)
    tax: Decimal = Field(ge=0)
    total: Decimal = Field(ge=0)
    currency: Literal["INR"]
    created_at: datetime
    updated_at: datetime
    eta_minutes: int | None = Field(default=None, ge=0)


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
    delivery_latitude: Decimal | None = Field(default=None, ge=-90, le=90, allow_inf_nan=False, max_digits=9, decimal_places=6)
    delivery_longitude: Decimal | None = Field(default=None, ge=-180, le=180, allow_inf_nan=False, max_digits=9, decimal_places=6)

    @model_validator(mode="after")
    def validate_delivery_location_pair(self) -> "EvalTokenRequest":
        if (self.delivery_latitude is None) != (self.delivery_longitude is None):
            raise ValueError("delivery latitude and longitude must be supplied together")
        return self


class TokenResponse(BaseModel):
    """Standard OAuth-style bearer token response."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(gt=0)


class DeliveryLocationUpdate(BaseModel):
    """Validated synthetic delivery point for the authenticated user's profile."""

    model_config = ConfigDict(extra="forbid")

    delivery_latitude: Decimal = Field(ge=-90, le=90, allow_inf_nan=False, max_digits=9, decimal_places=6)
    delivery_longitude: Decimal = Field(ge=-180, le=180, allow_inf_nan=False, max_digits=9, decimal_places=6)
