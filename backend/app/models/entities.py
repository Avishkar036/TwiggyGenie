"""Database entities for users, catalog, carts, and order snapshots."""

from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    MetaData,
    Numeric,
    SmallInteger,
    String,
    UniqueConstraint,
    Uuid,
    func,
    event,
)
from sqlalchemy.ext.mutable import MutableDict, MutableList
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, validates


class Base(DeclarativeBase):
    """Declarative base with stable names for generated constraints."""

    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_name)s",
            "uq": "uq_%(table_name)s_%(column_0_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
            "pk": "pk_%(table_name)s",
        }
    )


class TimestampMixin:
    """Timezone-aware creation and update timestamps."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )


def _nonnegative(value: Decimal | int | str) -> Decimal:
    amount = Decimal(str(value))
    if amount < 0:
        raise ValueError("monetary values must be nonnegative")
    return amount


class User(TimestampMixin, Base):
    """Application user identity; authentication data is intentionally absent."""

    __tablename__ = "users"

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")

    dietary_profile: Mapped[DietaryProfile | None] = relationship(
        back_populates="user", uselist=False, cascade="all, delete-orphan"
    )
    carts: Mapped[list[Cart]] = relationship(back_populates="user")
    orders: Mapped[list[Order]] = relationship(back_populates="user")
    confirmations: Mapped[list[OrderConfirmation]] = relationship(back_populates="user")


class DietaryProfile(TimestampMixin, Base):
    """A user's dietary preferences and allergen exclusions."""

    __tablename__ = "dietary_profiles"
    __table_args__ = (
        CheckConstraint("diet IN ('veg', 'jain', 'eggetarian', 'nonveg')", name="diet_allowed"),
        CheckConstraint("budget IS NULL OR budget >= 0", name="budget_nonnegative"),
    )

    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    diet: Mapped[str] = mapped_column(String(20), nullable=False)
    allergens: Mapped[list[str]] = mapped_column(MutableList.as_mutable(JSON), nullable=False, default=list)
    city: Mapped[str | None] = mapped_column(String(80))
    budget: Mapped[Decimal | None] = mapped_column(Numeric(10, 2))
    user: Mapped[User] = relationship(back_populates="dietary_profile")

    @validates("budget")
    def validate_budget(self, _: str, value: Decimal | int | str | None) -> Decimal | None:
        return None if value is None else _nonnegative(value)


class Restaurant(Base):
    """Restaurant catalog record with the source dataset ID preserved."""

    __tablename__ = "restaurants"
    __table_args__ = (
        CheckConstraint("lat >= -90 AND lat <= 90", name="latitude_range"),
        CheckConstraint("lng >= -180 AND lng <= 180", name="longitude_range"),
        CheckConstraint("rating >= 0 AND rating <= 5", name="rating_range"),
        CheckConstraint("price_band BETWEEN 1 AND 4", name="price_band_range"),
        Index("ix_restaurants_city_is_open", "city", "is_open"),
    )

    id: Mapped[str] = mapped_column(String(4), primary_key=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    city: Mapped[str] = mapped_column(String(80), nullable=False)
    cuisine: Mapped[str] = mapped_column(String(80), nullable=False)
    description: Mapped[str] = mapped_column(String(1000), nullable=False)
    lat: Mapped[Decimal] = mapped_column(Numeric(9, 6), nullable=False)
    lng: Mapped[Decimal] = mapped_column(Numeric(9, 6), nullable=False)
    rating: Mapped[Decimal] = mapped_column(Numeric(2, 1), nullable=False)
    open_hours: Mapped[str] = mapped_column(String(32), nullable=False)
    is_open: Mapped[bool] = mapped_column(Boolean, nullable=False)
    price_band: Mapped[int] = mapped_column(SmallInteger, nullable=False)

    dishes: Mapped[list[Dish]] = relationship(back_populates="restaurant")
    carts: Mapped[list[Cart]] = relationship(back_populates="restaurant")
    orders: Mapped[list[Order]] = relationship(back_populates="restaurant")


class Dish(Base):
    """Dish catalog record; spice level zero means unknown or unspecified."""

    __tablename__ = "dishes"
    __table_args__ = (
        CheckConstraint("veg_type IN ('veg', 'egg', 'nonveg')", name="veg_type_allowed"),
        CheckConstraint("spice_level BETWEEN 0 AND 5", name="spice_level_range"),
        CheckConstraint("price >= 0", name="price_nonnegative"),
        CheckConstraint("prep_minutes > 0", name="prep_minutes_positive"),
        CheckConstraint("rating >= 0 AND rating <= 5", name="rating_range"),
        Index("ix_dishes_restaurant_id", "restaurant_id"),
    )

    id: Mapped[str] = mapped_column(String(5), primary_key=True)
    restaurant_id: Mapped[str] = mapped_column(
        String(4), ForeignKey("restaurants.id", ondelete="RESTRICT"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    veg_type: Mapped[str] = mapped_column(String(12), nullable=False)
    jain_friendly: Mapped[bool] = mapped_column(Boolean, nullable=False)
    spice_level: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    allergens: Mapped[list[str]] = mapped_column(MutableList.as_mutable(JSON), nullable=False, default=list)
    price: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    prep_minutes: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    rating: Mapped[Decimal] = mapped_column(Numeric(2, 1), nullable=False)

    restaurant: Mapped[Restaurant] = relationship(back_populates="dishes")
    cart_items: Mapped[list[CartItem]] = relationship(back_populates="dish")
    order_items: Mapped[list[OrderItem]] = relationship(back_populates="dish")


class Cart(TimestampMixin, Base):
    """A versioned cart owned by one user and limited to one restaurant."""

    __tablename__ = "carts"
    __table_args__ = (
        UniqueConstraint("id", "user_id", name="uq_carts_id_user_id"),
        CheckConstraint("version >= 1", name="version_positive"),
        CheckConstraint("status IN ('active', 'checked_out', 'abandoned')", name="status_allowed"),
        Index("ix_carts_user_id_status", "user_id", "status"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    restaurant_id: Mapped[str | None] = mapped_column(
        String(4), ForeignKey("restaurants.id", ondelete="RESTRICT")
    )
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active", server_default="active")
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1, server_default="1")

    __mapper_args__ = {"version_id_col": version, "version_id_generator": False}

    user: Mapped[User] = relationship(back_populates="carts")
    restaurant: Mapped[Restaurant | None] = relationship(back_populates="carts")
    items: Mapped[list[CartItem]] = relationship(
        back_populates="cart", cascade="all, delete-orphan", passive_deletes=True
    )
    confirmations: Mapped[list[OrderConfirmation]] = relationship(
        back_populates="cart", foreign_keys=lambda: [OrderConfirmation.cart_id]
    )


class CartItem(Base):
    """One dish line in a cart with its observed unit price."""

    __tablename__ = "cart_items"
    __table_args__ = (
        UniqueConstraint("cart_id", "dish_id", name="uq_cart_items_cart_id_dish_id"),
        CheckConstraint("quantity > 0", name="quantity_positive"),
        CheckConstraint("unit_price >= 0", name="unit_price_nonnegative"),
        Index("ix_cart_items_dish_id", "dish_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    cart_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("carts.id", ondelete="CASCADE"), nullable=False
    )
    dish_id: Mapped[str] = mapped_column(
        String(5), ForeignKey("dishes.id", ondelete="RESTRICT"), nullable=False
    )
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_price: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)

    cart: Mapped[Cart] = relationship(back_populates="items")
    dish: Mapped[Dish] = relationship(back_populates="cart_items")

    @validates("quantity")
    def validate_quantity(self, _: str, value: int) -> int:
        if value <= 0:
            raise ValueError("quantity must be positive")
        return value

    @validates("unit_price")
    def validate_unit_price(self, _: str, value: Decimal | int | str) -> Decimal:
        return _nonnegative(value)


class Order(TimestampMixin, Base):
    """Persisted order record and monetary summary; no placement workflow here."""

    __tablename__ = "orders"
    __table_args__ = (
        CheckConstraint(
            "status IN ('PLACED', 'ACCEPTED', 'PREPARING', 'OUT_FOR_DELIVERY', 'DELIVERED', 'CANCELLED')",
            name="status_allowed",
        ),
        CheckConstraint("subtotal >= 0", name="subtotal_nonnegative"),
        CheckConstraint("delivery_fee >= 0", name="delivery_fee_nonnegative"),
        CheckConstraint("tax >= 0", name="tax_nonnegative"),
        CheckConstraint("total >= 0", name="total_nonnegative"),
        CheckConstraint("currency = 'INR'", name="currency_inr"),
        Index("ix_orders_user_id_created_at", "user_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    restaurant_id: Mapped[str] = mapped_column(
        String(4), ForeignKey("restaurants.id", ondelete="RESTRICT"), nullable=False
    )
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="PLACED", server_default="PLACED")
    delivery_address_snapshot: Mapped[dict[str, Any] | None] = mapped_column(MutableDict.as_mutable(JSON))
    subtotal: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False, default=Decimal("0.00"))
    delivery_fee: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False, default=Decimal("0.00"))
    tax: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False, default=Decimal("0.00"))
    total: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False, default=Decimal("0.00"))
    currency: Mapped[str] = mapped_column(String(3), nullable=False, default="INR", server_default="INR")

    user: Mapped[User] = relationship(back_populates="orders")
    restaurant: Mapped[Restaurant] = relationship(back_populates="orders")
    items: Mapped[list[OrderItem]] = relationship(back_populates="order")

    @validates("subtotal", "delivery_fee", "tax", "total")
    def validate_amount(self, _: str, value: Decimal | int | str) -> Decimal:
        return _nonnegative(value)


class OrderItem(Base):
    """Historical order line retaining dish ID, displayed name, and price."""

    __tablename__ = "order_items"
    __table_args__ = (
        CheckConstraint("quantity > 0", name="quantity_positive"),
        CheckConstraint("unit_price >= 0", name="unit_price_nonnegative"),
        Index("ix_order_items_order_id", "order_id"),
        Index("ix_order_items_dish_id", "dish_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    order_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("orders.id", ondelete="RESTRICT"), nullable=False
    )
    dish_id: Mapped[str] = mapped_column(
        String(5), ForeignKey("dishes.id", ondelete="RESTRICT"), nullable=False
    )
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_price: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    dish_name_snapshot: Mapped[str] = mapped_column(String(160), nullable=False)

    order: Mapped[Order] = relationship(back_populates="items")
    dish: Mapped[Dish] = relationship(back_populates="order_items")

    @validates("quantity")
    def validate_quantity(self, _: str, value: int) -> int:
        if value <= 0:
            raise ValueError("quantity must be positive")
        return value

    @validates("unit_price")
    def validate_unit_price(self, _: str, value: Decimal | int | str) -> Decimal:
        return _nonnegative(value)


class OrderConfirmation(Base):
    """Expiring, single-use confirmation bound to a user's versioned cart."""

    __tablename__ = "order_confirmations"
    __table_args__ = (
        ForeignKeyConstraint(
            ["cart_id", "user_id"], ["carts.id", "carts.user_id"], ondelete="RESTRICT",
            name="fk_order_confirmations_cart_user",
        ),
        CheckConstraint("cart_version_snapshot >= 1", name="cart_version_positive"),
        Index("ix_order_confirmations_expires_at", "expires_at"),
        Index("ix_order_confirmations_user_cart", "user_id", "cart_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    cart_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    cart_version_snapshot: Mapped[int] = mapped_column(Integer, nullable=False)
    cart_snapshot: Mapped[dict[str, Any]] = mapped_column(MutableDict.as_mutable(JSON), nullable=False)
    cart_snapshot_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    consumed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    user: Mapped[User] = relationship(back_populates="confirmations", foreign_keys=[user_id])
    cart: Mapped[Cart] = relationship(
        back_populates="confirmations", foreign_keys=[cart_id]
    )


@event.listens_for(Session, "before_flush")
def _track_cart_content_changes(session: Session, *_: object) -> None:
    """Increment cart versions and prevent cross-restaurant cart lines."""
    changed_carts: dict[int, Cart] = {}
    touched_items = [*session.new, *session.dirty, *session.deleted]
    for item in touched_items:
        if not isinstance(item, CartItem):
            continue
        if item in session.dirty and not session.is_modified(item, include_collections=False):
            continue
        cart = item.cart
        if cart is None and item.cart_id is not None:
            cart = session.get(Cart, item.cart_id)
        if cart is None:
            continue
        if item not in session.deleted:
            dish = item.dish
            if dish is None and item.dish_id is not None:
                dish = session.get(Dish, item.dish_id)
            if dish is not None:
                if cart.restaurant_id is None:
                    cart.restaurant_id = dish.restaurant_id
                elif cart.restaurant_id != dish.restaurant_id:
                    raise ValueError("all cart items must belong to the cart restaurant")
        changed_carts[id(cart)] = cart

    for cart in changed_carts.values():
        cart.version = (cart.version or 1) + 1


@event.listens_for(Session, "before_flush")
def _ensure_order_items_match_restaurant(session: Session, *_: object) -> None:
    """Keep order lines within their order's restaurant."""
    for item in [*session.new, *session.dirty]:
        if not isinstance(item, OrderItem):
            continue
        order = item.order or (session.get(Order, item.order_id) if item.order_id else None)
        dish = item.dish or (session.get(Dish, item.dish_id) if item.dish_id else None)
        order_restaurant_id = (
            order.restaurant_id
            if order is not None and order.restaurant_id is not None
            else (order.restaurant.id if order is not None and order.restaurant is not None else None)
        )
        if order_restaurant_id is not None and dish is not None and order_restaurant_id != dish.restaurant_id:
            raise ValueError("all order items must belong to the order restaurant")
