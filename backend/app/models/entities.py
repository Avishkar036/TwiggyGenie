"""Database entities for users, catalog, carts, and order snapshots."""

import re
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal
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
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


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


def _bounded_decimal(value: Decimal | int | str, lower: Decimal, upper: Decimal) -> Decimal:
    amount = Decimal(str(value))
    if not amount.is_finite() or not lower <= amount <= upper:
        raise ValueError("coordinate is outside its valid range")
    return amount


class ToolActivitySnapshot(BaseModel):
    """Small allowlisted projection of verified tool executions for the UI."""

    model_config = ConfigDict(extra="forbid", strict=True)

    tool_name: Literal[
        "search_restaurants", "get_menu", "add_to_cart", "view_cart", "preview_order",
        "place_order", "track_order", "cancel_order",
    ]
    state: Literal["succeeded", "failed", "uncertain"]


class CompletedChatResponseSnapshot(BaseModel):
    """Minimal, explicitly allowlisted response data safe for a completed turn."""

    model_config = ConfigDict(extra="forbid", strict=True)

    session_id: UUID
    assistant_message: str = Field(min_length=1, max_length=20_000)
    conversation_stage: Literal["gathering", "clarification", "tool_use", "responding"] | None = None
    pending_clarification_question: str | None = Field(default=None, max_length=20_000)
    missing_required_information: list[str] = Field(default_factory=list, max_length=20)
    tool_events: list[ToolActivitySnapshot] = Field(default_factory=list, max_length=12)

    @field_validator("session_id", mode="before")
    @classmethod
    def parse_session_id(cls, value: Any) -> UUID:
        if isinstance(value, UUID):
            return value
        if isinstance(value, str):
            return UUID(value)
        raise ValueError("session_id must be a UUID")

    @field_validator("assistant_message", "pending_clarification_question")
    @classmethod
    def validate_text(cls, value: str | None) -> str | None:
        if value is not None and (
            not value.strip()
            or re.search(
                r"(?i)(?:\bbearer\s+\S+|\beyJ[\w-]*\.[\w-]*\.[\w-]*\b|https?://\S+|"
                r"[\"']?(?:authorization|mcp_?url|access_?token|api_?key|groq_?api_?key|"
                r"trusted_[\w-]*|user_?id|cart_?id|confirmation_?id)[\"']?\s*[:=])",
                value,
            )
        ):
            raise ValueError("response text is invalid")
        return value

    @field_validator("missing_required_information")
    @classmethod
    def validate_missing_fields(cls, values: list[str]) -> list[str]:
        if any(not isinstance(value, str) or not value or len(value) > 80 for value in values):
            raise ValueError("missing information entries are invalid")
        return values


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
    conversation_sessions: Mapped[list[ConversationSession]] = relationship(
        back_populates="user", cascade="all, delete-orphan", passive_deletes=True
    )
    conversation_turns: Mapped[list[ConversationTurn]] = relationship(
        back_populates="user", cascade="all, delete-orphan", passive_deletes=True
    )


class DemoAuthRateLimit(Base):
    """Durable fixed-window failed-login counters shared by API workers."""

    __tablename__ = "demo_auth_rate_limits"
    __table_args__ = (
        CheckConstraint("failed_attempts >= 0", name="failed_attempts_nonnegative"),
    )

    bucket_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    window_started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    failed_attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")


class DietaryProfile(TimestampMixin, Base):
    """A user's dietary preferences and allergen exclusions."""

    __tablename__ = "dietary_profiles"
    __table_args__ = (
        CheckConstraint("diet IN ('veg', 'jain', 'eggetarian', 'nonveg')", name="diet_allowed"),
        CheckConstraint("budget IS NULL OR budget >= 0", name="budget_nonnegative"),
        CheckConstraint(
            "(delivery_latitude IS NULL AND delivery_longitude IS NULL) OR "
            "(delivery_latitude IS NOT NULL AND delivery_longitude IS NOT NULL)",
            name="delivery_location_pair",
        ),
        CheckConstraint(
            "delivery_latitude IS NULL OR delivery_latitude BETWEEN -90 AND 90",
            name="delivery_latitude_range",
        ),
        CheckConstraint(
            "delivery_longitude IS NULL OR delivery_longitude BETWEEN -180 AND 180",
            name="delivery_longitude_range",
        ),
    )

    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    diet: Mapped[str] = mapped_column(String(20), nullable=False)
    allergens: Mapped[list[str]] = mapped_column(MutableList.as_mutable(JSON), nullable=False, default=list)
    city: Mapped[str | None] = mapped_column(String(80))
    budget: Mapped[Decimal | None] = mapped_column(Numeric(10, 2))
    delivery_latitude: Mapped[Decimal | None] = mapped_column(Numeric(9, 6))
    delivery_longitude: Mapped[Decimal | None] = mapped_column(Numeric(9, 6))
    user: Mapped[User] = relationship(back_populates="dietary_profile")

    @validates("budget")
    def validate_budget(self, _: str, value: Decimal | int | str | None) -> Decimal | None:
        return None if value is None else _nonnegative(value)

    @validates("delivery_latitude")
    def validate_delivery_latitude(self, _: str, value: Decimal | int | str | None) -> Decimal | None:
        return None if value is None else _bounded_decimal(value, Decimal("-90"), Decimal("90"))

    @validates("delivery_longitude")
    def validate_delivery_longitude(self, _: str, value: Decimal | int | str | None) -> Decimal | None:
        return None if value is None else _bounded_decimal(value, Decimal("-180"), Decimal("180"))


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
        UniqueConstraint("confirmation_id", name="uq_orders_confirmation_id"),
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
    confirmation_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("order_confirmations.id", ondelete="RESTRICT")
    )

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


class ConversationSession(TimestampMixin, Base):
    """Server-owned conversation state, separate from request credentials."""

    __tablename__ = "conversation_sessions"
    __table_args__ = (
        CheckConstraint("version >= 1", name="version_positive"),
        CheckConstraint("execution_generation >= 0", name="execution_generation_nonnegative"),
        UniqueConstraint(
            "pending_order_confirmation_id",
            name="uq_conversation_sessions_pending_order_confirmation_id",
        ),
        # Required as the referenced key for ConversationTurn's owner/session FK.
        Index("uq_conversation_sessions_id_user_id", "id", "user_id", unique=True),
        Index("ix_conversation_sessions_user_updated_at", "user_id", "updated_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    conversation_state: Mapped[dict[str, Any]] = mapped_column(
        MutableDict.as_mutable(JSON), nullable=False
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1, server_default="1")
    execution_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    pending_order_confirmation_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("order_confirmations.id", ondelete="SET NULL")
    )
    pending_order_high_value_ack: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="false"
    )

    user: Mapped[User] = relationship(back_populates="conversation_sessions")
    turns: Mapped[list[ConversationTurn]] = relationship(
        back_populates="session",
        foreign_keys=lambda: [ConversationTurn.session_id],
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class ConversationTurn(TimestampMixin, Base):
    """Owner-scoped chat turn ledger with durable execution-start evidence."""

    __tablename__ = "conversation_turns"
    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "user_id"],
            ["conversation_sessions.id", "conversation_sessions.user_id"],
            ondelete="CASCADE",
            name="fk_conversation_turns_session_owner",
        ),
        UniqueConstraint("user_id", "idempotency_key", name="idempotency_key_per_user"),
        CheckConstraint(
            "status IN ('IN_PROGRESS', 'COMPLETED', 'UNCERTAIN', 'RECONCILED')",
            name="status_allowed",
        ),
        CheckConstraint(
            "length(request_fingerprint) = 64",
            name="request_fingerprint_sha256_length",
        ),
        CheckConstraint(
            "(status = 'COMPLETED' AND completed_response IS NOT NULL AND session_id IS NOT NULL) OR "
            "(status IN ('IN_PROGRESS', 'UNCERTAIN', 'RECONCILED') AND completed_response IS NULL)",
            name="status_response_consistency",
        ),
        Index("ix_conversation_turns_user_created_at", "user_id", "created_at"),
        Index("ix_conversation_turns_session_created_at", "session_id", "created_at"),
        # The claim table references a turn together with its session and owner.
        Index(
            "uq_conversation_turns_id_session_user",
            "id",
            "session_id",
            "user_id",
            unique=True,
        ),
        # Execution fences need an owner-bound turn key, including new-session
        # turns whose session_id is still NULL when execution is authorized.
        Index("uq_conversation_turns_id_user_id", "id", "user_id", unique=True),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    idempotency_key: Mapped[str] = mapped_column(String(36), nullable=False)
    session_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    request_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="IN_PROGRESS", server_default="IN_PROGRESS"
    )
    execution_started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    completed_response: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True))

    user: Mapped[User] = relationship(back_populates="conversation_turns", foreign_keys=[user_id])
    session: Mapped[ConversationSession | None] = relationship(
        back_populates="turns", foreign_keys=[session_id]
    )

    @validates("idempotency_key")
    def canonicalize_idempotency_key(self, _: str, value: UUID | str) -> str:
        try:
            parsed = value if isinstance(value, UUID) else UUID(value) if isinstance(value, str) else None
        except (ValueError, TypeError, AttributeError):
            parsed = None
        if parsed is None:
            raise ValueError("idempotency_key must be a UUID")
        return str(parsed)

    @validates("request_fingerprint")
    def validate_request_fingerprint(self, _: str, value: str) -> str:
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError("request_fingerprint must be a lowercase SHA-256 digest")
        return value

    @validates("status")
    def validate_status(self, _: str, value: str) -> str:
        if value not in {"IN_PROGRESS", "COMPLETED", "UNCERTAIN", "RECONCILED"}:
            raise ValueError("conversation turn status is invalid")
        return value

    @validates("completed_response")
    def validate_completed_response(
        self, _: str, value: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if value is None:
            return None
        try:
            return CompletedChatResponseSnapshot.model_validate(value).model_dump(mode="json")
        except (ValidationError, TypeError, ValueError):
            raise ValueError("completed_response is invalid") from None


class ConversationTurnReconciliationAudit(Base):
    """Immutable audit record for an explicit operator reconciliation."""

    __tablename__ = "conversation_turn_reconciliation_audits"
    __table_args__ = (
        ForeignKeyConstraint(
            ["turn_id"], ["conversation_turns.id"], ondelete="RESTRICT",
            name="fk_conversation_turn_reconciliation_audits_turn",
        ),
        UniqueConstraint("turn_id", name="uq_conversation_turn_reconciliation_audits_turn_id"),
        CheckConstraint(
            "prior_status IN ('IN_PROGRESS', 'UNCERTAIN')",
            name="prior_status_allowed",
        ),
        CheckConstraint("length(operator_id) BETWEEN 1 AND 128", name="operator_id_length"),
        CheckConstraint("length(reason_code) BETWEEN 1 AND 64", name="reason_code_length"),
        CheckConstraint("length(evidence_reference) BETWEEN 1 AND 128", name="evidence_reference_length"),
        Index(
            "ix_conversation_turn_reconciliation_audits_operator_time",
            "operator_id", "reconciled_at",
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    turn_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    operator_id: Mapped[str] = mapped_column(String(128), nullable=False)
    reconciled_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    reason_code: Mapped[str] = mapped_column(String(64), nullable=False)
    evidence_reference: Mapped[str] = mapped_column(String(128), nullable=False)
    prior_status: Mapped[str] = mapped_column(String(20), nullable=False)

    @validates("operator_id")
    def validate_operator_id(self, _: str, value: str) -> str:
        if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._@-]{0,127}", value) is None:
            raise ValueError("operator_id is invalid")
        return value

    @validates("reason_code")
    def validate_reason_code(self, _: str, value: str) -> str:
        if not isinstance(value, str) or re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", value) is None:
            raise ValueError("reason_code is invalid")
        return value

    @validates("evidence_reference")
    def validate_evidence_reference(self, _: str, value: str) -> str:
        if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value) is None:
            raise ValueError("evidence_reference is invalid")
        return value

    @validates("prior_status")
    def validate_prior_status(self, _: str, value: str) -> str:
        if not isinstance(value, str) or value not in {"IN_PROGRESS", "UNCERTAIN"}:
            raise ValueError("prior_status is invalid")
        return value

    @validates("reconciled_at")
    def validate_reconciled_at(self, _: str, value: datetime) -> datetime:
        if (
            not isinstance(value, datetime)
            or value.tzinfo is None
            or value.utcoffset() is None
            or value.utcoffset().total_seconds() != 0
        ):
            raise ValueError("reconciled_at must be a timezone-aware UTC timestamp")
        return value


class ConversationSessionTurnClaim(Base):
    """Durable one-at-a-time claim for a session's active chat turn.

    The composite foreign keys ensure that the turn and session have the same
    authenticated owner and that the turn belongs to the claimed session.
    A primary key on session_id makes concurrent claims mutually exclusive.
    """

    __tablename__ = "conversation_session_turn_claims"
    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "user_id"],
            ["conversation_sessions.id", "conversation_sessions.user_id"],
            ondelete="CASCADE",
            name="fk_conversation_session_turn_claims_session_owner",
        ),
        ForeignKeyConstraint(
            ["active_turn_id", "session_id", "user_id"],
            ["conversation_turns.id", "conversation_turns.session_id", "conversation_turns.user_id"],
            ondelete="CASCADE",
            name="fk_conversation_session_turn_claims_turn_owner_session",
        ),
        UniqueConstraint("active_turn_id", name="uq_conversation_session_turn_claims_active_turn_id"),
    )

    session_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    user_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    active_turn_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ConversationExecutionFence(TimestampMixin, Base):
    """Durable per-turn execution identity and revocation state.

    Session generations are allocated monotonically by the owning session. A
    new-session turn has no session claim or generation domain yet, so its
    generation is scoped to its unique turn ID. The opaque execution ID plus
    owner/turn/scope tuple prevents those turn-scoped values from being confused.
    """

    __tablename__ = "conversation_execution_fences"
    __table_args__ = (
        ForeignKeyConstraint(
            ["turn_id", "user_id"],
            ["conversation_turns.id", "conversation_turns.user_id"],
            ondelete="RESTRICT",
            name="fk_conversation_execution_fences_turn_owner",
        ),
        ForeignKeyConstraint(
            ["session_id", "user_id"],
            ["conversation_sessions.id", "conversation_sessions.user_id"],
            ondelete="RESTRICT",
            name="fk_conversation_execution_fences_session_owner",
        ),
        ForeignKeyConstraint(
            ["turn_id", "session_id", "user_id"],
            ["conversation_turns.id", "conversation_turns.session_id", "conversation_turns.user_id"],
            ondelete="RESTRICT",
            name="fk_conversation_execution_fences_turn_session_owner",
        ),
        UniqueConstraint("turn_id", name="uq_conversation_execution_fences_turn_id"),
        UniqueConstraint(
            "generation_scope_kind",
            "generation_scope_id",
            "generation",
            name="uq_conversation_execution_fences_scope_generation",
        ),
        CheckConstraint("generation > 0", name="generation_positive"),
        CheckConstraint(
            "generation_scope_kind IN ('SESSION', 'TURN')",
            name="generation_scope_kind_allowed",
        ),
        CheckConstraint(
            "state IN ('ACTIVE', 'REVOKED', 'FINISHED')", name="state_allowed"
        ),
        CheckConstraint(
            "(generation_scope_kind = 'SESSION' AND session_id IS NOT NULL "
            "AND generation_scope_id = session_id) OR "
            "(generation_scope_kind = 'TURN' AND session_id IS NULL "
            "AND generation_scope_id = turn_id)",
            name="generation_scope_matches_association",
        ),
        Index("ix_conversation_execution_fences_owner_state", "user_id", "state"),
        Index("ix_conversation_execution_fences_session_generation", "session_id", "generation"),
    )

    execution_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    turn_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    user_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    session_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    generation_scope_kind: Mapped[str] = mapped_column(String(10), nullable=False)
    generation_scope_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    generation: Mapped[int] = mapped_column(Integer, nullable=False)
    state: Mapped[str] = mapped_column(
        String(10), nullable=False, default="ACTIVE", server_default="ACTIVE"
    )

    @validates("state")
    def validate_state(self, _: str, value: str) -> str:
        if value not in {"ACTIVE", "REVOKED", "FINISHED"}:
            raise ValueError("execution fence state is invalid")
        return value

    @validates("generation")
    def validate_generation(self, _: str, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("execution fence generation must be positive")
        return value


@event.listens_for(Session, "before_flush")
def _validate_conversation_turn_consistency(session: Session, *_: object) -> None:
    """Ensure the response snapshot refers to the turn's session column."""
    for turn in (*session.new, *session.dirty):
        if not isinstance(turn, ConversationTurn) or turn.status != "COMPLETED":
            continue
        if turn.session_id is None or turn.completed_response is None:
            raise ValueError("completed turns require a session and response")
        try:
            response = CompletedChatResponseSnapshot.model_validate(turn.completed_response)
        except (ValidationError, TypeError, ValueError):
            raise ValueError("completed_response is invalid") from None
        if response.session_id != turn.session_id:
            raise ValueError("completed response session does not match turn session")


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
