"""Order preview and backend-issued cart confirmation endpoint."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, selectinload

from backend.app.auth import get_auth_settings, get_current_user
from backend.app.config import Settings
from backend.app.database import get_db
from backend.app.models import Cart, CartItem, ConversationSession, Order, OrderConfirmation, OrderItem, User
from backend.app.routers.cart import _profile_for_user, _validate_cart
from backend.app.schemas import (
    OrderPreviewItem,
    OrderPreviewRequest,
    OrderPreviewResponse,
    OrderPlacementRequest,
    OrderPlacementResponse,
    OrderPlacementStatusResponse,
    OrderTrackingResponse,
)
from backend.app.services.order_confirmations import (
    cart_snapshot_hash,
    consume_confirmation,
    issue_confirmation,
)
from backend.app.services.order_simulator import advance_order_once, order_eta_minutes
from backend.app.services.commerce_execution_authorization import (
    CartExecutionGrantDenied,
    authorize_cart_mutation_in_transaction,
    verify_cart_execution_grant,
)

router = APIRouter(prefix="/api/orders", tags=["orders"])
HIGH_VALUE_THRESHOLD = Decimal("2000.00")
CONFIRMATION_TTL = timedelta(minutes=5)


def _owned_active_cart(db: Session, user_id: UUID, *, lock: bool = False) -> Cart | None:
    statement = (
        select(Cart)
        .where(Cart.user_id == user_id, Cart.status == "active")
        .options(
            selectinload(Cart.items).selectinload(CartItem.dish),
            selectinload(Cart.restaurant),
        )
        .order_by(Cart.created_at.desc(), Cart.id.desc())
        .limit(1)
    )
    if lock:
        statement = statement.with_for_update()
    return db.scalar(statement)


def _cart_subtotal(cart: Cart) -> Decimal:
    return sum(
        (item.unit_price * item.quantity for item in cart.items),
        start=Decimal("0.00"),
    )


def _cart_snapshot(
    cart: Cart,
    subtotal: Decimal,
    delivery_latitude: Decimal,
    delivery_longitude: Decimal,
) -> dict[str, object]:
    assert cart.restaurant is not None
    return {
        "restaurant_id": cart.restaurant.id,
        "restaurant_name": cart.restaurant.name,
        "items": [
            {
                "dish_id": item.dish.id,
                "dish_name": item.dish.name,
                "quantity": item.quantity,
                "unit_price": str(item.unit_price),
                "line_total": str(item.unit_price * item.quantity),
            }
            for item in cart.items
        ],
        "subtotal": str(subtotal),
        "currency": "INR",
        "delivery_latitude": str(delivery_latitude),
        "delivery_longitude": str(delivery_longitude),
    }


def _invalid_confirmation() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={
            "code": "invalid_confirmation",
            "message": "Confirmation is invalid, expired, already used, or no longer matches the cart",
        },
    )


def _owned_order_query(order_id: UUID, user_id: UUID):
    return (
        select(Order)
        .where(Order.id == order_id, Order.user_id == user_id)
        .options(
            selectinload(Order.items).selectinload(OrderItem.dish),
            selectinload(Order.restaurant),
        )
    )


def _owned_order_query_by_confirmation(confirmation_id: UUID, user_id: UUID):
    return (
        select(Order)
        .where(Order.confirmation_id == confirmation_id, Order.user_id == user_id)
        .options(
            selectinload(Order.items).selectinload(OrderItem.dish),
            selectinload(Order.restaurant),
        )
    )


def _order_response(order: Order) -> OrderTrackingResponse:
    return OrderTrackingResponse(
        id=order.id,
        status=order.status,
        restaurant=order.restaurant,
        items=order.items,
        subtotal=order.subtotal,
        delivery_fee=order.delivery_fee,
        tax=order.tax,
        total=order.total,
        currency=order.currency,
        created_at=order.created_at,
        updated_at=order.updated_at,
        eta_minutes=order_eta_minutes(order),
    )


@router.get("/{order_id}", response_model=OrderTrackingResponse)
def get_order(
    order_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_auth_settings),
    execution_grant: str | None = Header(default=None, alias="X-Twiggy-Execution-Grant"),
) -> OrderTrackingResponse:
    """Advance at most one simulator step for an owned order under its active fence."""
    try:
        claims = verify_cart_execution_grant(
            execution_grant, user_id=current_user.id, settings=settings, required=True
        )
    except CartExecutionGrantDenied:
        db.rollback()
        raise HTTPException(status_code=403, detail="Execution authorization is invalid or unavailable") from None
    assert claims is not None
    # Authentication has opened a read transaction; end it before the short,
    # grant-authorized order transition transaction begins.
    db.rollback()
    try:
        with db.begin():
            authorize_cart_mutation_in_transaction(db, user_id=current_user.id, claims=claims)
            order = db.scalar(_owned_order_query(order_id, current_user.id).with_for_update())
            if order is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Order not found")
            advance_order_once(order)
    except CartExecutionGrantDenied:
        db.rollback()
        raise HTTPException(status_code=403, detail="Execution authorization is invalid or unavailable") from None
    return _order_response(order)


@router.get(
    "/sessions/{session_id}/placement-status",
    response_model=OrderPlacementStatusResponse,
)
def get_chat_placement_status(
    session_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> OrderPlacementStatusResponse:
    """Recover a chat placement outcome without exposing its confirmation secret."""
    conversation = db.scalar(
        select(ConversationSession).where(
            ConversationSession.id == session_id,
            ConversationSession.user_id == current_user.id,
        )
    )
    if conversation is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")
    confirmation_id = conversation.pending_order_confirmation_id
    if confirmation_id is None:
        return OrderPlacementStatusResponse(status="NO_PENDING_CONFIRMATION")
    confirmation = db.scalar(
        select(OrderConfirmation).where(
            OrderConfirmation.id == confirmation_id,
            OrderConfirmation.user_id == current_user.id,
        )
    )
    if confirmation is None:
        return OrderPlacementStatusResponse(status="UNAVAILABLE")
    order = db.scalar(_owned_order_query_by_confirmation(confirmation_id, current_user.id))
    if order is not None:
        return OrderPlacementStatusResponse(
            status="PLACED",
            order=OrderPlacementResponse(
                id=order.id,
                status=order.status,
                restaurant=order.restaurant,
                items=order.items,
                subtotal=order.subtotal,
                total=order.total,
                currency=order.currency,
                created_at=order.created_at,
                eta_minutes=order_eta_minutes(order),
            ),
        )
    if confirmation.consumed_at is not None:
        return OrderPlacementStatusResponse(status="UNAVAILABLE")
    expiry = confirmation.expires_at
    if expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=UTC)
    state = "AWAITING_CONFIRMATION" if expiry > datetime.now(UTC) else "EXPIRED"
    return OrderPlacementStatusResponse(status=state)


@router.post("/{order_id}/cancel", response_model=OrderTrackingResponse)
def cancel_order(
    order_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_auth_settings),
    execution_grant: str | None = Header(default=None, alias="X-Twiggy-Execution-Grant"),
) -> OrderTrackingResponse:
    """Cancel an eligible owned order within the current active execution fence."""
    try:
        claims = verify_cart_execution_grant(
            execution_grant, user_id=current_user.id, settings=settings, required=True
        )
    except CartExecutionGrantDenied:
        db.rollback()
        raise HTTPException(status_code=403, detail="Execution authorization is invalid or unavailable") from None
    assert claims is not None
    db.rollback()
    try:
        with db.begin():
            authorize_cart_mutation_in_transaction(db, user_id=current_user.id, claims=claims)
            order = db.scalar(_owned_order_query(order_id, current_user.id).with_for_update())
            if order is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Order not found")
            if order.status != "PLACED":
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail={
                        "code": "order_cannot_be_cancelled",
                        "message": "Orders can only be cancelled while status is PLACED",
                        "current_status": order.status,
                    },
                )
            order.status = "CANCELLED"
    except CartExecutionGrantDenied:
        db.rollback()
        raise HTTPException(status_code=403, detail="Execution authorization is invalid or unavailable") from None
    return _order_response(order)


@router.post("", response_model=OrderPlacementResponse, status_code=status.HTTP_201_CREATED)
def place_order(
    request: OrderPlacementRequest,
    http_response: Response,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_auth_settings),
    execution_grant: str | None = Header(default=None, alias="X-Twiggy-Execution-Grant"),
) -> OrderPlacementResponse:
    """Atomically fence, consume a preview, persist one order, and check out its cart."""
    user_id = current_user.id
    try:
        claims = verify_cart_execution_grant(
            execution_grant, user_id=user_id, settings=settings, required=True
        )
    except CartExecutionGrantDenied:
        db.rollback()
        raise HTTPException(
            status_code=403,
            detail="Execution authorization is invalid, expired, or unavailable",
        ) from None
    assert claims is not None
    # get_current_user has already run a read query in this session. End that
    # transaction so the placement transaction below owns all writes atomically.
    db.rollback()

    try:
        with db.begin():
            authorize_cart_mutation_in_transaction(db, user_id=user_id, claims=claims)
            confirmation = db.scalar(
                select(OrderConfirmation)
                .where(
                    OrderConfirmation.id == request.confirmation_id,
                    OrderConfirmation.user_id == user_id,
                )
                .with_for_update()
            )
            if confirmation is None:
                raise _invalid_confirmation()

            # A placement retry for the same single-use confirmation is a
            # read of the already-created order, never a second mutation.
            existing_order = db.scalar(
                _owned_order_query_by_confirmation(request.confirmation_id, user_id)
            )
            if existing_order is not None:
                http_response.status_code = status.HTTP_200_OK
                response_model = OrderPlacementResponse(
                    id=existing_order.id,
                    status=existing_order.status,
                    restaurant=existing_order.restaurant,
                    items=existing_order.items,
                    subtotal=existing_order.subtotal,
                    total=existing_order.total,
                    currency=existing_order.currency,
                    created_at=existing_order.created_at,
                    eta_minutes=order_eta_minutes(existing_order),
                )
                return response_model

            cart = _owned_active_cart(db, user_id, lock=True)
            if cart is None or not cart.items or cart.restaurant is None:
                raise _invalid_confirmation()

            profile = _profile_for_user(db, user_id)
            _validate_cart(cart, profile)
            subtotal = _cart_subtotal(cart)
            if confirmation.cart_id != cart.id:
                raise _invalid_confirmation()
            try:
                delivery_latitude = Decimal(str(confirmation.cart_snapshot["delivery_latitude"]))
                delivery_longitude = Decimal(str(confirmation.cart_snapshot["delivery_longitude"]))
                if (
                    not delivery_latitude.is_finite()
                    or not delivery_longitude.is_finite()
                    or not Decimal("-90") <= delivery_latitude <= Decimal("90")
                    or not Decimal("-180") <= delivery_longitude <= Decimal("180")
                ):
                    raise ValueError("invalid coordinates")
            except (KeyError, TypeError, ValueError, ArithmeticError):
                raise _invalid_confirmation()

            snapshot = _cart_snapshot(
                cart, subtotal, delivery_latitude, delivery_longitude
            )
            if not consume_confirmation(
                db,
                confirmation_id=request.confirmation_id,
                user_id=user_id,
                cart_id=cart.id,
                current_cart_version=cart.version,
                current_snapshot_hash=cart_snapshot_hash(snapshot),
            ):
                raise _invalid_confirmation()

            order = Order(
                user_id=user_id,
                restaurant_id=cart.restaurant_id,
                confirmation_id=confirmation.id,
                status="PLACED",
                delivery_address_snapshot={
                    "latitude": str(delivery_latitude),
                    "longitude": str(delivery_longitude),
                    "preparation_minutes": max(
                        item.dish.prep_minutes for item in cart.items
                    ),
                },
                subtotal=subtotal,
                delivery_fee=Decimal("0.00"),
                tax=Decimal("0.00"),
                total=subtotal,
                currency="INR",
            )
            order.items = [
                OrderItem(
                    dish_id=item.dish_id,
                    quantity=item.quantity,
                    unit_price=item.unit_price,
                    dish_name_snapshot=item.dish.name,
                )
                for item in cart.items
            ]
            db.add(order)
            cart.status = "checked_out"
            # Advance the version so an edit that read the active cart earlier
            # cannot commit against the cart after it has been checked out.
            cart.version += 1
            db.flush()

            response = OrderPlacementResponse(
                id=order.id,
                status=order.status,
                restaurant=cart.restaurant,
                items=order.items,
                subtotal=order.subtotal,
                total=order.total,
                currency=order.currency,
                created_at=order.created_at,
                eta_minutes=order_eta_minutes(order),
            )
    except CartExecutionGrantDenied:
        db.rollback()
        raise HTTPException(
            status_code=403,
            detail="Execution authorization is invalid, expired, or unavailable",
        ) from None
    except OperationalError:
        db.rollback()
        raise HTTPException(
            status_code=503,
            detail="Order placement is temporarily unavailable",
        ) from None
    except HTTPException:
        raise

    return response


@router.post("/preview", response_model=OrderPreviewResponse)
def preview_order(
    request: OrderPreviewRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> OrderPreviewResponse:
    """Revalidate and snapshot the user's cart without placing an order."""
    cart = _owned_active_cart(db, current_user.id)
    if cart is None or not cart.items:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "code": "empty_cart",
                "message": "Add at least one dish before previewing an order",
            },
        )

    profile = _profile_for_user(db, current_user.id)
    _validate_cart(cart, profile)
    if cart.restaurant is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "cart_restaurant_missing", "message": "Cart restaurant is unavailable"},
        )

    subtotal = _cart_subtotal(cart)
    high_value = subtotal > HIGH_VALUE_THRESHOLD
    response = OrderPreviewResponse(
        restaurant=cart.restaurant,
        items=[
            OrderPreviewItem(
                dish_id=item.dish.id,
                dish_name=item.dish.name,
                quantity=item.quantity,
                unit_price=item.unit_price,
                line_total=item.unit_price * item.quantity,
            )
            for item in cart.items
        ],
        subtotal=subtotal,
        requires_explicit_confirmation=high_value,
        delivery_latitude=request.delivery_latitude,
        delivery_longitude=request.delivery_longitude,
    )

    if high_value and not request.high_value_confirmed:
        return response

    snapshot = _cart_snapshot(
        cart,
        subtotal,
        request.delivery_latitude,
        request.delivery_longitude,
    )
    now = datetime.now(UTC)
    confirmation = issue_confirmation(
        db,
        user_id=current_user.id,
        cart=cart,
        cart_snapshot=snapshot,
        expires_at=now + CONFIRMATION_TTL,
        now=now,
    )
    db.commit()
    response.confirmation_id = confirmation.id
    response.confirmation_expires_at = confirmation.expires_at
    return response
