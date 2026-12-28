"""Authenticated active-cart management endpoints."""

from decimal import Decimal
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, status
from sqlalchemy import func, select, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload
from sqlalchemy.orm.exc import StaleDataError

from backend.app.auth import get_auth_settings, get_current_user
from backend.app.config import Settings
from backend.app.database import get_db
from backend.app.models import Cart, CartItem, DietaryProfile, Dish, User
from backend.app.services.commerce_execution_authorization import (
    CartExecutionGrantDenied,
    authorize_cart_mutation_in_transaction,
    verify_cart_execution_grant,
)
from backend.app.schemas import (
    CartAddItemRequest,
    CartQuantityUpdateRequest,
    CartResponse,
    CartValidationWarning,
    LiveCartPanelResponse,
)

router = APIRouter(prefix="/api/cart", tags=["cart"])


def _lock_user(db: Session, user_id: UUID) -> None:
    """Serialize cart creation and writes on PostgreSQL and SQLite."""
    if db.get_bind().dialect.name == "sqlite":
        # SQLite ignores SELECT FOR UPDATE. A conditional no-op UPDATE obtains
        # its single-writer reservation before a cart existence check.
        locked = db.execute(
            update(User)
            .where(User.id == user_id)
            .values(updated_at=User.updated_at)
        )
        if locked.rowcount != 1:
            raise HTTPException(status_code=401, detail="Authentication required")
        return
    db.scalar(select(User.id).where(User.id == user_id).with_for_update())


def _verified_cart_grant(
    execution_grant: str | None,
    *,
    required: bool,
    db: Session,
    user: User,
    settings: Settings,
):
    try:
        claims = verify_cart_execution_grant(
            execution_grant,
            user_id=user.id,
            settings=settings,
            required=required,
        )
        if claims is not None:
            authorize_cart_mutation_in_transaction(
                db, user_id=user.id, claims=claims
            )
        return claims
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
            detail="Cart authorization is temporarily unavailable",
        ) from None


def _active_cart(db: Session, user_id: UUID) -> Cart | None:
    statement = (
        select(Cart)
        .where(Cart.user_id == user_id, Cart.status == "active")
        .options(selectinload(Cart.items).selectinload(CartItem.dish))
        .order_by(Cart.created_at.desc(), Cart.id.desc())
        .limit(1)
    )
    return db.scalar(statement)


def _profile_for_user(db: Session, user_id: UUID) -> DietaryProfile:
    profile = db.get(DietaryProfile, user_id)
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "dietary_profile_missing",
                "message": "A dietary profile is required to validate this cart",
            },
        )
    return profile


def _dietary_violations(dish: Dish, profile: DietaryProfile) -> list[dict[str, str]]:
    allowed_types = {
        "veg": {"veg"},
        "eggetarian": {"veg", "egg"},
        "nonveg": {"veg", "egg", "nonveg"},
        # Jain preference is governed by the catalog's Jain-friendly flag.
        "jain": {"veg", "egg", "nonveg"},
    }
    reasons: list[dict[str, str]] = []
    if profile.diet == "jain":
        if not dish.jain_friendly:
            reasons.append({"code": "not_jain_friendly", "message": "Dish is not marked Jain-friendly"})
    elif dish.veg_type not in allowed_types[profile.diet]:
        reasons.append(
            {
                "code": "diet_mismatch",
                "message": f"{profile.diet} profile does not allow {dish.veg_type} dishes",
            }
        )

    restricted = {allergen.strip().casefold() for allergen in profile.allergens}
    present = {allergen.strip().casefold() for allergen in dish.allergens}
    for allergen in sorted(restricted & present):
        reasons.append(
            {"code": "allergen", "message": f"Dish contains restricted allergen: {allergen}"}
        )
    return reasons


def _validate_cart(cart: Cart, profile: DietaryProfile) -> None:
    incompatible = []
    for item in cart.items:
        dish = item.dish
        reasons = _dietary_violations(dish, profile)
        if reasons:
            incompatible.append(
                {"dish_id": dish.id, "dish_name": dish.name, "reasons": reasons}
            )
    if incompatible:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "code": "cart_dietary_validation_failed",
                "message": "One or more cart dishes conflict with the dietary profile",
                "incompatible_dishes": incompatible,
            },
        )


def _cart_response(cart: Cart) -> CartResponse:
    subtotal = sum(
        (item.unit_price * item.quantity for item in cart.items),
        start=Decimal("0.00"),
    )
    return CartResponse(
        id=cart.id,
        user_id=cart.user_id,
        restaurant_id=cart.restaurant_id,
        status=cart.status,
        version=cart.version,
        items=cart.items,
        created_at=cart.created_at,
        updated_at=cart.updated_at,
        subtotal=subtotal,
        validation_warnings=[
            CartValidationWarning(
                dish_id=item.dish.id,
                dish_name=item.dish.name,
                code="spice_level_unknown",
                message="Spice level is unknown; it has not been verified as safe.",
            )
            for item in cart.items
            if item.dish.spice_level == 0
        ],
    )


def _commit_cart_write(db: Session) -> None:
    """Commit a cart mutation and translate optimistic/unique conflicts to HTTP 409."""
    try:
        db.commit()
    except (IntegrityError, StaleDataError) as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The cart changed concurrently; reload it and try again",
        ) from exc


def _find_owned_active_item(db: Session, user_id: UUID, item_id: UUID) -> CartItem | None:
    statement = (
        select(CartItem)
        .join(Cart, Cart.id == CartItem.cart_id)
        .where(CartItem.id == item_id, Cart.user_id == user_id, Cart.status == "active")
    )
    return db.scalar(statement)


@router.get("/panel", response_model=LiveCartPanelResponse)
def get_live_cart_panel(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> LiveCartPanelResponse:
    """Read only the authenticated user's cart for the frontend panel."""
    cart = _active_cart(db, current_user.id)
    if cart is None:
        return LiveCartPanelResponse(
            cart_id=None, restaurant_name=None, items=[], subtotal=Decimal("0.00"),
            validation_warnings=[],
        )
    return LiveCartPanelResponse(
        cart_id=cart.id,
        restaurant_name=cart.restaurant.name if cart.restaurant is not None else None,
        items=[
            {
                "id": item.id,
                "dish_id": item.dish_id,
                "dish_name": item.dish.name,
                "quantity": item.quantity,
                "unit_price": item.unit_price,
                "line_total": item.unit_price * item.quantity,
                "veg_type": item.dish.veg_type,
                "jain_friendly": item.dish.jain_friendly,
                "allergens": list(item.dish.allergens or []),
                "spice_level": item.dish.spice_level,
            }
            for item in cart.items
        ],
        subtotal=sum((item.unit_price * item.quantity for item in cart.items), start=Decimal("0.00")),
        validation_warnings=[
            CartValidationWarning(
                dish_id=item.dish.id,
                dish_name=item.dish.name,
                code="spice_level_unknown",
                message="Spice level is unknown; it has not been verified as safe.",
            )
            for item in cart.items if item.dish.spice_level == 0
        ],
    )


@router.get("", response_model=CartResponse)
def get_cart(
    execution_grant: str | None = Header(default=None, alias="X-Twiggy-Execution-Grant"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_auth_settings),
) -> CartResponse:
    """Retrieve the authenticated user's active cart, creating an empty one if needed."""
    try:
        claims = verify_cart_execution_grant(
            execution_grant,
            user_id=current_user.id,
            settings=settings,
            required=False,
        )
    except CartExecutionGrantDenied:
        db.rollback()
        raise HTTPException(
            status_code=403,
            detail="Execution authorization is invalid, expired, or unavailable",
        ) from None
    cart = _active_cart(db, current_user.id)
    if cart is None:
        if claims is None:
            # Keep the read-only legacy path grantless, but serialize the
            # existence recheck before deciding that creation is forbidden.
            _lock_user(db, current_user.id)
            cart = _active_cart(db, current_user.id)
            if cart is not None:
                return _cart_response(cart)
            db.rollback()
            raise HTTPException(
                status_code=403,
                detail="Execution authorization is required to create a cart",
            )
        try:
            authorize_cart_mutation_in_transaction(
                db, user_id=current_user.id, claims=claims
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
                detail="Cart authorization is temporarily unavailable",
            ) from None
        # Fence/session serialization always precedes the user row lock, matching
        # POST /api/cart/items and avoiding a PostgreSQL lock-order cycle with
        # concurrent fence revocation.
        _lock_user(db, current_user.id)
        cart = _active_cart(db, current_user.id)
        if cart is None:
            cart = Cart(user_id=current_user.id, status="active")
            db.add(cart)
            _commit_cart_write(db)
        cart = _active_cart(db, current_user.id)
    assert cart is not None
    _validate_cart(cart, _profile_for_user(db, current_user.id))
    return _cart_response(cart)


@router.post("/items", response_model=CartResponse)
def add_cart_item(
    request: CartAddItemRequest,
    execution_grant: str | None = Header(default=None, alias="X-Twiggy-Execution-Grant"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_auth_settings),
) -> CartResponse:
    """Add a catalog dish using its current server-side price snapshot."""
    if execution_grant is None:
        raise HTTPException(status_code=403, detail="Execution authorization is required")
    claims = _verified_cart_grant(
        execution_grant,
        required=True,
        db=db,
        user=current_user,
        settings=settings,
    )
    assert claims is not None
    _lock_user(db, current_user.id)
    dish = db.get(Dish, request.dish_id)
    if dish is None:
        raise HTTPException(status_code=404, detail="Dish not found")
    profile = _profile_for_user(db, current_user.id)
    new_dish_reasons = _dietary_violations(dish, profile)
    if new_dish_reasons:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "code": "cart_dietary_validation_failed",
                "message": "The requested dish conflicts with the dietary profile",
                "incompatible_dishes": [
                    {"dish_id": dish.id, "dish_name": dish.name, "reasons": new_dish_reasons}
                ],
            },
        )

    cart = _active_cart(db, current_user.id)
    if cart is not None:
        _validate_cart(cart, profile)
    if cart is None:
        cart = Cart(user_id=current_user.id, restaurant_id=dish.restaurant_id, status="active")
        db.add(cart)
        db.flush()
    elif cart.restaurant_id is not None and cart.restaurant_id != dish.restaurant_id:
        raise HTTPException(
            status_code=409,
            detail="An active cart can contain dishes from only one restaurant",
        )
    else:
        cart.restaurant_id = dish.restaurant_id

    existing_item = next((item for item in cart.items if item.dish_id == dish.id), None)
    if existing_item is None:
        cart.items.append(
            CartItem(dish_id=dish.id, quantity=request.quantity, unit_price=dish.price)
        )
    else:
        existing_item.quantity += request.quantity
        existing_item.unit_price = dish.price

    _commit_cart_write(db)
    updated_cart = _active_cart(db, current_user.id)
    assert updated_cart is not None
    return _cart_response(updated_cart)


@router.patch("/items/{item_id}", response_model=CartResponse)
def update_cart_item(
    item_id: UUID,
    request: CartQuantityUpdateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> CartResponse:
    """Replace quantity on a line belonging to the user's active cart."""
    _lock_user(db, current_user.id)
    item = _find_owned_active_item(db, current_user.id, item_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Cart item not found")

    item.quantity = request.quantity
    _commit_cart_write(db)
    cart = _active_cart(db, current_user.id)
    assert cart is not None
    return _cart_response(cart)


@router.delete("/items/{item_id}", response_model=CartResponse)
def delete_cart_item(
    item_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> CartResponse:
    """Remove a line from the user's active cart and return the resulting cart."""
    _lock_user(db, current_user.id)
    item = _find_owned_active_item(db, current_user.id, item_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Cart item not found")

    cart = db.scalar(
        select(Cart).where(
            Cart.id == item.cart_id,
            Cart.user_id == current_user.id,
            Cart.status == "active",
        )
    )
    assert cart is not None
    line_count = db.scalar(
        select(func.count())
        .select_from(CartItem)
        .join(Cart, Cart.id == CartItem.cart_id)
        .where(CartItem.cart_id == cart.id, Cart.user_id == current_user.id)
    ) or 0
    if line_count == 1:
        cart.restaurant_id = None
    db.delete(item)
    _commit_cart_write(db)

    updated_cart = _active_cart(db, current_user.id)
    assert updated_cart is not None
    return _cart_response(updated_cart)
