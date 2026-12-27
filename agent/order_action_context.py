"""Request-local capture of trusted Commerce order-confirmation results."""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass
from uuid import UUID


@dataclass(slots=True)
class OrderActionContext:
    preview_confirmation_id: UUID | None = None
    preview_requires_high_value_ack: bool = False
    cart_mutation_confirmed: bool = False
    placement_order_id: UUID | None = None
    placement_status: str | None = None
    placement_total: str | None = None


_CURRENT: ContextVar[OrderActionContext | None] = ContextVar("order_action_context", default=None)


def bind_order_action_context(context: OrderActionContext) -> Token[OrderActionContext | None]:
    return _CURRENT.set(context)


def reset_order_action_context(token: Token[OrderActionContext | None]) -> None:
    _CURRENT.reset(token)


def capture_preview_result(confirmation_id: UUID | None, requires_high_value_ack: bool) -> None:
    context = _CURRENT.get()
    if context is not None:
        context.preview_confirmation_id = confirmation_id
        context.preview_requires_high_value_ack = requires_high_value_ack and confirmation_id is None


def mark_cart_mutation_confirmed() -> None:
    context = _CURRENT.get()
    if context is not None:
        context.cart_mutation_confirmed = True


def mark_order_placed(order_id: UUID, status: str, total: str) -> None:
    context = _CURRENT.get()
    if context is not None:
        context.placement_order_id = order_id
        context.placement_status = status
        context.placement_total = total
