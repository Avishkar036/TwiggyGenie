"""Shared copy and strict current-turn phrases for chat order approval."""

from __future__ import annotations

import re
from uuid import UUID

ORDER_APPROVAL_PHRASE = "Yes, confirm and place this order."
HIGH_VALUE_ACK_PHRASE = "I confirm this high-value order."


def _normalized_phrase(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.casefold()).split())


_ORDER_APPROVALS = frozenset({
    _normalized_phrase(ORDER_APPROVAL_PHRASE),
    "confirm and place this order",
    "place this order",
    "yes place this order",
})
_HIGH_VALUE_ACKS = frozenset({_normalized_phrase(HIGH_VALUE_ACK_PHRASE)})
_EXPLICIT_ORDER_ACTION = re.compile(
    r"^\s*(?:please\s+)?(?P<action>track|cancel)\s+(?:(?:my|the)\s+)?order"
    r"(?:\s+(?P<reference>\S+))?"
    r"(?:[.!?]?\s+(?:and\s+)?(?:show|tell)(?:\s+me)?\s+(?:its|the)\s+(?:current\s+)?status)?"
    r"\s*[.!?]?\s*$",
    re.IGNORECASE,
)


def explicitly_approves_order(message: str) -> bool:
    return _normalized_phrase(message) in _ORDER_APPROVALS


def explicitly_acknowledges_high_value(message: str) -> bool:
    return _normalized_phrase(message) in _HIGH_VALUE_ACKS


def explicit_order_action(message: str) -> tuple[str, str | None] | None:
    """Parse only a direct current-turn order action; never inspect chat history.

    The returned order ID is canonicalized by UUID parsing. A recognized request
    without one valid, single-token ID is returned with ``None`` so the caller
    can ask for clarification without making a model-selected tool call.
    """
    match = _EXPLICIT_ORDER_ACTION.fullmatch(message)
    if match is None:
        return None
    reference = match.group("reference")
    if reference is None:
        return match.group("action").casefold(), None
    reference = reference.rstrip(".,!?;:")
    try:
        order_id = str(UUID(reference))
    except (ValueError, TypeError, AttributeError):
        order_id = None
    return match.group("action").casefold(), order_id
