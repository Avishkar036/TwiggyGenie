"""Shared copy and strict current-turn phrases for chat order approval."""

from __future__ import annotations

import re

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


def explicitly_approves_order(message: str) -> bool:
    return _normalized_phrase(message) in _ORDER_APPROVALS


def explicitly_acknowledges_high_value(message: str) -> bool:
    return _normalized_phrase(message) in _HIGH_VALUE_ACKS
