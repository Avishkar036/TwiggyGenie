"""Strict parsing for Decimal values crossing JSON boundaries."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any


_DECIMAL_TEXT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")


def parse_finite_decimal(value: Any) -> Decimal:
    """Parse JSON numeric values and serialized Decimal strings losslessly."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise ValueError("expected a finite decimal")
    if isinstance(value, str) and _DECIMAL_TEXT.fullmatch(value) is None:
        raise ValueError("expected a finite decimal")
    try:
        number = Decimal(value) if isinstance(value, str) else Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError("expected a finite decimal") from None
    if not number.is_finite():
        raise ValueError("expected a finite decimal")
    return number
