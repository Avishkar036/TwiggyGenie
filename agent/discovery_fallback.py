"""Bounded deterministic fallback for unambiguous read-only restaurant searches."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class DiscoveryFallbackDecision:
    handled: bool
    city: str | None = None
    veg_available: bool | None = None
    clarification: str | None = None


_SEARCH = re.compile(
    r"\s*(?:please\s+)?(?:show|find|search|list|recommend)(?:\s+me)?\s+"
    r"(?P<vegetarian>(?:vegetarian|veg)\s+)?restaurants?\s+(?:in|near)\s+"
    r"(?P<city>[A-Za-z][A-Za-z .'-]{0,79})[.!?]?\s*",
    re.IGNORECASE,
)
_DISCOVERY_MENTION = re.compile(r"\b(?:restaurants?|places to eat|food options)\b", re.IGNORECASE)
_STATEFUL = re.compile(
    r"\b(?:add|cart|menu|order|place|checkout|pay|cancel|track)\b", re.IGNORECASE
)
_UNSUPPORTED_FILTER = re.compile(
    r"\b(?:allergen|allergy|jain|budget|under|below|rating|rated|spice|dish|dishes|ingredients?)\b",
    re.IGNORECASE,
)


def analyze_restaurant_discovery(
    message: str,
    *,
    supported_cities: tuple[str, ...],
    profile_diet: str | None = None,
    profile_allergens: Any = (),
    profile_budget: Any = None,
) -> DiscoveryFallbackDecision:
    """Parse only a small fixed grammar; never infer filters from open-ended text."""
    if not isinstance(message, str) or not _DISCOVERY_MENTION.search(message):
        return DiscoveryFallbackDecision(handled=False)

    # Mixed or state-changing requests are not partially executed by fallback.
    if _STATEFUL.search(message):
        return DiscoveryFallbackDecision(handled=False)
    if _UNSUPPORTED_FILTER.search(message):
        return DiscoveryFallbackDecision(
            handled=True,
            clarification=(
                "Groq is temporarily unavailable. The deterministic fallback cannot verify menu-level, "
                "allergen, Jain, budget, or rating filters. No listings were returned. Please try again "
                "when Live AI is available."
            ),
        )

    match = _SEARCH.fullmatch(message)
    if match is None:
        return DiscoveryFallbackDecision(
            handled=True,
            clarification=(
                "Groq is temporarily unavailable. I can use a deterministic catalog fallback only for a clear "
                "restaurant search in one supported city. Please try, for example, ‘Show vegetarian restaurants in Pune.’"
            ),
        )

    city = match.group("city").strip().rstrip(".!?")
    canonical_cities = {item.casefold(): item for item in supported_cities}
    resolved_city = canonical_cities.get(city.casefold())
    if resolved_city is None:
        return DiscoveryFallbackDecision(
            handled=True,
            clarification=(
                "Groq is temporarily unavailable. Please specify one supported city for a read-only restaurant search."
            ),
        )

    diet = profile_diet.casefold() if isinstance(profile_diet, str) else None
    has_allergens = not isinstance(profile_allergens, (list, tuple)) or bool(profile_allergens)
    if has_allergens or profile_budget is not None or diet in {"jain", "eggetarian"}:
        return DiscoveryFallbackDecision(
            handled=True,
            clarification=(
                "Groq is temporarily unavailable, and I cannot safely apply all saved dietary or budget constraints "
                "to a restaurant-only search. No listings were returned. Please try again when Live AI is available."
            ),
        )

    vegetarian = bool(match.group("vegetarian")) or diet == "veg"
    return DiscoveryFallbackDecision(
        handled=True,
        city=resolved_city,
        veg_available=True if vegetarian else None,
    )


def format_restaurant_results(
    restaurants: list[dict[str, Any]],
    *,
    city: str,
    veg_available: bool | None,
    reason: Literal["groq_unavailable", "model_no_catalog"],
) -> str:
    """Render only validated fields returned by the authenticated catalog tool."""
    label = "vegetarian " if veg_available else ""
    source = (
        "Groq is temporarily unavailable"
        if reason == "groq_unavailable"
        else "the AI response did not retrieve catalog results"
    )
    prefix = f"Deterministic catalog fallback ({source}). "
    if not restaurants:
        return f"{prefix}The authenticated catalog returned no {label}restaurants matching your search in {city}."

    lines = []
    for restaurant in restaurants:
        status = "open" if restaurant["is_open"] else "closed"
        lines.append(
            f"{restaurant['name']} — {restaurant['cuisine']} in {restaurant['city']} "
            f"(catalog rating {restaurant['rating']}, currently {status})"
        )
    note = (
        " Restaurant-level vegetarian availability comes from Commerce; check the actual menu for dish details."
        if veg_available
        else " These are current catalog records, not guarantees of real-world availability."
    )
    return prefix + "Commerce returned: " + "; ".join(lines) + "." + note
