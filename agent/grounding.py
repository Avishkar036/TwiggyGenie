"""Deterministic validation of assistant dish claims against retrieved menus."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import json
import re
from typing import Any

_RESTAURANT_ID = re.compile(r"R[0-9]{3}\Z")
_DISH_ID = re.compile(r"D[0-9]{4}\Z")
_CLAIM_SIGNAL = re.compile(
    r"\b(?:includes?|contains?|offers?|serves?|lists?|features?|recommend(?:s|ed)?|"
    r"suggest(?:s|ed)?|try|select|choose|available|listed|costs?|priced|"
    r"on\s+the\s+menu|menu\s+item|(?:menu|catalog)\s+(?:has|have)|"
    r"vegetarian|jain|allerg\w*|safe|suitable|"
    r"[a-z]+[- ]free|spice\s+level|minutes?|mild|spicy)\b",
    re.IGNORECASE,
)
_TITLE_CASE_ENTITY = re.compile(
    r"(?<!\w)(?:[A-Z][a-z][A-Za-z0-9'’-]*)(?:\s+(?:[A-Z][a-z][A-Za-z0-9'’-]*)){1,4}(?!\w)"
)
_UNMATCHED_LIST_ITEM = re.compile(
    r"\b(?:and|or|also)\s+(?:the\s+)?[a-z][a-z0-9'’-]*(?:\s+[a-z][a-z0-9'’-]*){1,4}\b",
    re.IGNORECASE,
)
_PRICE = re.compile(
    r"(?:(?:\u20b9|\bINR\b|\bRs\.?)\s*(?P<currency_amount>[0-9]+(?:\.[0-9]{1,2})?)|"
    r"(?P<word_amount>[0-9]+(?:\.[0-9]{1,2})?)\s*(?:INR\b|rupees?\b))",
    re.IGNORECASE,
)
_BARE_PRICE_CLAIM = re.compile(
    r"\b(?:costs?|priced\s+at|price\s+is)\s+(?:INR\s*|Rs\.?\s*)?"
    r"([0-9]+(?:\.[0-9]{1,2})?)\b",
    re.IGNORECASE,
)
_SPICE_LEVEL = re.compile(r"\bspice\s+level\s+([0-9]+)\b", re.IGNORECASE)
_PREP_TIME = re.compile(r"\b([0-9]+)\s*(?:min|minutes)\b", re.IGNORECASE)
_ALLERGEN_CLAIM = re.compile(
    r"\ballergen[- ]free\b|\b([a-z][a-z0-9-]{1,30})-free\b|"
    r"\bfree\s+(?:of|from)\s+([a-z][a-z -]{1,30})|"
    r"\bcontains\s+no\s+([a-z][a-z -]{1,30})|"
    r"\b(?:safe|suitable)\s+for\s+(?:(?:a|an)\s+)?(?:people\s+with\s+)?"
    r"([a-z][a-z0-9-]*)\s+allerg(?:y|ies|ic)\b|"
    r"\b(?:does\s+not|doesn't|doesnt)\s+contain\s+([a-z][a-z0-9-]*)\b",
    re.IGNORECASE,
)


def _decimal_or_none(value: Any) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None
    return parsed if parsed.is_finite() and parsed >= 0 else None


def verified_menu_evidence(messages: list[Any]) -> tuple[dict[str, Any], ...]:
    """Read only successful get_menu results correlated to their exact tool call.

    Tool text is treated as data. A dish is accepted only if its ID and
    restaurant association are structurally valid and agree with the request.
    Conflicting duplicate IDs are discarded instead of choosing one source.
    """
    menu_calls: dict[str, str] = {}
    for message in messages:
        if getattr(message, "type", None) != "ai":
            continue
        for call in getattr(message, "tool_calls", None) or []:
            if (
                isinstance(call, dict)
                and call.get("name") == "get_menu"
                and isinstance(call.get("id"), str)
                and isinstance(call.get("args"), dict)
                and isinstance(call["args"].get("restaurant_id"), str)
                and _RESTAURANT_ID.fullmatch(call["args"]["restaurant_id"])
            ):
                menu_calls[call["id"]] = call["args"]["restaurant_id"]

    by_id: dict[str, dict[str, Any]] = {}
    conflicted: set[str] = set()
    for message in messages:
        call_id = getattr(message, "tool_call_id", None)
        requested_restaurant_id = menu_calls.get(call_id)
        if (
            getattr(message, "type", None) != "tool"
            or getattr(message, "name", None) != "get_menu"
            or getattr(message, "status", "success") == "error"
            or requested_restaurant_id is None
        ):
            continue
        payload: Any = getattr(message, "content", None)
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except (TypeError, ValueError):
                continue
        if not isinstance(payload, dict) or not isinstance(payload.get("dishes"), list):
            continue
        restaurant = payload.get("restaurant")
        if (
            not isinstance(restaurant, dict)
            or restaurant.get("id") != requested_restaurant_id
            or not _RESTAURANT_ID.fullmatch(requested_restaurant_id)
            or not isinstance(restaurant.get("name"), str)
            or not restaurant["name"].strip()
            or not isinstance(restaurant.get("city"), str)
            or not restaurant["city"].strip()
        ):
            continue

        for dish in payload["dishes"]:
            if not isinstance(dish, dict):
                continue
            dish_id = dish.get("id")
            name = dish.get("name")
            if (
                not isinstance(dish_id, str)
                or not _DISH_ID.fullmatch(dish_id)
                or dish.get("restaurant_id") != requested_restaurant_id
                or not isinstance(name, str)
                or not name.strip()
            ):
                continue
            allergens = dish.get("allergens")
            normalized_allergens = (
                tuple(value.casefold() for value in allergens)
                if isinstance(allergens, list) and all(isinstance(value, str) for value in allergens)
                else None
            )
            veg_type = dish.get("veg_type")
            evidence = {
                "id": dish_id,
                "name": name.strip(),
                "restaurant_id": requested_restaurant_id,
                "restaurant_name": restaurant["name"].strip(),
                "city": restaurant["city"].strip(),
                "price": _decimal_or_none(dish.get("price")),
                "veg_type": veg_type if isinstance(veg_type, str) and veg_type in {"veg", "egg", "nonveg"} else None,
                "jain_friendly": dish.get("jain_friendly") if isinstance(dish.get("jain_friendly"), bool) else None,
                "allergens": normalized_allergens,
                "spice_level": dish.get("spice_level") if isinstance(dish.get("spice_level"), int)
                and not isinstance(dish.get("spice_level"), bool) and 0 <= dish["spice_level"] <= 5 else None,
                "prep_minutes": dish.get("prep_minutes") if isinstance(dish.get("prep_minutes"), int)
                and not isinstance(dish.get("prep_minutes"), bool) and dish["prep_minutes"] > 0 else None,
            }
            previous = by_id.get(dish_id)
            if previous is not None and previous != evidence:
                conflicted.add(dish_id)
            else:
                by_id[dish_id] = evidence
    return tuple(value for key, value in by_id.items() if key not in conflicted)


def verified_restaurant_evidence(messages: list[Any]) -> tuple[dict[str, Any], ...]:
    """Return restaurants from successful city-scoped searches and their filters."""
    search_calls: dict[str, dict[str, Any]] = {}
    for message in messages:
        if getattr(message, "type", None) != "ai":
            continue
        for call in getattr(message, "tool_calls", None) or []:
            if (
                isinstance(call, dict)
                and call.get("name") == "search_restaurants"
                and isinstance(call.get("id"), str)
                and isinstance(call.get("args"), dict)
                and isinstance(call["args"].get("city"), str)
            ):
                search_calls[call["id"]] = call["args"]

    evidence: dict[str, dict[str, Any]] = {}
    conflicted: set[str] = set()
    for message in messages:
        args = search_calls.get(getattr(message, "tool_call_id", None))
        if (
            getattr(message, "type", None) != "tool"
            or getattr(message, "name", None) != "search_restaurants"
            or getattr(message, "status", "success") == "error"
            or args is None
        ):
            continue
        payload: Any = getattr(message, "content", None)
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except (TypeError, ValueError):
                continue
        if not isinstance(payload, list):
            continue
        for restaurant in payload:
            if (
                not isinstance(restaurant, dict)
                or not isinstance(restaurant.get("id"), str)
                or not _RESTAURANT_ID.fullmatch(restaurant["id"])
                or not isinstance(restaurant.get("name"), str)
                or not isinstance(restaurant.get("city"), str)
                or restaurant["city"].casefold() != args["city"].casefold()
            ):
                continue
            item = {
                "id": restaurant["id"], "name": restaurant["name"].strip(),
                "city": restaurant["city"].strip(),
                "veg_available": args.get("veg_available") if isinstance(args.get("veg_available"), bool) else None,
            }
            previous = evidence.get(item["id"])
            if previous is not None and previous != item:
                conflicted.add(item["id"])
            else:
                evidence[item["id"]] = item
    return tuple(value for key, value in evidence.items() if key not in conflicted)


def _name_forms(name: str) -> tuple[str, ...]:
    """Return the exact catalog name and its ordinary final-word plural."""
    if not name or name[-1].isspace():
        return (name,)
    final = name.split()[-1]
    if final.casefold().endswith("s"):
        return (name,)
    if len(final) > 1 and final[-1:].casefold() == "y" and final[-2].casefold() not in "aeiou":
        plural = final[:-1] + "ies"
    elif final.casefold().endswith(("s", "x", "z", "ch", "sh")):
        plural = final + "es"
    else:
        plural = final + "s"
    return name, name[:-len(final)] + plural


def _contains_name(text: str, name: str) -> bool:
    return any(
        re.search(rf"(?<!\w){re.escape(form)}(?!\w)", text, re.IGNORECASE) is not None
        for form in _name_forms(name)
    )


def _normalize_allergen(value: str) -> str:
    normalized = value.strip().casefold().rstrip(".,;:")
    return normalized[:-1] if normalized.endswith("s") and len(normalized) > 3 else normalized


def _claim_has_unknown_entity(sentence: str, known_names: tuple[str, ...]) -> bool:
    for match in _TITLE_CASE_ENTITY.finditer(sentence):
        if not any(_contains_name(match.group(0), name) for name in known_names):
            return True
    return False


def _claim_has_unmatched_list_item(sentence: str, known_names: tuple[str, ...]) -> bool:
    remainder = sentence
    for name in sorted(known_names, key=len, reverse=True):
        for form in _name_forms(name):
            remainder = re.sub(rf"(?<!\w){re.escape(form)}(?!\w)", " ", remainder, flags=re.I)
    return _UNMATCHED_LIST_ITEM.search(remainder) is not None


def grounding_issue(text: str, messages: list[Any]) -> str | None:
    """Return a safe reason code when assistant catalogue claims lack evidence."""
    evidence = verified_menu_evidence(messages)
    restaurants = verified_restaurant_evidence(messages)
    dishes = tuple(evidence)
    known_names = tuple(item["name"] for item in dishes) + tuple(
        dict.fromkeys(item["restaurant_name"] for item in dishes)
    ) + tuple(item["name"] for item in restaurants)
    prior_dish_reference: list[dict[str, Any]] = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        if not sentence.strip():
            continue
        disclaimer = re.search(
            r"\b(?:do\s+not|don't|cannot|can't|unable\s+to|not\s+able\s+to)\s+"
            r"(?:verify|confirm|guarantee|assess|determine)\b",
            sentence,
            re.IGNORECASE,
        )
        has_contrasting_claim = disclaimer and re.search(
            r"\b(?:but|however|although)\b.*\b(?:available|listed|vegetarian|jain|safe|costs?|offers?)\b",
            sentence[disclaimer.end():],
            re.IGNORECASE,
        )
        if (disclaimer and not has_contrasting_claim
                and not any(_contains_name(sentence, name) for name in known_names)
                and not _TITLE_CASE_ENTITY.search(sentence)):
            continue
        has_price_claim = bool(_PRICE.search(sentence) or _BARE_PRICE_CLAIM.search(sentence))
        unknown_title_entity = _claim_has_unknown_entity(sentence, known_names)
        mentioned = [dish for dish in dishes if _contains_name(sentence, dish["name"])]
        if mentioned:
            prior_dish_reference = mentioned
        elif prior_dish_reference and re.match(r"\s*(?:it|this dish|this item|they|these dishes)\b", sentence, re.I):
            mentioned = prior_dish_reference
        if not (_CLAIM_SIGNAL.search(sentence) or has_price_claim or unknown_title_entity):
            continue
        restaurant_matches = [restaurant for restaurant in restaurants
                              if _contains_name(sentence, restaurant["name"])]
        known_restaurant_mentioned = bool(restaurant_matches) or any(
            _contains_name(sentence, dish["restaurant_name"]) for dish in dishes
        )
        if not mentioned and not known_restaurant_mentioned:
            return "unsupported_dish_claim"
        if (_claim_has_unknown_entity(sentence, known_names)
                or _claim_has_unmatched_list_item(sentence, known_names)):
            return "unsupported_dish_claim"
        if not mentioned:
            vegetarian_claim = re.search(r"\bvegetarian\b|\bveg(?:etarian)?[- ]friendly\b", sentence, re.I)
            if vegetarian_claim and restaurant_matches:
                if all(item["veg_available"] is True for item in restaurant_matches):
                    continue
                return "unsupported_diet_claim"
            return "unsupported_dish_claim"

        prices = [Decimal(match.group("currency_amount") or match.group("word_amount"))
                  for match in _PRICE.finditer(sentence)]
        prices.extend(Decimal(match.group(1)) for match in _BARE_PRICE_CLAIM.finditer(sentence))
        if prices and any(dish["price"] is None or any(price != dish["price"] for price in prices)
                          for dish in mentioned):
            return "unsupported_price_claim"
        nonvegetarian_claim = re.search(r"\bnon[- ]?vegetarian\b|\bnonveg\b", sentence, re.IGNORECASE)
        not_vegetarian_claim = re.search(r"\bnot\s+vegetarian\b|\bisn't\s+vegetarian\b", sentence, re.IGNORECASE)
        vegetarian_claim = re.search(r"\bvegetarian\b|\bveg(?:etarian)?[- ]friendly\b", sentence, re.IGNORECASE)
        if nonvegetarian_claim and any(dish["veg_type"] is None or dish["veg_type"] != "nonveg"
                                       for dish in mentioned):
            return "unsupported_diet_claim"
        elif not_vegetarian_claim:
            if any(dish["veg_type"] is None or dish["veg_type"] == "veg" for dish in mentioned):
                return "unsupported_diet_claim"
        elif vegetarian_claim:
            if any(dish["veg_type"] is None or dish["veg_type"] != "veg" for dish in mentioned):
                return "unsupported_diet_claim"
        jain_match = re.search(r"\bjain(?:[- ]friendly|[- ]compatible)?\b", sentence, re.IGNORECASE)
        if jain_match:
            negated = re.search(r"\b(?:not|never|isn't|is\s+not)\s*$", sentence[:jain_match.start()], re.I)
            expected_jain = not bool(negated)
            if any(dish["jain_friendly"] is None or dish["jain_friendly"] is not expected_jain
                   for dish in mentioned):
                return "unsupported_diet_claim"
        allergen_claim = _ALLERGEN_CLAIM.search(sentence)
        if allergen_claim:
            claimed_allergen = next((group for group in allergen_claim.groups() if group), None)
            if any(dish["allergens"] is None for dish in mentioned):
                return "unknown_allergen_claim"
            if claimed_allergen:
                token = _normalize_allergen(claimed_allergen)
                if any(any(token in known for known in dish["allergens"]) for dish in mentioned):
                    return "unsupported_allergen_claim"
            elif any(dish["allergens"] for dish in mentioned):
                return "unsupported_allergen_claim"
        for dish in mentioned:
            name_match = re.search(rf"(?<!\w){re.escape(dish['name'])}(?!\w)", sentence, re.I)
            tail = sentence[name_match.end():] if name_match else ""
            contains_match = re.search(r"\bcontain(?:s)?\s+(?!no\b|any\b)([a-z][a-z0-9-]*)", tail, re.I)
            if contains_match:
                if dish["allergens"] is None:
                    return "unknown_allergen_claim"
                claimed = _normalize_allergen(contains_match.group(1))
                if not any(claimed in known or known in claimed for known in dish["allergens"]):
                    return "unsupported_allergen_claim"
        if re.search(r"\b(?:mild|spicy|not spicy|low spice)\b", sentence, re.IGNORECASE):
            return "unsupported_spice_claim"
        spice_levels = [int(match.group(1)) for match in _SPICE_LEVEL.finditer(sentence)]
        if spice_levels and any(dish["spice_level"] is None or any(level != dish["spice_level"]
                                                                   for level in spice_levels)
                                for dish in mentioned):
            return "unsupported_spice_claim"
        prep_times = [int(match.group(1)) for match in _PREP_TIME.finditer(sentence)]
        if prep_times and any(dish["prep_minutes"] is None or any(minutes != dish["prep_minutes"]
                                                                   for minutes in prep_times)
                              for dish in mentioned):
            return "unsupported_preparation_claim"
    return None


GROUNDING_FALLBACK = (
    "I can only confirm dish details returned by the verified restaurant menu. "
    "Please review a retrieved menu or ask about one of its listed dishes."
)
