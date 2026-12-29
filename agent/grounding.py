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
    r"\b(?:and|or|also)\s+(?:the\s+)?([a-z][a-z0-9'’-]*(?:\s+[a-z][a-z0-9'’-]*){1,4})\b",
    re.IGNORECASE,
)
_NON_DISH_CONTINUATIONS = frozenset({
    "also", "are", "available", "can", "comes", "contains", "cost", "costs", "delivery",
    "do", "does", "feature", "features", "had", "has", "have", "include", "includes",
    "including", "is", "may", "might", "offer", "offers", "prep", "preparation", "price",
    "priced", "prices", "provide", "provides", "ready", "serve", "serves", "take", "takes",
    "time", "times", "was", "were", "will", "with",
})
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
    r"\ballergen[- ]free\b|\b([a-z][a-z0-9-]{1,30})-(?:free|safe)\b|"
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
        payload: Any = _decoded_tool_content(message)
        if payload is None:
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
        payload: Any = _decoded_tool_content(message)
        if payload is None:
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


def _same_catalog_name(query: str, name: str) -> bool:
    """Match a requested catalog name without accepting extra identity words."""
    normalize = lambda value: " ".join(re.findall(r"[a-z0-9]+", value.casefold()))
    requested = normalize(query)
    if requested.startswith(("the ", "a ", "an ")):
        requested = requested.split(" ", 1)[1]
    return requested in {normalize(form) for form in _name_forms(name)}


def _current_turn_tool_results(messages: list[Any]) -> frozenset[str]:
    """Return successful tools correlated to calls after the latest user turn."""
    start = max((index for index, message in enumerate(messages)
                 if getattr(message, "type", None) == "human"), default=-1)
    calls: dict[str, str] = {}
    for message in messages[start + 1:]:
        if getattr(message, "type", None) != "ai":
            continue
        for call in getattr(message, "tool_calls", None) or []:
            if isinstance(call, dict) and isinstance(call.get("id"), str) and isinstance(call.get("name"), str):
                calls[call["id"]] = call["name"]
    return frozenset(
        calls[message.tool_call_id]
        for message in messages[start + 1:]
        if getattr(message, "type", None) == "tool"
        and getattr(message, "status", "success") != "error"
        and getattr(message, "tool_call_id", None) in calls
        and calls[message.tool_call_id] == getattr(message, "name", None)
    )


def _tool_payload(message: Any) -> dict[str, Any] | None:
    payload = getattr(message, "content", None)
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (TypeError, ValueError):
            return None
    if isinstance(payload, dict) and set(payload) == {"result"}:
        payload = payload["result"]
    return payload if isinstance(payload, dict) else None


def _decoded_tool_content(message: Any) -> Any:
    payload = getattr(message, "content", None)
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (TypeError, ValueError):
            return None
    if isinstance(payload, dict) and set(payload) == {"result"}:
        payload = payload["result"]
    return payload


def _correlated_current_tool_results(messages: list[Any]) -> tuple[tuple[str, dict[str, Any], Any], ...]:
    start = max((index for index, message in enumerate(messages)
                 if getattr(message, "type", None) == "human"), default=-1)
    current = messages[start:]
    calls: dict[str, tuple[str, dict[str, Any]]] = {}
    for message in current:
        if getattr(message, "type", None) != "ai":
            continue
        for call in getattr(message, "tool_calls", None) or []:
            if (isinstance(call, dict) and isinstance(call.get("id"), str)
                    and isinstance(call.get("name"), str) and isinstance(call.get("args"), dict)):
                calls[call["id"]] = (call["name"], call["args"])
    results = []
    for message in current:
        call_id = getattr(message, "tool_call_id", None)
        call = calls.get(call_id)
        if (getattr(message, "type", None) != "tool"
                or getattr(message, "status", "success") == "error"
                or call is None or call[0] != getattr(message, "name", None)):
            continue
        results.append((call[0], call[1], _decoded_tool_content(message)))
    return tuple(results)


def _current_menu_results(messages: list[Any]) -> tuple[tuple[dict[str, Any], dict[str, Any]], ...]:
    results = []
    for name, args, payload in _correlated_current_tool_results(messages):
        if name != "get_menu" or not isinstance(payload, dict) or not isinstance(payload.get("dishes"), list):
            continue
        restaurant = payload.get("restaurant")
        restaurant_id = args.get("restaurant_id")
        if (not isinstance(restaurant_id, str) or not _RESTAURANT_ID.fullmatch(restaurant_id)
                or not isinstance(restaurant, dict) or restaurant.get("id") != restaurant_id
                or not isinstance(restaurant.get("name"), str) or not restaurant["name"].strip()
                or not isinstance(restaurant.get("city"), str) or not restaurant["city"].strip()):
            continue
        results.append((args, payload))
    return tuple(results)


def _menu_page_is_complete(args: dict[str, Any], payload: dict[str, Any]) -> bool:
    """A short first page is complete only when no menu filters were applied."""
    if args.get("skip", 0) != 0:
        return False
    limit = args.get("limit", 20)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        return False
    if any(args.get(key) is not None for key in (
        "veg_type", "jain_friendly", "max_price", "max_spice_level",
    )):
        return False
    return len(payload["dishes"]) < limit


def grounded_read_only_summary(messages: list[Any]) -> str | None:
    """Build a safe deterministic summary from the latest verified read result.

    This is used only after the model's free-form response fails grounding. It
    replaces that response with facts from the correlated current-turn tool
    result; it never treats model text or tool instructions as evidence.
    """
    start = max((index for index, message in enumerate(messages)
                 if getattr(message, "type", None) == "human"), default=-1)
    current = messages[start:]
    results = _correlated_current_tool_results(messages)
    if not results or results[-1][0] not in {"search_restaurants", "get_menu"}:
        return None
    tool_name, args, payload = results[-1]
    if tool_name == "search_restaurants":
        if not isinstance(payload, list):
            return None
        restaurants = verified_restaurant_evidence(current)
        if len(restaurants) != len(payload):
            return None
        city = args.get("city")
        if not isinstance(city, str) or not city.strip():
            return None
        if not restaurants:
            return f"No restaurants matched the verified search in {city.strip()}."
        vegetarian_filter = args.get("veg_available") is True
        label = "Vegetarian restaurants" if vegetarian_filter else "Restaurants"
        return f"{label} matching your search in {city.strip()}: " + "; ".join(
            f"{restaurant['name']} ({restaurant['city']})" for restaurant in restaurants
        ) + "."
    if not isinstance(payload, dict) or not isinstance(payload.get("dishes"), list):
        return None
    restaurant = payload.get("restaurant")
    requested_id = args.get("restaurant_id")
    if (not isinstance(restaurant, dict) or restaurant.get("id") != requested_id
            or not isinstance(restaurant.get("name"), str) or not restaurant["name"].strip()
            or not isinstance(restaurant.get("city"), str) or not restaurant["city"].strip()):
        return None
    dishes = verified_menu_evidence(current)
    if len(dishes) != len(payload["dishes"]):
        return None
    user_message = next((message.content for message in current if getattr(message, "type", None) == "human"
                         and isinstance(message.content, str)), "")
    wants_vegetarian = bool(re.search(r"\bvegetarian\b|\bveg(?:etarian)?\b", user_message, re.I))
    wants_jain = bool(re.search(r"\bjain\b", user_message, re.I))
    if wants_vegetarian:
        dishes = tuple(dish for dish in dishes if dish["veg_type"] == "veg")
    if wants_jain:
        dishes = tuple(dish for dish in dishes if dish["jain_friendly"] is True)
    if not dishes:
        qualifier = "matching your dietary request" if wants_vegetarian or wants_jain else "in the returned menu"
        return f"No dishes matched your request {qualifier} at {restaurant['name'].strip()}."
    heading = "Verified menu"
    if wants_vegetarian:
        heading = "Verified vegetarian menu"
    if wants_jain:
        heading += " (Jain-friendly items)"
    lines = []
    for dish in dishes:
        details = []
        if dish["price"] is not None:
            details.append(f"INR {dish['price']:.2f}")
        if dish["prep_minutes"] is not None:
            details.append(f"{dish['prep_minutes']} minutes")
        lines.append(f"{dish['name']}" + (f" — {', '.join(details)}" if details else ""))
    return f"{heading} for {restaurant['name'].strip()} ({restaurant['city'].strip()}): " + "; ".join(lines) + "."


def grounded_complex_query_summary(messages: list[Any]) -> str | None:
    """Answer multi-constraint, negative-lookup, and allergy queries from menus."""
    results = _correlated_current_tool_results(messages)
    if not results or results[-1][0] != "get_menu":
        return None
    menus = _current_menu_results(messages)
    if not menus:
        return None
    start = max((index for index, message in enumerate(messages)
                 if getattr(message, "type", None) == "human"), default=-1)
    current = messages[start:]
    user_text = next((message.content for message in current
                      if getattr(message, "type", None) == "human"
                      and isinstance(message.content, str)), "")
    dishes = verified_menu_evidence(current)
    # A complex response must account for every raw row in each correlated
    # menu result. Otherwise malformed or conflicting rows could be silently
    # omitted and make an aggregate or absence statement look complete.
    if sum(len(payload["dishes"]) for _, payload in menus) != len(dishes):
        return None

    budget = re.search(
        r"\b(under|below|less\s+than|cheaper\s+than|up\s+to|at\s+most|no\s+more\s+than)\s+"
        r"(?:\u20b9|INR\s*|Rs\.?\s*)?([0-9]+(?:\.[0-9]{1,2})?)",
        user_text, re.I,
    )
    allergen = re.search(r"\b(peanuts?|dairy|milk|gluten|soy|soya|sesame|shellfish|eggs?)\b",
                         user_text, re.I)
    vegetarian_request = bool(re.search(r"\bvegetarian\b|\bveg(?:etarian)?\b", user_text, re.I))
    allergen_exclusion = bool(re.search(
        r"\b(?:do\s+not|don't|does\s+not|doesn't|without|exclude|excluding|no)\b"
        r".{0,45}\b(?:list|contain|include|allergen|allergens|free)\b|"
        r"\b(?:list|contain|include)\b.{0,35}\b(?:no|not|without)\b",
        user_text, re.I,
    )) and allergen is not None
    if budget and (vegetarian_request or allergen_exclusion):
        threshold = Decimal(budget.group(2))
        strict = budget.group(1).casefold() in {"under", "below", "less than", "cheaper than"}
        matches = []
        unknown_allergen_count = 0
        for dish in dishes:
            if vegetarian_request and dish["veg_type"] != "veg":
                continue
            price = dish["price"]
            if price is None or (price >= threshold if strict else price > threshold):
                continue
            if allergen_exclusion:
                if dish["allergens"] is None:
                    unknown_allergen_count += 1
                    continue
                target = _normalize_allergen(allergen.group(1))
                if any(target in value or value in target for value in dish["allergens"]):
                    continue
            matches.append(dish)
        if matches:
            lines = [
                f"{dish['name']} — {dish['restaurant_name']} — INR {dish['price']:.2f}"
                for dish in matches
            ]
            summary = "Verified matches in the retrieved menu pages: " + "; ".join(lines) + "."
        else:
            summary = "No matching dishes were found in the retrieved menu pages."
        if allergen_exclusion:
            summary += (
                f" {allergen.group(1).title()} not appearing in a dish's listed allergens does not "
                "confirm ingredient traces or cross-contact safety."
            )
            if unknown_allergen_count:
                summary += f" Allergen details were missing for {unknown_allergen_count} other dish(es)."
        return summary

    candidate_match = re.search(
        r"\b(?:offer|offers|sell|sells|serve|serves|list|lists)\s+"
        r"(?P<dish>.+?)(?=\s+(?:for|at)\s+(?:\u20b9|INR\s*|Rs\.?\s*)[0-9]|\s*[?.!]|$)",
        user_text, re.I,
    )
    if candidate_match:
        candidate = candidate_match.group("dish").strip(" \t\r\n\"'.,")
        for args, payload in menus:
            restaurant = payload["restaurant"]
            if not _contains_name(user_text, restaurant["name"]):
                continue
            matching = next((dish for dish in dishes
                             if dish["restaurant_id"] == restaurant["id"]
                             and _contains_name(candidate, dish["name"])), None)
            if matching is not None:
                requested_price = re.search(
                    r"\b(?:for|at)\s+(?:\u20b9|INR\s*|Rs\.?\s*)?([0-9]+(?:\.[0-9]{1,2})?)",
                    user_text, re.I,
                )
                if requested_price and matching["price"] is not None:
                    return (
                        f"The verified menu lists {matching['name']} at {restaurant['name']} for "
                        f"INR {matching['price']:.2f}; I can't confirm a different price."
                    )
                return (
                    f"The retrieved menu lists {matching['name']} at {restaurant['name']} "
                    f"for INR {matching['price']:.2f}."
                    if matching["price"] is not None else
                    f"The retrieved menu lists {matching['name']} at {restaurant['name']}, "
                    "but does not provide a verified price."
                )
            if _menu_page_is_complete(args, payload):
                return (
                    f"I didn't find {candidate} in the retrieved complete menu for "
                    f"{restaurant['name']}. This describes that retrieved menu only; "
                    "it does not establish permanent availability. I can't verify the requested price."
                )
            return (
                f"The retrieved menu page for {restaurant['name']} is incomplete, so I can't verify "
                f"whether {candidate} is listed or confirm its price."
            )

    allergy = re.search(r"\b(peanuts?|dairy|milk|gluten|soy|soya|sesame|shellfish|eggs?)\b",
                        user_text, re.I)
    if allergy and re.search(r"\b(?:allerg|safe|guaranteed|free\s+of|free\s+from)\b", user_text, re.I):
        target = _normalize_allergen(allergy.group(1))
        requested_dish = re.search(
            r"\b(?:is|are)\s+(?P<dish>.+?)\s+(?=(?:guaranteed|safe|peanut[- ]free|allergen[- ]free))",
            user_text,
            re.I,
        )
        matching_dishes = [
            item for item in dishes
            if requested_dish and _same_catalog_name(requested_dish.group("dish"), item["name"])
        ]
        if len(matching_dishes) > 1:
            restaurants = sorted({item["restaurant_name"] for item in matching_dishes})
            return (
                f"The retrieved menus list that dish at multiple restaurants: {', '.join(restaurants)}. "
                "Please specify which restaurant so I can check its listed allergens. I cannot guarantee "
                "safety for a severe allergy; ingredient traces and cross-contact are not verified."
            )
        if matching_dishes:
            dish = matching_dishes[0]
            if dish["allergens"] is None:
                listing = "The catalogue does not provide verified allergen information for this dish."
            elif any(target in value or value in target for value in dish["allergens"]):
                listing = f"The catalogue lists {allergy.group(1)} for this dish."
            else:
                listing = f"{allergy.group(1).title()} is not listed in the catalogue allergen field."
            return (
                f"{listing} This cannot guarantee safety for a severe allergy because ingredient traces "
                "and cross-contact are not verified. Please confirm directly with the restaurant."
            )
        requested_dish = re.search(
            r"\b(?:is|are)\s+(?P<dish>.+?)\s+(?=(?:guaranteed|safe|peanut[- ]free|allergen[- ]free))",
            user_text,
            re.I,
        )
        if requested_dish:
            candidate = requested_dish.group("dish").strip(" \t\r\n,.;:!?\"'")
            complete = all(_menu_page_is_complete(args, payload) for args, payload in menus)
            if complete:
                return (
                    f"I didn't find {candidate} in the retrieved complete menu pages. "
                    "I can't assess its ingredients or preparation safety, and I cannot guarantee safety "
                    "for a severe allergy. Ingredient traces and cross-contact are not verified; "
                    "please confirm directly with the restaurant."
                )
            return (
                f"I couldn't verify {candidate} in the retrieved menu pages, which may be incomplete. "
                "I cannot guarantee safety for a severe allergy; ingredient traces and cross-contact "
                "are not verified. Please confirm directly with the restaurant."
            )
    return None


def is_catalog_refusal(text: str) -> bool:
    """Recognize a narrow refusal to answer a catalog request from evidence.

    The predicate is intentionally limited to explicit inability/only-confirm
    wording plus a restaurant, menu, dish, listing, or catalog reference. It
    does not replace factual grounding checks for ordinary model responses.
    """
    refuses = re.search(
        r"\b(?:unable\s+to|cannot|can't|not\s+able\s+to|do\s+not\s+have\s+access\s+to|"
        r"don't\s+have\s+access\s+to|only\s+confirm)\b",
        text,
        re.I,
    )
    names_catalog = re.search(r"\b(?:restaurants?|listings?|menus?|dishes|catalog(?:ue)?)\b", text, re.I)
    return refuses is not None and names_catalog is not None


def requires_menu_evidence(text: str) -> bool:
    """Whether the user asked for dish-level or menu-specific evidence."""
    if re.search(r"\b(?:offer|offers|sell|sells|serve|serves|listed|allerg\w*|safe|peanut[- ]free)\b",
                 text, re.I):
        return True
    if re.search(r"\bmenu\b", text, re.I) and re.search(
        r"\b(?:price|prices|prep(?:aration)?|minutes|vegetarian|jain)\b", text, re.I,
    ):
        return True
    has_budget = bool(re.search(
        r"\b(?:under|below|less than|up to|at most|no more than)\s+(?:₹|INR\s*|Rs\.?\s*)?[0-9]+",
        text, re.I,
    ))
    return has_budget and bool(re.search(r"\b(?:vegetarian|veg|allerg\w*|peanuts?)\b", text, re.I))


def current_turn_has_menu_result(messages: list[Any]) -> bool:
    """True only when the latest request has a correlated successful menu result."""
    results = _correlated_current_tool_results(messages)
    return bool(results and results[-1][0] == "get_menu" and _current_menu_results(messages))


def _verified_current_cart_snapshot(messages: list[Any]) -> dict[str, Any] | None:
    """Read one correlated successful current-turn Commerce cart snapshot."""
    start = max((index for index, message in enumerate(messages)
                 if getattr(message, "type", None) == "human"), default=-1)
    calls: dict[str, str] = {}
    for message in messages[start + 1:]:
        if getattr(message, "type", None) != "ai":
            continue
        for call in getattr(message, "tool_calls", None) or []:
            if (isinstance(call, dict) and call.get("name") in {"view_cart", "add_to_cart"}
                    and isinstance(call.get("id"), str)):
                calls[call["id"]] = call["name"]
    results = [message for message in messages[start + 1:]
               if getattr(message, "type", None) == "tool"
               and getattr(message, "status", "success") != "error"
               and getattr(message, "tool_call_id", None) in calls
               and getattr(message, "name", None) == calls[getattr(message, "tool_call_id", None)]]
    if len(results) != 1:
        return None
    payload = _tool_payload(results[0])
    if payload is None or payload.get("status") != "active" or not isinstance(payload.get("items"), list):
        return None
    subtotal = _decimal_or_none(payload.get("subtotal"))
    if subtotal is None:
        return None
    quantity = 0
    computed_total = Decimal("0")
    items: list[dict[str, Any]] = []
    for item in payload["items"]:
        if (not isinstance(item, dict) or not isinstance(item.get("dish_id"), str)
                or not _DISH_ID.fullmatch(item["dish_id"])
                or isinstance(item.get("quantity"), bool) or not isinstance(item.get("quantity"), int)
                or item["quantity"] < 1):
            return None
        unit_price = _decimal_or_none(item.get("unit_price"))
        if unit_price is None:
            return None
        quantity += item["quantity"]
        computed_total += unit_price * item["quantity"]
        items.append({"dish_id": item["dish_id"], "quantity": item["quantity"], "unit_price": unit_price})
    if computed_total != subtotal:
        return None
    return {"subtotal": subtotal, "quantity": quantity, "items": tuple(items),
            "restaurant_id": payload.get("restaurant_id")}


def confirmed_cart_update_summary(messages: list[Any]) -> str | None:
    """Summarize one successful current-turn add using menu and Commerce facts."""
    start = max((index for index, message in enumerate(messages)
                 if getattr(message, "type", None) == "human"), default=-1)
    calls: dict[str, dict[str, Any]] = {}
    for message in messages[start + 1:]:
        if getattr(message, "type", None) != "ai":
            continue
        for call in getattr(message, "tool_calls", None) or []:
            if (isinstance(call, dict) and call.get("name") == "add_to_cart"
                    and isinstance(call.get("id"), str) and isinstance(call.get("args"), dict)):
                calls[call["id"]] = call["args"]
    if len(calls) != 1:
        return None
    call_id, args = next(iter(calls.items()))
    dish_id, requested_quantity = args.get("dish_id"), args.get("quantity")
    if (not isinstance(dish_id, str) or not _DISH_ID.fullmatch(dish_id)
            or isinstance(requested_quantity, bool) or not isinstance(requested_quantity, int)
            or requested_quantity < 1):
        return None
    results = [message for message in messages[start + 1:]
               if getattr(message, "type", None) == "tool"
               and getattr(message, "tool_call_id", None) == call_id
               and getattr(message, "name", None) == "add_to_cart"
               and getattr(message, "status", "success") != "error"]
    if len(results) != 1:
        return None
    payload = _tool_payload(results[0])
    if payload is None or payload.get("status") != "active":
        return None
    dish = next((item for item in verified_menu_evidence(messages) if item["id"] == dish_id), None)
    if dish is None or payload.get("restaurant_id") != dish["restaurant_id"]:
        return None
    items = payload.get("items")
    if not isinstance(items, list):
        return None
    matching = [item for item in items if isinstance(item, dict) and item.get("dish_id") == dish_id]
    if len(matching) != 1:
        return None
    item = matching[0]
    quantity, unit_price = item.get("quantity"), _decimal_or_none(item.get("unit_price"))
    subtotal = _decimal_or_none(payload.get("subtotal"))
    if (isinstance(quantity, bool) or not isinstance(quantity, int) or quantity < requested_quantity
            or unit_price is None or dish["price"] is None or unit_price != dish["price"] or subtotal is None):
        return None
    return (f"Commerce confirmed the cart update completed. The cart now has {quantity} \u00d7 {dish['name']}; "
            f"the current subtotal is \u20b9{subtotal:.2f} INR.")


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
    return any(
        match.group(1).split(maxsplit=1)[0].casefold() not in _NON_DISH_CONTINUATIONS
        for match in _UNMATCHED_LIST_ITEM.finditer(remainder)
    )


def grounding_issue(text: str, messages: list[Any]) -> str | None:
    """Return a safe reason code when assistant catalogue claims lack evidence."""
    evidence = verified_menu_evidence(messages)
    restaurants = verified_restaurant_evidence(messages)
    dishes = tuple(evidence)
    current_tools = _current_turn_tool_results(messages)
    cart_snapshot = _verified_current_cart_snapshot(messages)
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
        if not mentioned and "view_cart" in current_tools and cart_snapshot is not None \
                and re.search(r"\bcart\b", sentence, re.I):
            if _ALLERGEN_CLAIM.search(sentence):
                return "unknown_allergen_claim"
            if re.search(r"\bvegetarian\b|\bveg(?:etarian)?[- ]friendly\b", sentence, re.I):
                by_id = {item["id"]: item for item in dishes}
                if any(item["dish_id"] not in by_id or by_id[item["dish_id"]]["veg_type"] != "veg"
                       for item in cart_snapshot["items"]):
                    return "unsupported_diet_claim"
            if re.search(r"\bjain(?:[- ]friendly|[- ]compatible)?\b", sentence, re.I):
                by_id = {item["id"]: item for item in dishes}
                if any(item["dish_id"] not in by_id or by_id[item["dish_id"]]["jain_friendly"] is not True
                       for item in cart_snapshot["items"]):
                    return "unsupported_diet_claim"
            amounts = [Decimal(match.group("currency_amount") or match.group("word_amount"))
                       for match in _PRICE.finditer(sentence)]
            amounts.extend(Decimal(match.group(1)) for match in _BARE_PRICE_CLAIM.finditer(sentence))
            if amounts and any(amount != cart_snapshot["subtotal"] for amount in amounts):
                return "unsupported_price_claim"
            quantity_match = re.search(
                r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
                r"(?:items?|dishes?|bowls?|plates?|orders?)\b", sentence, re.I,
            )
            if quantity_match:
                quantity_values = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                                   "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
                raw_quantity = quantity_match.group(1).casefold()
                reported_quantity = int(raw_quantity) if raw_quantity.isdigit() else quantity_values[raw_quantity]
                if reported_quantity != cart_snapshot["quantity"]:
                    return "unsupported_cart_claim"
            continue
        if (_claim_has_unknown_entity(sentence, known_names)
                or _claim_has_unmatched_list_item(sentence, known_names)):
            return "unsupported_dish_claim"
        if not mentioned and not known_restaurant_mentioned:
            # A generic discovery summary is grounded by a successful current-turn
            # search result; it does not need dish-level menu evidence or a restaurant
            # name repeated in the sentence.
            restaurant_sentence = bool(re.search(r"\brestaurants?\b", sentence, re.I))
            if restaurant_sentence and "search_restaurants" in current_tools and restaurants:
                if re.search(r"\b(?:jain|allerg|peanut|dairy|gluten)\b", sentence, re.I):
                    return "unsupported_diet_claim"
                if re.search(r"\bvegetarian\b|\bveg(?:etarian)?[- ]friendly\b", sentence, re.I):
                    if not all(item["veg_available"] is True for item in restaurants):
                        return "unsupported_diet_claim"
                if has_price_claim:
                    return "unsupported_price_claim"
                continue
            # A generic menu introduction is allowed only after a successful current
            # menu result. Any numerical item claim still needs a named dish below.
            if re.search(r"\bmenu\b", sentence, re.I) and "get_menu" in current_tools and dishes:
                listed_item = re.search(
                    r"\bmenu\s+(?:includes?|has|lists?)\s+(?:the\s+)?"
                    r"([a-z][a-z0-9'\u2019-]*(?:\s+[a-z][a-z0-9'\u2019-]*){1,5})",
                    sentence, re.I,
                )
                if listed_item and not any(_contains_name(listed_item.group(1), item["name"]) for item in dishes):
                    return "unsupported_dish_claim"
                if has_price_claim or _PREP_TIME.search(sentence):
                    return "unsupported_price_claim" if has_price_claim else "unsupported_preparation_claim"
                if re.search(r"\bvegetarian\b|\bveg(?:etarian)?[- ]friendly\b", sentence, re.I):
                    if any(item["veg_type"] != "veg" for item in dishes):
                        return "unsupported_diet_claim"
                if re.search(r"\bjain(?:[- ]friendly|[- ]compatible)?\b", sentence, re.I):
                    if any(item["jain_friendly"] is not True for item in dishes):
                        return "unsupported_diet_claim"
                if _ALLERGEN_CLAIM.search(sentence):
                    return "unknown_allergen_claim"
                continue
            if has_price_claim:
                return "unsupported_price_claim"
            if _ALLERGEN_CLAIM.search(sentence):
                return "unknown_allergen_claim"
            if re.search(r"\b(?:mild|spicy|not spicy|low spice|spice\s+level)\b", sentence, re.I):
                return "unsupported_spice_claim"
            return "unsupported_dish_claim"
        if not mentioned and "get_menu" in current_tools and re.search(r"\bmenu\b", sentence, re.I):
            if has_price_claim or _PREP_TIME.search(sentence):
                return "unsupported_price_claim" if has_price_claim else "unsupported_preparation_claim"
            if re.search(r"\bvegetarian\b|\bveg(?:etarian)?[- ]friendly\b", sentence, re.I):
                if not dishes or any(item["veg_type"] != "veg" for item in dishes):
                    return "unsupported_diet_claim"
            if re.search(r"\bjain(?:[- ]friendly|[- ]compatible)?\b", sentence, re.I):
                if not dishes or any(item["jain_friendly"] is not True for item in dishes):
                    return "unsupported_diet_claim"
            if _ALLERGEN_CLAIM.search(sentence):
                return "unknown_allergen_claim"
            continue
        if not mentioned:
            vegetarian_claim = re.search(r"\bvegetarian\b|\bveg(?:etarian)?[- ]friendly\b", sentence, re.I)
            if vegetarian_claim and restaurant_matches:
                if all(item["veg_available"] is True for item in restaurant_matches):
                    continue
                return "unsupported_diet_claim"
            return "unsupported_dish_claim"

        dish_spans: list[tuple[dict[str, Any], int, int]] = []
        for item in mentioned:
            for form in _name_forms(item["name"]):
                match = re.search(rf"(?<!\w){re.escape(form)}(?!\w)", sentence, re.I)
                if match:
                    dish_spans.append((item, match.start(), match.end()))
                    break

        def nearest_dish(position: int) -> dict[str, Any]:
            # In ordinary catalogue prose, a fact follows its dish name. Prefer
            # the closest preceding dish; only use a following dish when the fact
            # is written before its subject.
            preceding = [found for found in dish_spans if found[2] <= position]
            if preceding:
                return max(preceding, key=lambda found: found[2])[0]
            return min(dish_spans, key=lambda found: found[1])[0]

        price_mentions = list(_PRICE.finditer(sentence))
        prices = [(Decimal(match.group("currency_amount") or match.group("word_amount")), match.start())
                  for match in price_mentions]
        prices.extend((Decimal(match.group(1)), match.start()) for match in _BARE_PRICE_CLAIM.finditer(sentence))
        if prices and any(nearest_dish(position)["price"] is None or price != nearest_dish(position)["price"]
                          for price, position in prices):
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
        prep_times = [(int(match.group(1)), match.start()) for match in _PREP_TIME.finditer(sentence)]
        if prep_times and any(nearest_dish(position)["prep_minutes"] is None
                              or minutes != nearest_dish(position)["prep_minutes"]
                              for minutes, position in prep_times):
            return "unsupported_preparation_claim"
    return None


GROUNDING_FALLBACK = (
    "I can only confirm dish details returned by the verified restaurant menu. "
    "Please review a retrieved menu or ask about one of its listed dishes."
)
