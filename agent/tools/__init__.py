"""Central registry of LangChain-compatible Twiggy Genie MCP tools."""

from agent.tools.cart import add_to_cart, view_cart
from agent.tools.menu import get_menu
from agent.tools.orders import cancel_order, place_order, preview_order, track_order
from agent.tools.restaurants import search_restaurants

AGENT_TOOLS = [
    search_restaurants,
    get_menu,
    add_to_cart,
    view_cart,
    preview_order,
    place_order,
    track_order,
    cancel_order,
]
"""Ordered tool collection to pass to a future LangGraph ToolNode/model."""

__all__ = [
    "AGENT_TOOLS",
    "search_restaurants",
    "get_menu",
    "add_to_cart",
    "view_cart",
    "preview_order",
    "place_order",
    "track_order",
    "cancel_order",
]
