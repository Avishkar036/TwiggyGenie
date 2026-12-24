from agent.tools import AGENT_TOOLS


def test_all_eight_agent_tools_are_discoverable_with_unique_names():
    expected = {
        "search_restaurants",
        "get_menu",
        "add_to_cart",
        "view_cart",
        "preview_order",
        "place_order",
        "track_order",
        "cancel_order",
    }

    names = [tool.name for tool in AGENT_TOOLS]
    assert set(names) == expected
    assert len(names) == len(set(names)) == 8
