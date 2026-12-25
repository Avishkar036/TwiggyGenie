from __future__ import annotations

import asyncio
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.graph import BLOCKED_TOOLS, CHAT_TOOL_NAMES, EXECUTABLE_TOOLS, GRAPH_RECURSION_LIMIT, create_agent_graph


class FakeChatModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.bound = None
        self.configs = []
        self.inputs = []

    def bind_tools(self, tools):
        self.bound = list(tools)
        return self

    async def ainvoke(self, messages, config=None):
        self.configs.append(config)
        self.inputs.append(messages)
        return self.responses.pop(0)


def test_graph_binds_exact_explicit_chat_tool_allowlist():
    model = FakeChatModel([AIMessage(content="ready")])
    graph = create_agent_graph(model=model)
    assert tuple(tool.name for tool in model.bound) == CHAT_TOOL_NAMES
    assert tuple(tool.name for tool in EXECUTABLE_TOOLS) == CHAT_TOOL_NAMES
    assert BLOCKED_TOOLS == {"track_order", "place_order", "cancel_order"}
    assert graph is not None


@pytest.mark.anyio
async def test_graph_returns_normal_model_reply_without_tool_call():
    model = FakeChatModel([AIMessage(content="What city should I search in?")])
    graph = create_agent_graph(model=model)
    result = await graph.ainvoke({"messages": [HumanMessage(content="Help me find food")]})
    assert result["messages"][-1].content == "Which city should I search in?"


@pytest.mark.anyio
async def test_graph_routes_toolcall_and_preserves_toolmessage_linkage(monkeypatch):
    from agent.tools import restaurants

    calls = []
    async def fake_call(url, token, name, arguments):
        calls.append((token, name, arguments))
        return SimpleNamespace(is_error=False, structured_content=[{
            "id": "R001", "name": "Leaf", "city": "Bengaluru", "cuisine": "South Indian",
            "description": "untrusted", "lat": "13.1", "lng": "77.2", "rating": "4.5",
            "open_hours": "10-22", "is_open": True, "price_band": 2,
        }], content=[])
    monkeypatch.setattr(restaurants, "call_mcp_tool", fake_call)
    model = FakeChatModel([
        AIMessage(content="", tool_calls=[{"type": "tool_call", "name": "search_restaurants",
                                            "args": {"city": "Bengaluru"}, "id": "find-1"}]),
        AIMessage(content="I found Leaf in Bengaluru."),
    ])
    graph = create_agent_graph(model=model)
    result = await graph.ainvoke({"messages": [HumanMessage(content="Find a restaurant in Bengaluru")]}, config={
        "configurable": {"mcp_url": "http://localhost:8001/mcp", "authorization": "Bearer scoped-secret"}
    })
    tool_message = next(message for message in result["messages"] if isinstance(message, ToolMessage))
    assert tool_message.tool_call_id == "find-1"
    assert calls == [("Bearer scoped-secret", "search_restaurants", {"skip": 0, "limit": 20, "city": "Bengaluru"})]
    assert "scoped-secret" not in repr(result["messages"])
    assert model.configs == [None, None]
    assert result["messages"][-1].content == "I found Leaf in Bengaluru."


@pytest.mark.anyio
async def test_discovery_menu_and_cart_tools_remain_executable(monkeypatch):
    from agent.tools import cart, menu, restaurants

    calls = []
    restaurant = {
        "id": "R001", "name": "Leaf", "city": "Bengaluru", "cuisine": "South Indian",
        "description": "menu text", "lat": "13.1", "lng": "77.2", "rating": "4.5",
        "open_hours": "10-22", "is_open": True, "price_band": 2,
    }
    cart_response = {
        "id": str(uuid4()), "user_id": str(uuid4()), "restaurant_id": None,
        "status": "active", "version": 1, "items": [],
        "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z",
        "subtotal": "0", "validation_warnings": [],
    }

    async def fake_call(url, token, name, arguments):
        calls.append((token, name, arguments))
        if name == "get_menu":
            return SimpleNamespace(is_error=False, structured_content={"restaurant": restaurant, "dishes": []}, content=[])
        if name in {"view_cart", "add_to_cart"}:
            return SimpleNamespace(is_error=False, structured_content=cart_response, content=[])
        return SimpleNamespace(is_error=False, structured_content=[], content=[])

    monkeypatch.setattr(restaurants, "call_mcp_tool", fake_call)
    monkeypatch.setattr(menu, "call_mcp_tool", fake_call)
    monkeypatch.setattr(cart, "call_mcp_tool", fake_call)
    model = FakeChatModel([
        AIMessage(content="", tool_calls=[{"type": "tool_call", "name": "search_restaurants",
                                            "args": {"city": "Bengaluru"}, "id": "allowed-search"}]),
        AIMessage(content="", tool_calls=[{"type": "tool_call", "name": "get_menu",
                                            "args": {"restaurant_id": "R001"}, "id": "allowed-menu"}]),
        AIMessage(content="", tool_calls=[{"type": "tool_call", "name": "view_cart",
                                            "args": {}, "id": "allowed-view-cart"}]),
        AIMessage(content="", tool_calls=[{"type": "tool_call", "name": "add_to_cart",
                                            "args": {"dish_id": "D0001", "quantity": 1}, "id": "allowed-add-cart"}]),
        AIMessage(content="Discovery and cart tools completed."),
    ])
    result = await create_agent_graph(model=model).ainvoke(
        {"messages": [HumanMessage(content="Find food in Bengaluru")]},
        config={"configurable": {
            "mcp_url": "http://localhost:8001/mcp", "authorization": "Bearer chat-allowed",
            "trusted_selected_dish_ids": ["D0001"],
        }},
    )
    assert [name for _token, name, _args in calls] == [
        "search_restaurants", "get_menu", "view_cart", "add_to_cart"
    ]
    assert all(token == "Bearer chat-allowed" for token, _name, _args in calls)
    assert [message.tool_call_id for message in result["messages"] if isinstance(message, ToolMessage)] == [
        "allowed-search", "allowed-menu", "allowed-view-cart", "allowed-add-cart"
    ]
    assert result["messages"][-1].content == "Discovery and cart tools completed."


@pytest.mark.anyio
async def test_concurrent_graph_invocations_isolate_authentication(monkeypatch):
    from agent.tools import restaurants

    received = []
    async def fake_call(url, token, name, arguments):
        received.append(token)
        await asyncio.sleep(0.01 if token.endswith("alpha") else 0)
        restaurant_id = "R001" if token.endswith("alpha") else "R002"
        return SimpleNamespace(is_error=False, structured_content=[{
            "id": restaurant_id, "name": token.rsplit(" ", 1)[-1], "city": "Test", "cuisine": "Test",
            "description": "", "lat": "1", "lng": "2", "rating": "4", "open_hours": "all day",
            "is_open": True, "price_band": 1,
        }], content=[])
    monkeypatch.setattr(restaurants, "call_mcp_tool", fake_call)
    class PerInvocationFake(FakeChatModel):
        async def ainvoke(self, messages, config=None):
            self.configs.append(config)
            if any(isinstance(message, ToolMessage) for message in messages):
                return AIMessage(content=messages[-1].content)
            human = next(message.content for message in messages if isinstance(message, HumanMessage))
            call_id = "a" if human == "alpha" else "b"
            return AIMessage(content="", tool_calls=[{"type": "tool_call", "name": "search_restaurants",
                                                        "args": {}, "id": call_id}])
    model = PerInvocationFake([])
    graph = create_agent_graph(model=model)
    async def run(token):
        return await graph.ainvoke({"messages": [HumanMessage(content=token.removeprefix("Bearer "))]}, config={
            "configurable": {"mcp_url": "http://localhost:8001/mcp", "authorization": token}
        })
    alpha, beta = await asyncio.gather(run("Bearer alpha"), run("Bearer beta"))
    assert sorted(received) == ["Bearer alpha", "Bearer beta"]
    assert "R001" in str(alpha["messages"]) and "alpha" in alpha["messages"][-1].content
    assert "R002" in str(beta["messages"]) and "beta" in beta["messages"][-1].content


def test_graph_keeps_tracking_in_central_registry_but_not_chat_allowlist():
    from agent.tools import AGENT_TOOLS
    assert {tool.name for tool in AGENT_TOOLS} == {tool.name for tool in EXECUTABLE_TOOLS} | BLOCKED_TOOLS
    assert len(AGENT_TOOLS) == 8
    assert "track_order" in {tool.name for tool in AGENT_TOOLS}
    assert "track_order" not in CHAT_TOOL_NAMES


@pytest.mark.anyio
@pytest.mark.parametrize("blocked_name", ["track_order", "place_order", "cancel_order"])
async def test_injected_forbidden_tool_call_never_reaches_mcp(monkeypatch, blocked_name):
    from agent.tools import orders, restaurants
    calls = []
    async def fake_call(*args):
        calls.append(args)
        return SimpleNamespace(is_error=False, structured_content=[], content=[])
    if blocked_name == "track_order":
        monkeypatch.setattr(orders, "call_mcp_tool", fake_call)
    else:
        monkeypatch.setattr(restaurants, "call_mcp_tool", fake_call)
    model = FakeChatModel([
        AIMessage(content="", tool_calls=[{"type": "tool_call", "name": blocked_name,
                                            "args": {"order_id": "00000000-0000-0000-0000-000000000001"}, "id": "blocked"}]),
        AIMessage(content="That action is not available."),
    ])
    result = await create_agent_graph(model=model).ainvoke({"messages": [HumanMessage(content="try it")]}, config={
        "configurable": {"mcp_url": "http://localhost:8001/mcp", "authorization": "Bearer private"}
    })
    tool_message = next(message for message in result["messages"] if isinstance(message, ToolMessage))
    assert tool_message.tool_call_id == "blocked" and "error" in tool_message.content.lower()
    assert not calls


@pytest.mark.anyio
async def test_nested_credentials_in_all_config_fields_do_not_reach_model():
    sentinel = "Bearer nested-secret"
    model = FakeChatModel([AIMessage(content="safe")])
    graph = create_agent_graph(model=model)
    config = {"configurable": {"authorization": sentinel, "mcp_url": "https://secret-host/mcp",
                               "nested": {"authorization": sentinel}},
              "metadata": {"anything": {"token": sentinel}}, "tags": [sentinel],
              "callbacks": []}
    await graph.ainvoke({"messages": [HumanMessage(content="search") ]}, config=config)
    assert model.configs == [None]


@pytest.mark.anyio
async def test_multiple_sequential_tool_rounds_complete(monkeypatch):
    from agent.tools import restaurants
    calls = []
    async def fake_call(*args):
        calls.append(args)
        return SimpleNamespace(is_error=False, structured_content=[], content=[])
    monkeypatch.setattr(restaurants, "call_mcp_tool", fake_call)
    model = FakeChatModel([
        AIMessage(content="", tool_calls=[{"type": "tool_call", "name": "search_restaurants", "args": {}, "id": "round-1"}]),
        AIMessage(content="", tool_calls=[{"type": "tool_call", "name": "search_restaurants", "args": {}, "id": "round-2"}]),
        AIMessage(content="finished"),
    ])
    result = await create_agent_graph(model=model).ainvoke({"messages": [HumanMessage(content="search twice")]}, config={
        "configurable": {"mcp_url": "http://localhost:8001/mcp", "authorization": "Bearer multi"}
    })
    links = [message.tool_call_id for message in result["messages"] if isinstance(message, ToolMessage)]
    assert links == ["round-1", "round-2"] and len(calls) == 2
    assert result["messages"][-1].content == "finished"


@pytest.mark.anyio
async def test_repeated_tool_calls_stop_at_application_recursion_limit(monkeypatch):
    from langgraph.errors import GraphRecursionError
    from agent.tools import restaurants
    calls = 0
    async def fake_call(*args):
        nonlocal calls
        calls += 1
        return SimpleNamespace(is_error=False, structured_content=[], content=[])
    monkeypatch.setattr(restaurants, "call_mcp_tool", fake_call)
    class RepeatingModel(FakeChatModel):
        async def ainvoke(self, messages, config=None):
            self.configs.append(config)
            return AIMessage(content="", tool_calls=[{"type": "tool_call", "name": "search_restaurants",
                                                        "args": {}, "id": f"loop-{len(self.configs)}"}])
    graph = create_agent_graph(model=RepeatingModel([]))
    with pytest.raises(GraphRecursionError):
        await graph.ainvoke({"messages": [HumanMessage(content="loop")]}, config={"recursion_limit": 999})
    assert calls <= GRAPH_RECURSION_LIMIT // 2 + 1
    assert not hasattr(graph, "astream")
    assert not hasattr(graph, "stream")
    assert not hasattr(graph, "_compiled_graph")
    assert not hasattr(graph, "compiled_graph")


@pytest.mark.anyio
async def test_malformed_tool_arguments_never_reach_mcp(monkeypatch):
    from agent.tools import restaurants
    calls = []
    async def fake_call(*args):
        calls.append(args)
        return SimpleNamespace(is_error=False, structured_content=[], content=[])
    monkeypatch.setattr(restaurants, "call_mcp_tool", fake_call)
    model = FakeChatModel([
        AIMessage(content="", tool_calls=[{"type": "tool_call", "name": "search_restaurants",
                                            "args": {"user_id": "attacker", "city": "Paris"}, "id": "bad-args"}]),
        AIMessage(content="The request could not be completed."),
    ])
    result = await create_agent_graph(model=model).ainvoke({"messages": [HumanMessage(content="search")]}, config={
        "configurable": {"mcp_url": "http://localhost:8001/mcp", "authorization": "Bearer safe"}
    })
    tool_message = next(message for message in result["messages"] if isinstance(message, ToolMessage))
    assert tool_message.tool_call_id == "bad-args" and "error" in tool_message.content.lower()
    assert not calls


def test_streaming_and_compiled_graph_access_are_not_public():
    graph = create_agent_graph(model=FakeChatModel([AIMessage(content="ok")]))
    assert callable(graph.invoke) and callable(graph.ainvoke)
    assert not hasattr(graph, "stream") and not hasattr(graph, "astream")
    assert not hasattr(graph, "_compiled_graph") and not hasattr(graph, "compiled_graph")

@pytest.mark.anyio
async def test_city_clarification_continues_existing_request(monkeypatch):
    from agent.tools import restaurants
    calls=[]
    async def fake_call(url, token, name, args):
        calls.append(args)
        return SimpleNamespace(is_error=False, structured_content=[], content=[])
    monkeypatch.setattr(restaurants, "call_mcp_tool", fake_call)
    model=FakeChatModel([
        AIMessage(content="", tool_calls=[{"type":"tool_call","name":"search_restaurants","args":{"city":"Pune"},"id":"city-search"}]),
        AIMessage(content="Search completed."),
    ])
    graph=create_agent_graph(model=model)
    first=await graph.ainvoke({"messages":[HumanMessage(content="I want pizza.")],
        "current_user_intent":"restaurant_search", "known_request_details":{"veg_available":True},
        "missing_required_information":["city"], "conversation_stage":"gathering"}, config={
        "configurable":{"mcp_url":"http://localhost:8001/mcp","authorization":"Bearer one"}})
    assert first["conversation_stage"]=="clarification"
    assert first["pending_clarification_question"]=="Which city should I search in?"
    continued=await graph.ainvoke({**first,"messages":[*first["messages"],HumanMessage(content="Pune")]},config={
        "configurable":{"mcp_url":"http://localhost:8001/mcp","authorization":"Bearer one"}})
    assert calls==[{"skip":0,"limit":20,"city":"Pune"}]
    assert continued["conversation_stage"]=="responding"
    human_turns=[m.content for m in model.inputs[0] if isinstance(m,HumanMessage)]
    assert human_turns==["I want pizza.","Pune"]
    assert continued["known_request_details"]["city"]=="Pune"


@pytest.mark.anyio
@pytest.mark.parametrize("intent,question,missing", [
    ("add_to_cart","Which dish do you mean?",["dish_id"]),
    ("preview_order","What are the delivery coordinates?",["delivery_latitude","delivery_longitude"]),
])
async def test_ambiguous_dish_or_missing_coordinates_get_clarification(intent,question,missing):
    model=FakeChatModel([AIMessage(content=question)])
    graph=create_agent_graph(model=model)
    result=await graph.ainvoke({"messages":[HumanMessage(content="Please do that")],
        "current_user_intent":intent,"known_request_details":{},"missing_required_information":missing,
        "conversation_stage":"gathering"})
    assert result["conversation_stage"]=="clarification"
    assert result["pending_clarification_question"]==question
    assert result["known_request_details"]=={}

@pytest.mark.anyio
async def test_concurrent_conversation_state_does_not_cross_users():
    class EchoContextModel(FakeChatModel):
        async def ainvoke(self,messages,config=None):
            self.configs.append(config)
            user=next(message.content for message in reversed(messages) if isinstance(message,HumanMessage))
            return AIMessage(content=f"Reply for {user}")
    graph=create_agent_graph(model=EchoContextModel([]))
    async def run(user,city):
        return await graph.ainvoke({"messages":[HumanMessage(content=user)],
            "current_user_intent":"restaurant_search","known_request_details":{"city":city},
            "missing_required_information":[],"conversation_stage":"gathering"},config={
            "configurable":{"mcp_url":"http://localhost:8001/mcp","authorization":f"Bearer {user}"}})
    first,second=await asyncio.gather(run("Alice","Pune"),run("Bob","Jaipur"))
    assert first["known_request_details"]=={"city":"Pune"}
    assert second["known_request_details"]=={"city":"Jaipur"}
    assert first["messages"][-1].content=="Reply for Alice"
    assert second["messages"][-1].content=="Reply for Bob"


@pytest.mark.anyio
async def test_unsupported_city_reply_keeps_one_clarification():
    model=FakeChatModel([AIMessage(content="unused")])
    graph=create_agent_graph(model=model)
    first=await graph.ainvoke({"messages":[HumanMessage(content="I want pizza.")]})
    second=await graph.ainvoke({**first,"messages":[*first["messages"],HumanMessage(content="Atlantis")]})
    assert second["messages"][-1].content=="Which supported city should I search in?"
    assert second["pending_clarification_question"]==second["messages"][-1].content
    assert [m.content for m in second["messages"] if isinstance(m,HumanMessage)]==["I want pizza.","Atlantis"]


@pytest.mark.anyio
async def test_server_supported_city_config_controls_detection_and_explicit_city_wins(monkeypatch):
    from agent.tools import restaurants

    calls = []
    async def fake_call(_url, _token, _name, arguments):
        calls.append(arguments)
        return SimpleNamespace(is_error=False, structured_content=[], content=[])
    monkeypatch.setattr(restaurants, "call_mcp_tool", fake_call)
    model = FakeChatModel([
        AIMessage(content="", tool_calls=[{"type": "tool_call", "name": "search_restaurants",
                                           "args": {"city": "Jaipur"}, "id": "custom-city"}]),
        AIMessage(content="Searching in Jaipur."),
    ])
    result = await create_agent_graph(model=model).ainvoke(
        {"messages": [HumanMessage(content="Find pizza in Jaipur")]},
        config={"configurable": {"mcp_url": "http://localhost:8001/mcp", "authorization": "Bearer custom",
                                 "trusted_profile_city": "Mumbai", "supported_cities": ("Jaipur", "Mumbai")}},
    )
    assert calls == [{"skip": 0, "limit": 20, "city": "Jaipur"}]
    assert result["messages"][-1].content == "Searching in Jaipur."


@pytest.mark.anyio
async def test_custom_supported_city_list_governs_clarification_continuation():
    model = FakeChatModel([AIMessage(content="unused")])
    graph = create_agent_graph(model=model)
    config = {"configurable": {"supported_cities": ("Jaipur",)}}
    first = await graph.ainvoke({"messages": [HumanMessage(content="I want pizza")]}, config=config)
    assert first["messages"][-1].content == "Which city should I search in?"
    continued = await graph.ainvoke(
        {**first, "messages": [*first["messages"], HumanMessage(content="Pune")]}, config=config
    )
    assert continued["messages"][-1].content == "Which supported city should I search in?"
    assert [message.content for message in continued["messages"] if isinstance(message, HumanMessage)] == [
        "I want pizza", "Pune"
    ]
    assert model.inputs == []


@pytest.mark.anyio
@pytest.mark.parametrize("cities", [[], "Jaipur", ("Jaipur", " "), ("Jaipur", "jaipur")])
async def test_malformed_supported_city_invocation_config_fails_closed(cities):
    graph = create_agent_graph(model=FakeChatModel([AIMessage(content="unused")]))
    with pytest.raises(ValueError, match="Supported-city invocation configuration is invalid"):
        await graph.ainvoke(
            {"messages": [HumanMessage(content="Find a restaurant")]},
            config={"configurable": {"supported_cities": cities}},
        )

@pytest.mark.anyio
@pytest.mark.parametrize("trusted,model_coords,state_coords,expected", [
    (None,(1,2),(1,2),False),
    ({"latitude":3,"longitude":4},(1,2),None,False),
    ({"latitude":3,"longitude":4},(3,4),None,True),
    (None,(3,4),{"latitude":3,"longitude":4},False),
    ({"latitude":"NaN","longitude":4},(3,4),None,False),
])
async def test_preview_coordinate_provenance_fail_closed(monkeypatch,trusted,model_coords,state_coords,expected):
    from agent.tools import orders
    calls=[]
    async def fake_call(*args):
        calls.append(args)
        return SimpleNamespace(is_error=False,structured_content={
            "restaurant":{"id":"R1","name":"N","city":"C","cuisine":"x","description":"","lat":"1","lng":"2","rating":"4","open_hours":"all","is_open":True,"price_band":1},
            "items":[],"subtotal":"0","currency":"INR","requires_explicit_confirmation":False,
            "delivery_latitude":str(model_coords[0]),"delivery_longitude":str(model_coords[1]),
            "confirmation_id":None,"confirmation_expires_at":None},content=[])
    monkeypatch.setattr(orders,"call_mcp_tool",fake_call)
    model=FakeChatModel([AIMessage(content="",tool_calls=[{"type":"tool_call","name":"preview_order",
        "args":{"delivery_latitude":model_coords[0],"delivery_longitude":model_coords[1]},"id":"preview"}]),
        AIMessage(content="Please confirm your delivery location?")])
    config={"configurable":{"mcp_url":"http://localhost:8001/mcp","authorization":"Bearer preview"}}
    if trusted is not None: config["configurable"]["trusted_delivery_location"]=trusted
    state={"messages":[HumanMessage(content="Preview my cart") ]}
    if state_coords: state["trusted_delivery_location"]=state_coords
    result=await create_agent_graph(model=model).ainvoke(state,config=config)
    assert bool(calls)==expected
    if not expected: assert "Please confirm your delivery location?" in str(result["messages"])


@pytest.mark.anyio
@pytest.mark.parametrize("trusted,model_id,state_ids,expected", [
    ([],"D0001",None,False), (["D0001"],"D0001",None,True),
    ([],"D0001",["D0001"],False), ("D0001","D0001",None,False),
])
async def test_add_to_cart_requires_trusted_menu_selection(monkeypatch,trusted,model_id,state_ids,expected):
    from agent.tools import cart
    calls=[]
    async def fake_call(*args):
        calls.append(args)
        return SimpleNamespace(is_error=False,structured_content={"id":str(uuid4()),"user_id":str(uuid4()),
            "restaurant_id":"R001","status":"active","version":1,"items":[{"id":str(uuid4()),"dish_id":model_id,"quantity":1,"unit_price":"2"}],
            "created_at":"2026-01-01T00:00:00Z","updated_at":"2026-01-01T00:00:00Z","subtotal":"2","validation_warnings":[]},content=[])
    monkeypatch.setattr(cart,"call_mcp_tool",fake_call)
    model=FakeChatModel([AIMessage(content="",tool_calls=[{"type":"tool_call","name":"add_to_cart",
        "args":{"dish_id":model_id,"quantity":1},"id":"add"}]),AIMessage(content="Please select a listed dish?")])
    config={"configurable":{"mcp_url":"http://localhost:8001/mcp","authorization":"Bearer dish","trusted_selected_dish_ids":trusted}}
    state={"messages":[HumanMessage(content="Add this dish") ]}
    if state_ids is not None: state["trusted_selected_dish_ids"]=state_ids
    await create_agent_graph(model=model).ainvoke(state,config=config)
    assert bool(calls)==expected

@pytest.mark.anyio
async def test_concurrent_users_isolate_tokens_locations_dishes_results_and_history(monkeypatch):
    from agent.tools import cart, orders

    profiles={"A":{"token":"Bearer token-A","coords":(13.1,77.1),"dish":"D0001","restaurant":"R001"},
              "B":{"token":"Bearer token-B","coords":(19.1,72.1),"dish":"D0002","restaurant":"R002"}}
    calls=[]
    async def fake_call(url,token,name,args):
        user=next(key for key,value in profiles.items() if value["token"]==token)
        calls.append((user,token,name,args))
        await asyncio.sleep(.005 if user=="A" else 0)
        if name=="preview_order":
            return SimpleNamespace(is_error=False,structured_content={
                "restaurant":{"id":profiles[user]["restaurant"],"name":user,"city":"Test","cuisine":"Test","description":"",
                    "lat":"1","lng":"2","rating":"4","open_hours":"all","is_open":True,"price_band":1},
                "items":[],"subtotal":"0","currency":"INR","requires_explicit_confirmation":False,
                "delivery_latitude":str(args["delivery_latitude"]),"delivery_longitude":str(args["delivery_longitude"]),
                "confirmation_id":None,"confirmation_expires_at":None},content=[])
        return SimpleNamespace(is_error=False,structured_content={"id":str(uuid4()),"user_id":str(uuid4()),
            "restaurant_id":profiles[user]["restaurant"],"status":"active","version":1,
            "items":[{"id":str(uuid4()),"dish_id":args["dish_id"],"quantity":1,"unit_price":"2"}],
            "created_at":"2026-01-01T00:00:00Z","updated_at":"2026-01-01T00:00:00Z","subtotal":"2","validation_warnings":[]},content=[])
    monkeypatch.setattr(orders,"call_mcp_tool",fake_call)
    monkeypatch.setattr(cart,"call_mcp_tool",fake_call)

    class UserAwareModel(FakeChatModel):
        async def ainvoke(self,messages,config=None):
            self.configs.append(config)
            user=next(m.content for m in messages if isinstance(m,HumanMessage))
            profile=profiles[user]
            tool_messages=[m for m in messages if isinstance(m,ToolMessage)]
            n=len(tool_messages)
            if n==0:
                args={"delivery_latitude":profile["coords"][0],"delivery_longitude":profile["coords"][1]}
                return AIMessage(content="",tool_calls=[{"type":"tool_call","name":"preview_order","args":args,"id":f"{user}-preview"}])
            if n==1:
                return AIMessage(content="",tool_calls=[{"type":"tool_call","name":"add_to_cart","args":{"dish_id":profile["dish"],"quantity":1},"id":f"{user}-add"}])
            if n==2:
                other="B" if user=="A" else "A"
                return AIMessage(content="",tool_calls=[
                    {"type":"tool_call","name":"preview_order","args":{"delivery_latitude":profiles[other]["coords"][0],"delivery_longitude":profiles[other]["coords"][1]},"id":f"{user}-foreign-preview"},
                    {"type":"tool_call","name":"add_to_cart","args":{"dish_id":profiles[other]["dish"],"quantity":1},"id":f"{user}-foreign-add"}])
            return AIMessage(content=f"Done for {user}: {tool_messages[0].content} {tool_messages[1].content}")

    model=UserAwareModel([])
    graph=create_agent_graph(model=model)
    async def invoke(user):
        p=profiles[user]
        return await graph.ainvoke({"messages":[HumanMessage(content=user)],"trusted_delivery_location":p["coords"],"trusted_selected_dish_ids":[profiles["A" if user=="B" else "B"]["dish"]]},config={
            "configurable":{"mcp_url":"http://localhost:8001/mcp","authorization":p["token"],
                "trusted_delivery_location":{"latitude":p["coords"][0],"longitude":p["coords"][1]},
                "trusted_selected_dish_ids":[p["dish"]]}})
    a,b=await asyncio.gather(invoke("A"),invoke("B"))
    assert {(u,t,n) for u,t,n,_ in calls}=={("A","Bearer token-A","preview_order"),("A","Bearer token-A","add_to_cart"),
        ("B","Bearer token-B","preview_order"),("B","Bearer token-B","add_to_cart")}
    assert all(call[3].get("dish_id") != profiles["B" if call[0]=="A" else "A"]["dish"] for call in calls if call[2]=="add_to_cart")
    assert all((Decimal(call[3]["delivery_latitude"]),Decimal(call[3]["delivery_longitude"]))==tuple(Decimal(str(v)) for v in profiles[call[0]]["coords"]) for call in calls if call[2]=="preview_order")
    for user,result in (("A",a),("B",b)):
        tool_messages=[m for m in result["messages"] if isinstance(m,ToolMessage)]
        assert [m.tool_call_id for m in tool_messages]==[f"{user}-preview",f"{user}-add",f"{user}-foreign-preview",f"{user}-foreign-add"]
        assert "Please provide or verify" in tool_messages[2].content
        assert "Please select a dish" in tool_messages[3].content
        assert f"Done for {user}" in result["messages"][-1].content
        assert model.configs and all(value is None for value in model.configs)
