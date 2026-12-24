from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class SmokeState(TypedDict):
    message: str


def update_message(_state: SmokeState) -> dict[str, str]:
    return {"message": "LangGraph is working"}


def test_minimal_graph_runs() -> None:
    graph = StateGraph(SmokeState)
    graph.add_node("update_message", update_message)
    graph.add_edge(START, "update_message")
    graph.add_edge("update_message", END)
    app = graph.compile()

    result = app.invoke({"message": "initial message"})

    assert result["message"] == "LangGraph is working"
