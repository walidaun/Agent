from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages


class GraphState(TypedDict):
    """Shared state for the unified routing graph."""
    messages: Annotated[list, add_messages]
