import importlib
import pkgutil
import app.agent as agent_pkg
from langgraph.graph import StateGraph, START, END
from app.agent.base import GraphState
from app.agent.supervisor import build_supervisor_node


def discover_agents() -> list[dict]:
    """Scan app/agent/ subpackages for modules exposing AGENT_NAME + build_node."""
    agents = []
    for _, module_name, ispkg in pkgutil.iter_modules(agent_pkg.__path__):
        if not ispkg:
            continue
        try:
            mod = importlib.import_module(f"app.agent.{module_name}.agent")
            if hasattr(mod, "AGENT_NAME") and hasattr(mod, "build_node"):
                agents.append({
                    "name": mod.AGENT_NAME,
                    "description": getattr(mod, "AGENT_DESCRIPTION", ""),
                    "keywords": getattr(mod, "ROUTE_KEYWORDS", []),
                    "build_node": mod.build_node,
                })
        except Exception:
            continue
    return agents


def build_unified_graph():
    agents = discover_agents()
    builder = StateGraph(GraphState)
    builder.add_node("supervisor", build_supervisor_node())
    for agent in agents:
        builder.add_node(agent["name"], agent["build_node"]())
        builder.add_edge(agent["name"], END)
    builder.add_edge(START, "supervisor")
    return builder.compile()
