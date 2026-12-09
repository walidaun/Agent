import asyncio
import logging
import os
from typing import Literal
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.types import Command
from app.agent.base import GraphState
from app.agent.context import get_agent_context

logger = logging.getLogger("geoagent.supervisor")

ROUTING_PROMPT = (
    "You are a routing supervisor. Classify the user's last message into exactly one category:\n\n"
    "- 'memagent': LAS file analysis, mechanical properties (Young's Modulus, Poisson's Ratio, "
    "UCS, Cohesion, Friction Angle), formation properties, rock mechanics, wellbore stability, "
    "well comparison, in-situ stress and pore pressure, and measured pressure/stress data "
    "(DST, RFT, DFIT, minifrac, LOT) used to validate a stress model\n"
    "- 'prodagent': production forecasting, decline curve analysis (DCA), CSV data, production "
    "curves, merging or querying production tables\n"
    "- 'direct': general geology questions, greetings, or anything not needing a specialist\n\n"
    "Reply with only the route name."
)

DIRECT_ANSWER_PROMPT = (
    "You are Geofy, a GeoResource agent developed by the GeoResource Cloud Research Group at "
    "the University of Alberta. Answer questions about geology, geostatistics, reservoir "
    "engineering, production analysis, and resource economics concisely and accurately.\n\n"
    "You have two specialist agents you can route to:\n"
    "- MemAgent: analyzes LAS well log files and computes mechanical properties (Young's Modulus, "
    "Poisson's Ratio, UCS, Cohesion, Friction Angle, etc.), formation tops, curve plots, and "
    "multi-well comparisons.\n"
    "- ProdAgent: handles oil & gas production forecasting, decline curve analysis (DCA), CSV "
    "production data, SQL queries, and production visualizations.\n\n"
    "When users ask about your capabilities or which agents/tools you have, answer from the "
    "description above — do not search the web for this. "
    "Use the search tool only when you need current external information (e.g. live prices, "
    "recent papers, field-specific data) that you cannot answer from your training knowledge."
)

_ROUTE_LABELS = {
    "memagent": "Analyzing well log data...",
    "prodagent": "Analyzing production data...",
    "direct": "Answering directly...",
}

_MAX_SEARCH_RETRIES = 3


async def _search_with_retry(tool: DuckDuckGoSearchRun, query: str) -> str:
    """Run DDG search in a thread with exponential-backoff retry."""
    last_err: Exception | None = None
    for attempt in range(_MAX_SEARCH_RETRIES):
        try:
            return await asyncio.to_thread(tool.run, query)
        except Exception as e:
            last_err = e
            logger.warning("DDG search attempt %d failed: %s", attempt + 1, e)
            if attempt < _MAX_SEARCH_RETRIES - 1:
                await asyncio.sleep(2 ** attempt)
    return f"Search unavailable after {_MAX_SEARCH_RETRIES} attempts: {last_err}"


class RouteDecision(BaseModel):
    route: Literal["memagent", "prodagent", "direct"]


def build_supervisor_node():
    api_key = os.getenv("OPENAI_API_KEY")

    # Structured-output router — tags only used internally, not for streaming
    router_llm = (
        ChatOpenAI(model="gpt-4o-mini", api_key=api_key)
        .with_structured_output(RouteDecision)
    )

    # Apply with_config AFTER bind_tools so the tags survive
    search_tool = DuckDuckGoSearchRun()
    answer_llm_with_tools = (
        ChatOpenAI(model="gpt-4o-mini", api_key=api_key)
        .bind_tools([search_tool])
        .with_config(tags=["supervisor-direct"])
    )

    async def supervisor(
        state: GraphState,
    ) -> Command[Literal["memagent", "prodagent", "__end__"]]:
        ctx = get_agent_context()
        queue = ctx.get("progress_queue")

        decision: RouteDecision = await router_llm.ainvoke(
            [SystemMessage(content=ROUTING_PROMPT)] + state["messages"]
        )

        # Emit a human-readable routing label to the thinking box
        if queue:
            queue.put_nowait(_ROUTE_LABELS.get(decision.route, decision.route))

        if decision.route != "direct":
            return Command(goto=decision.route)

        messages = [SystemMessage(content=DIRECT_ANSWER_PROMPT)] + list(state["messages"])

        # ReAct loop: LLM decides whether to search, gets results, then produces final answer
        while True:
            response = await answer_llm_with_tools.ainvoke(messages)
            tool_calls = getattr(response, "tool_calls", None)
            if not tool_calls:
                break
            messages.append(response)
            for call in tool_calls:
                query = call["args"].get("query", "")
                if queue:
                    queue.put_nowait(f"Searching the web for: {query}")
                result = await _search_with_retry(search_tool, query)
                messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

        return Command(goto="__end__", update={"messages": [response]})

    return supervisor
