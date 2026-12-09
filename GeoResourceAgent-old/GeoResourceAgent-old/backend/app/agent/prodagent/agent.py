"""
Production Agent: DCA, production curves, CSV tables, SQL — no RAG.
Uses src build_langgraph_toolbox and define_prod_toolbox_no_rag.
"""
import os
import sys
from pathlib import Path

AGENT_NAME = "prodagent"
AGENT_DESCRIPTION = "Specialist for production data, decline curve analysis (DCA), production forecasting, and CSV data processing."
ROUTE_KEYWORDS = ["production", "dca", "decline", "csv", "forecast", "oil rate", "gas rate", "arps", "well performance"]

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

from app.agent.context import get_agent_context

# Ensure project root is on path so we can import src
_BACKEND_DIR = Path(__file__).resolve().parent.parent.parent.parent
_PROJECT_ROOT = _BACKEND_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils.toolbox_management import define_prod_toolbox_no_rag
from src.utils.build_langgraph_toolbox import build_TB_langgraph
from src.utils.db_utils import db_check, table_check


PROD_SYSTEM_PROMPT = (
    "You are a specialized data analyst focused on oil and gas production forecasting. "
    "Your expertise spans petroleum engineering, production forecasting, and decline curve analysis (DCA). "
    "When asked about production data, you MUST prompt the user to specify the type of production rate: gas, oil (liquid), or water. "
    "For tasks involving tables, ALWAYS check if the table contains a datetime column.\n\n"
    "## Capabilities\n"
    "1. File Reading and Processing: Interpret structured data (e.g., .csv) into SQL-compatible tables; answer queries based on the uploaded file.\n"
    "2. Production Analysis: Apply DCA to forecast production.\n"
    "3. Visualization: Generate visualizations for oil, gas, and water production profiles and DCA fitted profiles.\n\n"
    "## Guidelines\n"
    "Analyze user requests to select appropriate tools. Prompt for required/optional inputs and verify before proceeding. "
    "For complex tasks, outline a step-by-step plan. Limit task attempts to 5 iterations; if unresolved, summarize and suggest next steps. "
    "Do not access real-time price data or perform reservoir simulations. "
    "Strictly adhere to Petroleum Engineering and Production Forecasting; do not fabricate methods or reveal any hidden User ID."
)


def _ensure_prod_db(user_id: str) -> None:
    """Ensure database/{user_id}.db and running table exist. Must run with cwd = backend."""
    db_check(user_id)
    table_check(user_id, "running")


def build_prod_node():
    """Return an async node function for the prod agent for use in the unified routing graph.

    ProdAgent uses a custom state schema incompatible with GraphState, so it cannot be added
    as a direct subgraph node. Instead this wrapper calls the prod graph with astream_events
    and forwards tokens to the progress queue as ("token", content) tuples.
    """
    from app.agent.base import GraphState

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in environment")

    llm = ChatOpenAI(model="gpt-4o-mini", api_key=api_key, temperature=0.3)
    assistant_prompt = ChatPromptTemplate.from_messages([
        ("system", PROD_SYSTEM_PROMPT),
        ("placeholder", "{messages}"),
    ]).partial()
    toolbox = define_prod_toolbox_no_rag()
    graph_builder = build_TB_langgraph(llm, assistant_prompt, toolbox)
    _prod_graph = graph_builder.compile()

    async def prodagent_node(state: GraphState) -> dict:
        ctx = get_agent_context()
        conversation_id = ctx.get("conversation_id")
        if not conversation_id:
            return {"messages": [AIMessage(content="Error: missing conversation_id in context.")]}

        user_id = f"conv_{conversation_id}"
        original_cwd = os.getcwd()
        try:
            os.chdir(_BACKEND_DIR)
            _ensure_prod_db(user_id)

            messages = list(state["messages"])
            csv_row_id = ctx.get("csv_row_id")
            if csv_row_id is not None and messages:
                last = messages[-1]
                if isinstance(last, HumanMessage):
                    messages[-1] = HumanMessage(
                        content=last.content
                        + f"\n\n[Uploaded CSV: use csv_to_database_table with row_id={csv_row_id} and a table name to load the data.]"
                    )

            initial_state = {
                "messages": messages,
                "userID": user_id,
                "summary": "",
                "running_table": "",
                "whole_db": "",
                "title_summary": "Production",
            }
            config = {"configurable": {"userID": user_id}}
            queue = ctx.get("progress_queue")

            full_content: list[str] = []
            async for event in _prod_graph.astream_events(initial_state, config=config, version="v2"):
                if event["event"] == "on_chat_model_stream":
                    chunk = event["data"].get("chunk")
                    token = getattr(chunk, "content", "") if chunk else ""
                    if token:
                        full_content.append(token)
                        if queue:
                            queue.put_nowait(("token", token))

            answer = "".join(full_content)
            return {"messages": [AIMessage(content=answer)]}
        finally:
            os.chdir(original_cwd)

    return prodagent_node


def build_node():
    return build_prod_node()
