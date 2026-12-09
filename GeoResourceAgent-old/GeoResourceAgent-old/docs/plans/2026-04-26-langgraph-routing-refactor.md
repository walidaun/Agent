# LangGraph Routing Refactor Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Replace the agent-as-tool pattern with a unified LangGraph `StateGraph` where Supervisor, MemAgent, and ProdAgent are proper graph nodes, enabling real token streaming from all agents.

**Architecture:** A single `StateGraph` with three nodes — `supervisor` (classifies request via structured output, returns `Command(goto=...)`), `memagent` (compiled `create_react_agent` added directly as a subgraph node), and `prodagent` (async function node that calls its custom-state subgraph via `astream_events` and forwards tokens via progress queue). One `astream_events` call at the top level sees all LLM tokens; the stream handler routes them to `thinking` or `token` using LangChain tags.

**Tech Stack:** LangGraph `StateGraph`, `Command`, `create_react_agent`; `langchain-openai`; Pydantic for structured output; `ContextVar` for per-request context (preserved as-is).

---

### Task 1: Loosen registry type check and add GraphState

The registry currently enforces `isinstance(agent, BaseAgent)`. The unified graph is a `CompiledGraph`, not a `BaseAgent`. Relax the check so it accepts any object.

**Files:**
- Modify: `backend/app/agent/registry.py`
- Modify: `backend/app/agent/base.py`

**Step 1: Relax registry type check**

In `registry.py`, change:
```python
def __init__(self):
    self._agents: dict[str, BaseAgent] = {}

def register(self, name: str, agent: BaseAgent) -> None:
    if not isinstance(agent, BaseAgent):
        raise TypeError(...)
    self._agents[name] = agent

def get(self, name: str) -> BaseAgent:
```
To:
```python
def __init__(self):
    self._agents: dict[str, object] = {}

def register(self, name: str, agent: object) -> None:
    self._agents[name] = agent

def get(self, name: str) -> object:
```

**Step 2: Add GraphState to base.py**

Add below the existing `BaseState` class:
```python
class GraphState(TypedDict):
    """Shared state for the unified routing graph."""
    messages: Annotated[list, add_messages]
```
Keep `BaseState` and `BaseAgent` unchanged.

**Step 3: Verify**
```bash
cd backend && python -c "from app.agent.registry import registry; from app.agent.base import GraphState; print('OK')"
```
Expected: `OK`

**Step 4: Commit**
```bash
git add backend/app/agent/registry.py backend/app/agent/base.py
git commit -m "feat: relax registry type check and add GraphState"
```

---

### Task 2: Build supervisor node

The supervisor uses two LLM instances with distinct tags: one for routing (tagged `supervisor-routing`, structured output, not streamed to user) and one for direct answers (tagged `supervisor-direct`, streamed as tokens).

**Files:**
- Create: `backend/app/agent/supervisor.py`

**Step 1: Write supervisor.py**

```python
import os
from typing import Literal
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage
from langgraph.types import Command
from app.agent.base import GraphState

ROUTING_PROMPT = (
    "You are a routing supervisor. Classify the user's last message into exactly one category:\n\n"
    "- 'memagent': LAS file analysis, mechanical properties (Young's Modulus, Poisson's Ratio, "
    "UCS, Cohesion, Friction Angle), formation properties, rock mechanics, wellbore stability, "
    "well comparison\n"
    "- 'prodagent': production forecasting, decline curve analysis (DCA), CSV data, production "
    "curves, merging or querying production tables\n"
    "- 'direct': general geology questions, greetings, or anything not needing a specialist\n\n"
    "Reply with only the route name."
)

DIRECT_ANSWER_PROMPT = (
    "You are Geofy, a GeoResource agent developed by the GeoResource Cloud Research Group at "
    "the University of Alberta. Answer questions about geology, geostatistics, reservoir "
    "engineering, production analysis, and resource economics concisely and accurately."
)


class RouteDecision(BaseModel):
    route: Literal["memagent", "prodagent", "direct"]


def build_supervisor_node():
    api_key = os.getenv("OPENAI_API_KEY")
    router_llm = (
        ChatOpenAI(model="gpt-4o-mini", api_key=api_key)
        .with_structured_output(RouteDecision)
        .with_config(tags=["supervisor-routing"])
    )
    answer_llm = ChatOpenAI(model="gpt-4o-mini", api_key=api_key).with_config(
        tags=["supervisor-direct"]
    )

    async def supervisor(
        state: GraphState,
    ) -> Command[Literal["memagent", "prodagent", "__end__"]]:
        decision: RouteDecision = await router_llm.ainvoke(
            [SystemMessage(content=ROUTING_PROMPT)] + state["messages"]
        )
        if decision.route == "direct":
            response = await answer_llm.ainvoke(
                [SystemMessage(content=DIRECT_ANSWER_PROMPT)] + state["messages"]
            )
            return Command(goto="__end__", update={"messages": [response]})
        return Command(goto=decision.route)

    return supervisor
```

**Step 2: Verify import**
```bash
cd backend && python -c "from app.agent.supervisor import build_supervisor_node; print('OK')"
```
Expected: `OK`

**Step 3: Commit**
```bash
git add backend/app/agent/supervisor.py
git commit -m "feat: add supervisor routing node with structured output"
```

---

### Task 3: Extract MemAgent subgraph

Add `build_mem_graph()` to `memagent/agent.py` that returns a compiled `create_react_agent`. The LLM is tagged `memagent` so the stream handler can identify its tokens. Attachment paths are injected via `state_modifier`, which reads from the ContextVar at call time.

**Files:**
- Modify: `backend/app/agent/memagent/agent.py`

**Step 1: Find the existing MemAgent system prompt and tool list**

Open `memagent/agent.py` and locate:
- The system prompt string (likely a class constant or a string defined near the top)
- The list of tools passed to `create_react_agent` in `__init__`

**Step 2: Add `build_mem_graph()` below the existing class**

```python
def build_mem_graph():
    """Return a compiled create_react_agent for MemAgent as a subgraph node."""
    import os
    from langchain_openai import ChatOpenAI
    from langgraph.prebuilt import create_react_agent
    from app.agent.context import get_agent_context
    from langchain_core.messages import SystemMessage

    api_key = os.getenv("OPENAI_API_KEY")
    # Tag this LLM so run_stream can route its tokens to the "token" stream
    llm = ChatOpenAI(model="gpt-4o-mini", api_key=api_key).with_config(tags=["memagent"])

    # Use the same tools as the existing MemAgent class
    tools = [
        # Copy the exact tool list from MemAgent.__init__ here
    ]

    def state_modifier(state):
        """Inject MemAgent system prompt and attachment path context."""
        ctx = get_agent_context()
        attachment_paths = ctx.get("attachment_paths", [])
        # Use the same system prompt string as the existing MemAgent
        system_content = MEM_SYSTEM_PROMPT  # reference the existing constant
        if attachment_paths:
            paths_str = "\n".join(
                f"  Well {i+1}: {p}" for i, p in enumerate(attachment_paths)
            )
            system_content += f"\n\nAttached LAS files:\n{paths_str}"
        return [SystemMessage(content=system_content)] + state["messages"]

    return create_react_agent(llm, tools, state_modifier=state_modifier)
```

> **Note:** The existing `MemAgent._process_message_with_agent` builds a detailed initial message. The `state_modifier` here is a simplified version — the attachment paths come from the ContextVar (already set by `run_stream` before the graph runs), and the LAS path tags embedded in message content (the `[Attached LAS file path for analysis: ...]` format) are already present in the conversation history, so MemAgent tools that call `get_agent_context()` will still find them correctly. If any preprocessing logic from `_process_message_with_agent` is critical (e.g. a specific initial message format), port it into `state_modifier`.

**Step 3: Verify**
```bash
cd backend && python -c "from app.agent.memagent.agent import build_mem_graph; g = build_mem_graph(); print('OK')"
```
Expected: `OK`

**Step 4: Commit**
```bash
git add backend/app/agent/memagent/agent.py
git commit -m "feat: add build_mem_graph to memagent"
```

---

### Task 4: Extract ProdAgent node

ProdAgent has a custom state schema (`userID`, `summary`, `running_table`, etc.) that differs from `GraphState`, so it cannot be added as a direct subgraph node. Instead, write an async function node that calls the prod subgraph with `astream_events` internally and forwards tokens to the progress queue as `("token", content)` tuples.

**Files:**
- Modify: `backend/app/agent/prodagent/agent.py`

**Step 1: Add `build_prod_node()` below the existing class**

```python
def build_prod_node():
    """Return an async node function for ProdAgent."""
    import os
    from pathlib import Path
    from langchain_core.messages import AIMessage, HumanMessage
    from app.agent.context import get_agent_context

    _BACKEND_DIR = Path(__file__).resolve().parent.parent.parent.parent

    # Build the prod graph once at import time (same logic as ProdAgent.__init__)
    _prod_instance = ProdAgent()
    _prod_graph = _prod_instance.graph

    async def prodagent_node(state: GraphState):
        from app.agent.base import GraphState  # avoid circular at module level
        ctx = get_agent_context()
        conversation_id = ctx.get("conversation_id")
        if not conversation_id:
            return {"messages": [AIMessage(content="Error: missing conversation_id")]}

        user_id = f"conv_{conversation_id}"
        original_cwd = os.getcwd()
        try:
            os.chdir(_BACKEND_DIR)
            _prod_instance._ensure_prod_db(user_id)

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
            async for event in _prod_graph.astream_events(
                initial_state, config=config, version="v2"
            ):
                if event["event"] == "on_chat_model_stream":
                    chunk = event["data"].get("chunk")
                    token = getattr(chunk, "content", "") if chunk else ""
                    if token:
                        full_content.append(token)
                        if queue:
                            # Tuple form so run_stream knows this is a token, not thinking
                            queue.put_nowait(("token", token))

            answer = "".join(full_content)
            return {"messages": [AIMessage(content=answer)]}
        finally:
            os.chdir(original_cwd)

    return prodagent_node
```

**Step 2: Verify**
```bash
cd backend && python -c "from app.agent.prodagent.agent import build_prod_node; print('OK')"
```
Expected: `OK`

**Step 3: Commit**
```bash
git add backend/app/agent/prodagent/agent.py
git commit -m "feat: add build_prod_node to prodagent"
```

---

### Task 5: Wire unified graph and update __init__.py

**Files:**
- Create: `backend/app/agent/graph.py`
- Modify: `backend/app/agent/__init__.py`

**Step 1: Create graph.py**

```python
# backend/app/agent/graph.py
from langgraph.graph import StateGraph, START, END
from app.agent.base import GraphState
from app.agent.supervisor import build_supervisor_node
from app.agent.memagent.agent import build_mem_graph
from app.agent.prodagent.agent import build_prod_node


def build_unified_graph():
    """Build and compile the unified routing graph."""
    builder = StateGraph(GraphState)

    builder.add_node("supervisor", build_supervisor_node())
    builder.add_node("memagent", build_mem_graph())
    builder.add_node("prodagent", build_prod_node())

    builder.add_edge(START, "supervisor")
    builder.add_edge("memagent", END)
    builder.add_edge("prodagent", END)

    return builder.compile()
```

**Step 2: Update __init__.py**

Replace the three-agent registration with a single unified graph:

```python
# backend/app/agent/__init__.py
from app.agent.registry import registry
from app.agent.graph import build_unified_graph

_graph = build_unified_graph()
registry.register("orchestrator", _graph)
```

**Step 3: Verify the unified graph builds**
```bash
cd backend && python -c "import app.agent; from app.agent.registry import registry; g = registry.get('orchestrator'); print(type(g).__name__)"
```
Expected: `CompiledStateGraph` (or similar LangGraph compiled graph class name)

**Step 4: Commit**
```bash
git add backend/app/agent/graph.py backend/app/agent/__init__.py
git commit -m "feat: wire unified graph and update agent registry"
```

---

### Task 6: Rewrite run_stream in orchestrator

The orchestrator's `run_stream` is the SSE entry point called by `messages.py`. Replace the current complex buffering logic with tag-based filtering.

**Files:**
- Modify: `backend/app/agent/orchestrator/orchestrator.py`

**Step 1: Replace `__init__` and `run_stream`**

Change `__init__` to load the unified graph from the registry instead of building its own `create_react_agent`:

```python
def __init__(self):
    from app.agent.registry import registry
    # The unified graph is already built at startup in agent/__init__.py
    # We import it here after the registry is populated
    self._graph = None  # lazy-loaded on first call

@property
def graph(self):
    if self._graph is None:
        from app.agent.registry import registry
        self._graph = registry.get("orchestrator")
    return self._graph
```

> **Important:** There is a circular import risk — `orchestrator` is imported in `agent/__init__.py` which also builds the graph. To avoid this, `OrchestratorAgent` should load from the registry lazily (on first `run_stream` call), not at construction time. The `_graph = None` / lazy property above handles this.

**Step 2: Rewrite `run_stream`**

```python
async def run_stream(
    self,
    messages: list[dict],
    attachment_paths: list[str] | None = None,
    attachment_path: str | None = None,
    context: dict | None = None,
):
    import asyncio
    from langchain_core.messages import SystemMessage
    from app.agent.context import set_agent_context

    paths = [
        p for p in (attachment_paths or ([attachment_path] if attachment_path else [])) if p
    ]
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    base_ctx = {k: v for k, v in (context or {}).items() if not k.startswith("_")}
    set_agent_context({
        **base_ctx,
        "messages": messages,
        "attachment_paths": paths,
        "attachment_path": paths[0] if paths else None,
        "progress_queue": queue,
        "event_loop": loop,
    })

    langchain_messages = self._convert_to_langchain_messages(messages)
    state = {"messages": langchain_messages}

    async for event in self.graph.astream_events(state, version="v2"):
        await asyncio.sleep(0)

        # Drain queue — carries ProdAgent tokens and any emit_progress messages
        while not queue.empty():
            try:
                item = queue.get_nowait()
            except Exception:
                break
            if isinstance(item, tuple):
                event_type, content = item
                yield {"type": event_type, "content": content}
            else:
                yield {"type": "thinking", "content": item + "\n"}

        if event["event"] != "on_chat_model_stream":
            continue

        chunk = event["data"].get("chunk")
        token = getattr(chunk, "content", None) if chunk else None
        if not token:
            continue

        tags = event.get("tags", [])
        checkpoint_ns = event["metadata"].get("langgraph_checkpoint_ns", "")

        if "supervisor-routing" in tags:
            # Routing decision — show as thinking
            yield {"type": "thinking", "content": token}
        elif "supervisor-direct" in tags:
            # Direct answer from supervisor — stream as response tokens
            yield {"type": "token", "content": token}
        elif "memagent" in checkpoint_ns:
            # MemAgent LLM tokens — real streaming from within the subgraph
            yield {"type": "token", "content": token}
        # ProdAgent tokens come via queue above, not here

    # Final queue drain
    while not queue.empty():
        try:
            item = queue.get_nowait()
        except Exception:
            break
        if isinstance(item, tuple):
            event_type, content = item
            yield {"type": event_type, "content": content}
        else:
            yield {"type": "thinking", "content": item + "\n"}
```

**Step 3: Keep `run` method working**

The `run` method (non-streaming) is used by `create_message` in `messages.py`. Update it to call `self.graph.ainvoke` directly:

```python
async def run(self, messages, attachment_paths=None, attachment_path=None, context=None):
    import asyncio
    from app.agent.context import set_agent_context
    from langchain_core.messages import AIMessage

    paths = [p for p in (attachment_paths or ([attachment_path] if attachment_path else [])) if p]
    base_ctx = {k: v for k, v in (context or {}).items() if not k.startswith("_")}
    set_agent_context({
        **base_ctx,
        "messages": messages,
        "attachment_paths": paths,
        "attachment_path": paths[0] if paths else None,
        "_mem_agent_lock": asyncio.Lock(),
        "_prod_agent_lock": asyncio.Lock(),
    })

    langchain_messages = self._convert_to_langchain_messages(messages)
    result = await self.graph.ainvoke({"messages": langchain_messages})
    messages_out = result.get("messages", [])
    for msg in reversed(messages_out):
        if isinstance(msg, AIMessage) and getattr(msg, "content", None):
            return msg.content
    return ""
```

**Step 4: Verify backend starts**
```bash
cd backend && uvicorn app.main:app --reload --port 8000
```
Expected: server starts with no import errors.

**Step 5: Commit**
```bash
git add backend/app/agent/orchestrator/orchestrator.py
git commit -m "feat: rewrite orchestrator to use unified graph with tag-based streaming"
```

---

### Task 7: Manual end-to-end test

Start both servers and test three scenarios:

```bash
# Terminal 1
cd backend && uvicorn app.main:app --reload --port 8000

# Terminal 2
cd frontend && npm run dev
```

**Scenario 1 — MemAgent route:**
Send: *"What are the mechanical properties of the attached LAS file?"* (with a LAS file attached)
- Expected: thinking box shows supervisor routing reasoning
- Expected: response streams token-by-token (not 80-char chunks)
- Expected: "Thought for Xs" box appears above the final message

**Scenario 2 — ProdAgent route:**
Send: *"Forecast the production decline for this well"* (with a CSV attached)
- Expected: response streams tokens (forwarded via queue)

**Scenario 3 — Direct route:**
Send: *"What is porosity?"*
- Expected: no thinking box (supervisor routes to direct)
- Expected: response streams directly

**Step 1: Fix any issues found during testing before committing**

**Step 2: Commit test confirmation**
```bash
git commit --allow-empty -m "test: manual e2e validation of routing refactor"
```

---

### Task 8: Cleanup dead code

**Files:**
- Modify: `backend/app/agent/memagent/agent.py` — remove `MemAgent` class if nothing else imports it
- Modify: `backend/app/agent/prodagent/agent.py` — remove `ProdAgent` class if nothing else imports it
- Modify: `backend/app/agent/orchestrator/orchestrator.py` — remove `_create_mem_agent_tool`, `_create_prod_agent_tool`, the old `create_react_agent` setup

**Step 1: Check what still imports the old classes**
```bash
grep -rn "MemAgent\|ProdAgent\|OrchestratorAgent" backend/ --include="*.py"
```

Remove only what is no longer imported. If `BaseAgent` is still useful as an abstract interface for future agents, keep it.

**Step 2: Commit**
```bash
git add -p
git commit -m "chore: remove agent-as-tool dead code after routing refactor"
```
