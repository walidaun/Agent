# Backend Architecture Improvements

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Port three architectural patterns from the `src/` prototype into the current `backend/` — conversation memory summarization, auto conversation titles, LangGraph Postgres checkpointer, and agent auto-discovery.

**Architecture:** The current backend manually fetches full conversation history on every message and passes it to the LangGraph orchestrator — no memory management, no state persistence. The `src/` prototype solves this with a LangGraph checkpointer (LangGraph owns state) and a buffer/summarize pattern (long conversations get compressed). Agent wiring is currently hardcoded in `graph.py` and `registry.py`; `src/` uses a plugin discovery pattern instead.

**Tech Stack:** FastAPI, SQLAlchemy async, LangGraph, Alembic, Postgres, OpenAI gpt-4o-mini, pytest

---

## Overview of Tasks

| # | Task | Effort | Files |
|---|---|---|---|
| 1 | Conversation summarization utility | Low | new `utils/summarization.py` |
| 2 | Add `summary` column to Conversation | Low | model + migration |
| 3 | Wire summarization into message flow | Medium | `routers/messages.py` |
| 4 | Auto conversation titles | Low | `routers/messages.py` |
| 5 | LangGraph Postgres checkpointer | Medium | `agent/graph.py`, `orchestrator.py`, `main.py` |
| 6 | Reduce history passed to orchestrator | Medium | `routers/messages.py` |
| 7 | Agent auto-discovery | Medium | `agent/registry.py`, `agent/graph.py` |

---

## Task 1: Conversation Summarization Utility

**Context:** `src/utils/memory_utils.py` has `buffer_msg()` and `summarize_conversation()` but they work with LangGraph state dicts. We need a clean version that works with our existing OpenAI-format message lists and our Postgres conversation model.

**Files:**
- Create: `backend/app/utils/summarization.py`
- Test: `backend/tests/test_summarization.py`

**Step 1: Write the failing tests**

```python
# backend/tests/test_summarization.py
import pytest
from unittest.mock import AsyncMock, patch
from app.utils.summarization import should_summarize, build_summary_prompt

def test_should_summarize_short_conversation():
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert should_summarize(messages, threshold=10) is False

def test_should_summarize_long_conversation():
    messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"} for i in range(12)]
    assert should_summarize(messages, threshold=10) is True

def test_build_summary_prompt_no_existing_summary():
    messages = [{"role": "user", "content": "analyze well A"}, {"role": "assistant", "content": "Sure."}]
    prompt = build_summary_prompt(messages, existing_summary="")
    assert "analyze well A" in prompt
    assert "summary" in prompt.lower()

def test_build_summary_prompt_with_existing_summary():
    messages = [{"role": "user", "content": "now compare well B"}]
    prompt = build_summary_prompt(messages, existing_summary="User asked about well A.")
    assert "well A" in prompt
    assert "well B" in prompt
```

**Step 2: Run tests to verify they fail**

```bash
cd backend && python -m pytest tests/test_summarization.py -v
```
Expected: `ModuleNotFoundError` or `ImportError` — file doesn't exist yet.

**Step 3: Write the implementation**

```python
# backend/app/utils/summarization.py
import os
from openai import AsyncOpenAI

SUMMARY_THRESHOLD = 10   # summarize when history exceeds this many messages
SUMMARY_KEEP_RECENT = 4  # always keep the N most recent messages verbatim

def should_summarize(messages: list[dict], threshold: int = SUMMARY_THRESHOLD) -> bool:
    return len(messages) > threshold

def build_summary_prompt(messages: list[dict], existing_summary: str) -> str:
    lines = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        lines.append(f"{role.upper()}: {content[:500]}")  # truncate very long messages
    history_text = "\n".join(lines)

    if existing_summary:
        return (
            f"Previous summary:\n{existing_summary}\n\n"
            f"New messages since last summary:\n{history_text}\n\n"
            "Update the summary to include the new messages. Be concise (3-5 sentences). "
            "Focus on what data/files the user provided and what was analysed."
        )
    return (
        f"Conversation:\n{history_text}\n\n"
        "Summarise this conversation in 3-5 sentences. "
        "Focus on what data/files the user provided and what was analysed."
    )

async def summarize_messages(
    messages: list[dict],
    existing_summary: str = "",
    keep_recent: int = SUMMARY_KEEP_RECENT,
) -> tuple[str, list[dict]]:
    """
    Summarise older messages and return (new_summary, trimmed_message_list).
    The trimmed list has a system summary message prepended to the most recent `keep_recent` messages.
    Returns (existing_summary, messages) unchanged if below threshold.
    """
    if not should_summarize(messages):
        return existing_summary, messages

    older = messages[:-keep_recent]
    recent = messages[-keep_recent:]

    prompt = build_summary_prompt(older, existing_summary)
    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=300,
    )
    new_summary = response.choices[0].message.content.strip()

    trimmed = [{"role": "system", "content": f"[Conversation summary so far]: {new_summary}"}] + recent
    return new_summary, trimmed
```

**Step 4: Run tests**

```bash
cd backend && python -m pytest tests/test_summarization.py -v
```
Expected: all 4 PASS.

**Step 5: Commit**

```bash
git add backend/app/utils/summarization.py backend/tests/test_summarization.py
git commit -m "feat: add conversation summarization utility"
```

---

## Task 2: Add `summary` Column to Conversation Model

**Context:** We need to persist the generated summary in Postgres so it's reused on the next message (not regenerated every time). The `Conversation` model is at `backend/app/models/conversation.py`. Migrations live in `backend/app/db/migrations/versions/`.

**Files:**
- Modify: `backend/app/models/conversation.py`
- Create: `backend/app/db/migrations/versions/<hash>_add_summary_to_conversation.py`

**Step 1: Update the model**

In `backend/app/models/conversation.py`, add the column:

```python
from sqlalchemy import Column, Integer, String, DateTime, Text
# (Text is new — add it to the import)

class Conversation(Base):
    __tablename__ = "conversations"
    conversation_id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=False, default="New Chat")
    user_id = Column(Integer, ForeignKey("users.user_id"), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False)
    summary = Column(Text, nullable=True, default=None)  # <-- ADD THIS
```

**Step 2: Generate the migration**

```bash
cd backend && python -m alembic revision --autogenerate -m "add_summary_to_conversation"
```

Check the generated file in `backend/app/db/migrations/versions/` — confirm it adds a `summary` column of type `TEXT` to `conversations`.

**Step 3: Apply and verify**

```bash
cd backend && python -m alembic upgrade head
```

**Step 4: Commit**

```bash
git add backend/app/models/conversation.py backend/app/db/migrations/versions/
git commit -m "feat: add summary column to conversations"
```

---

## Task 3: Wire Summarization into Message Flow

**Context:** `backend/app/routers/messages.py` fetches full history and passes it to the orchestrator. We intercept after the fetch, run summarization if needed, save the updated summary back to the `Conversation` row, then pass the trimmed list to the orchestrator. This happens in both `create_message` (non-streaming) and `_stream_response_events` (streaming).

**Files:**
- Modify: `backend/app/routers/messages.py`

**Step 1: Add the import at the top of messages.py**

```python
from app.utils.summarization import summarize_messages
from app.models import Conversation as ConversationModel
```

**Step 2: Add helper to fetch the conversation's current summary**

Add this function near the top of messages.py (after the imports):

```python
async def _get_conversation_summary(db: AsyncSession, conversation_id: int) -> str:
    stmt = select(ConversationModel).where(ConversationModel.conversation_id == conversation_id)
    result = await db.execute(stmt)
    conv = result.scalar_one_or_none()
    return (conv.summary or "") if conv else ""

async def _save_conversation_summary(db: AsyncSession, conversation_id: int, summary: str) -> None:
    stmt = select(ConversationModel).where(ConversationModel.conversation_id == conversation_id)
    result = await db.execute(stmt)
    conv = result.scalar_one_or_none()
    if conv:
        conv.summary = summary
        await db.commit()
```

**Step 3: Wire into `create_message` (non-streaming)**

In `create_message`, after building `openai_messages` and before step 4 (calling orchestrator), add:

```python
# Summarize if conversation is long
existing_summary = await _get_conversation_summary(db, payload.conversation_id)
new_summary, openai_messages = await summarize_messages(openai_messages, existing_summary)
if new_summary != existing_summary:
    await _save_conversation_summary(db, payload.conversation_id, new_summary)
```

**Step 4: Wire into `_stream_response_events` (streaming)**

Same block, in the same position inside `_stream_response_events` (after `openai_messages` is built):

```python
existing_summary = await _get_conversation_summary(db, payload.conversation_id)
new_summary, openai_messages = await summarize_messages(openai_messages, existing_summary)
if new_summary != existing_summary:
    await _save_conversation_summary(db, payload.conversation_id, new_summary)
```

**Step 5: Manual test**

Start the backend and send 12+ messages in one conversation. Check the `conversations` table:

```sql
SELECT conversation_id, title, summary FROM conversations WHERE summary IS NOT NULL;
```

Expect the summary column to be populated after message 11.

**Step 6: Commit**

```bash
git add backend/app/routers/messages.py
git commit -m "feat: wire conversation summarization into message flow"
```

---

## Task 4: Auto Conversation Titles

**Context:** `src/utils/memory_utils.py` has `summarize_title()` — after the first couple of messages it generates a meaningful title like `"DCA Analysis - Montney Well"` instead of `"Chat 1"`. We add a lightweight version directly in the message router. Only runs once (when the title is still the default).

**Files:**
- Modify: `backend/app/routers/messages.py`

**Step 1: Add title generation function to messages.py**

```python
async def _maybe_generate_title(db: AsyncSession, conversation_id: int, messages: list[dict]) -> None:
    """Generate a real title after the first exchange if title is still default."""
    if len(messages) < 2:
        return

    stmt = select(ConversationModel).where(ConversationModel.conversation_id == conversation_id)
    result = await db.execute(stmt)
    conv = result.scalar_one_or_none()
    if not conv or not conv.title.startswith("Chat "):
        return  # already has a real title

    # Take first user message only for title generation
    first_user = next((m["content"][:300] for m in messages if m.get("role") == "user"), None)
    if not first_user:
        return

    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": (
                f"Generate a short title (4-6 words) for a conversation that starts with: '{first_user}'. "
                "Return only the title, no quotes, no punctuation at end."
            )
        }],
        temperature=0.3,
        max_tokens=20,
    )
    title = response.choices[0].message.content.strip()
    if title:
        conv.title = title
        await db.commit()
```

Add `from openai import AsyncOpenAI` to imports if not already present.

**Step 2: Call it in both message handlers**

In `create_message`, after saving the agent message:

```python
await _maybe_generate_title(db, payload.conversation_id, openai_messages)
```

In `_stream_response_events`, after saving the agent message (step 4):

```python
await _maybe_generate_title(db, payload.conversation_id, openai_messages)
```

**Step 3: Update `ConversationResponse` schema to return updated title**

The title update happens in the DB — the frontend already polls/refreshes the conversation list via `triggerRefreshConversationList`. No schema change needed; the next `GET /conversations/` fetch returns the real title.

**Step 4: Manual test**

Start a new conversation, send a message about LAS analysis. Check the sidebar — title should update from "Chat N" to something like "LAS Analysis Montney Well" after the first exchange.

**Step 5: Commit**

```bash
git add backend/app/routers/messages.py
git commit -m "feat: auto-generate conversation titles after first exchange"
```

---

## Task 5: LangGraph Postgres Checkpointer

**Context:** Currently `orchestrator.run()` receives the full message list from `messages.py` and passes it to the graph. With a checkpointer, the graph stores and retrieves its own state keyed by `thread_id = conversation_id`. We still save messages to Postgres for the UI, but we no longer need to pass the full history to LangGraph — it already has it.

**Files:**
- Modify: `backend/app/agent/graph.py`
- Modify: `backend/app/agent/orchestrator/orchestrator.py`
- Modify: `backend/app/main.py`
- Modify: `backend/app/routers/messages.py`

**Step 1: Add checkpointer setup to main.py**

```python
# In backend/app/main.py
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncConnectionPool
import os

_checkpointer_pool: AsyncConnectionPool | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _checkpointer_pool
    _run_migrations()
    await seed_fake_data()

    db_uri = os.getenv("DATABASE_URL", "").replace("postgresql+asyncpg://", "postgresql://")
    _checkpointer_pool = AsyncConnectionPool(conninfo=db_uri, max_size=10, kwargs={"autocommit": True, "prepare_threshold": 0})
    await _checkpointer_pool.open()

    checkpointer = AsyncPostgresSaver(_checkpointer_pool)
    await checkpointer.setup()  # creates checkpointer tables if not present

    # Store on app state so graph.py can access it
    app.state.checkpointer = checkpointer

    yield

    await _checkpointer_pool.close()
```

**Step 2: Update graph.py to accept checkpointer**

```python
# backend/app/agent/graph.py
from langgraph.graph import StateGraph, START, END
from app.agent.base import GraphState
from app.agent.supervisor import build_supervisor_node
from app.agent.memagent.agent import build_mem_graph
from app.agent.prodagent.agent import build_prod_node


def build_unified_graph(checkpointer=None):
    builder = StateGraph(GraphState)

    builder.add_node("supervisor", build_supervisor_node())
    builder.add_node("memagent", build_mem_graph())
    builder.add_node("prodagent", build_prod_node())

    builder.add_edge(START, "supervisor")
    builder.add_edge("memagent", END)
    builder.add_edge("prodagent", END)

    return builder.compile(checkpointer=checkpointer)
```

**Step 3: Update OrchestratorAgent to use checkpointer and thread_id**

In `orchestrator.py`, change `__init__` and both `run`/`run_stream` methods:

```python
class OrchestratorAgent:
    name = "orchestrator"
    description = "Unified routing graph — supervisor + memagent + prodagent"

    def __init__(self, checkpointer=None):
        self.graph = build_unified_graph(checkpointer=checkpointer)
```

In `run_stream`, change the `astream_events` call:

```python
# Add thread_id to config
conversation_id = (context or {}).get("conversation_id")
config = {"configurable": {"thread_id": str(conversation_id)}} if conversation_id else {}

async for event in self.graph.astream_events(state, config=config, version="v2"):
```

Same in `run`:

```python
conversation_id = (context or {}).get("conversation_id")
config = {"configurable": {"thread_id": str(conversation_id)}} if conversation_id else {}
result = await self.graph.ainvoke({"messages": langchain_messages}, config=config)
```

**Step 4: Wire checkpointer into registry at startup**

In `main.py` lifespan, after setting up the checkpointer:

```python
from app.agent.orchestrator.orchestrator import OrchestratorAgent
from app.agent.registry import registry

orchestrator = OrchestratorAgent(checkpointer=checkpointer)
registry.register("orchestrator", orchestrator)
```

Remove any existing startup registration of the orchestrator elsewhere.

**Step 5: Verify checkpointer tables were created**

```bash
psql $DATABASE_URL -c "\dt" | grep checkpoint
```

Expected: `checkpoint_blobs`, `checkpoint_migrations`, `checkpoint_writes` tables present.

**Step 6: Test that state persists**

Send a message in a conversation, then restart the backend, then send a follow-up message. The agent should remember the prior context without the frontend resending history.

**Step 7: Commit**

```bash
git add backend/app/agent/graph.py backend/app/agent/orchestrator/orchestrator.py backend/app/main.py
git commit -m "feat: add LangGraph Postgres checkpointer for persistent conversation state"
```

---

## Task 6: Reduce History Passed to Orchestrator

**Context:** Now that the checkpointer holds LangGraph state, we should only pass the new user message to the orchestrator — not the full history. The graph already has prior turns in its checkpointed state. We still need the full history for the LAS path injection logic (which scans message content for path tags), so we split the two concerns.

**Files:**
- Modify: `backend/app/routers/messages.py`

**Step 1: In `create_message` and `_stream_response_events`**

Change the orchestrator call to only pass the new user message, not the full openai_messages:

```python
# Before:
agent_content = await orchestrator.run(openai_messages, ...)

# After:
new_user_message = [{"role": "user", "content": openai_messages[-1]["content"]}]
agent_content = await orchestrator.run(new_user_message, ...)
```

The LAS path injection and history scanning for paths still uses `openai_messages` (full list from DB) — that logic stays untouched. Only the final call to the orchestrator changes.

**Step 2: Test**

Send a multi-turn conversation — "analyse this file" (attach LAS), then "what is the Young's modulus?". The second message should work correctly because LangGraph's checkpointer has the prior context with the file path.

**Step 3: Commit**

```bash
git add backend/app/routers/messages.py
git commit -m "refactor: pass only new message to orchestrator, rely on checkpointer for history"
```

---

## Task 7: Agent Auto-Discovery

**Context:** Currently `graph.py` hardcodes `build_mem_graph()` and `build_prod_node()`. Adding a new agent (e.g. geostatistical modelling) requires touching `graph.py`, the supervisor routing, and the registry. We add a lightweight discovery pattern: each agent module exposes `AGENT_NAME`, `AGENT_DESCRIPTION`, `ROUTE_KEYWORDS`, and `build_node()`. The graph builder scans for these at startup.

**Files:**
- Create: `backend/app/agent/agent_interface.py`
- Modify: `backend/app/agent/memagent/agent.py`
- Modify: `backend/app/agent/prodagent/agent.py`
- Modify: `backend/app/agent/graph.py`
- Modify: `backend/app/agent/supervisor.py`

**Step 1: Define the agent interface**

```python
# backend/app/agent/agent_interface.py
from typing import Protocol, Callable

class AgentModule(Protocol):
    AGENT_NAME: str           # e.g. "memagent"
    AGENT_DESCRIPTION: str    # e.g. "LAS file analysis specialist"
    ROUTE_KEYWORDS: list[str] # e.g. ["las", "well log", "formation"]

    def build_node(self) -> Callable:
        """Return a LangGraph node function."""
        ...
```

**Step 2: Add metadata to memagent**

At the top of `backend/app/agent/memagent/agent.py`, add:

```python
AGENT_NAME = "memagent"
AGENT_DESCRIPTION = "Specialist for LAS file analysis, mechanical properties, facies plots, and well log interpretation."
ROUTE_KEYWORDS = ["las", "well log", "formation", "porosity", "mechanical", "facies", "stress", "young", "poisson", "ucs"]
```

Rename the existing entry function to `build_node`:

```python
def build_node():  # was build_mem_graph
    ...
```

**Step 3: Add metadata to prodagent**

At the top of `backend/app/agent/prodagent/agent.py`:

```python
AGENT_NAME = "prodagent"
AGENT_DESCRIPTION = "Specialist for production data, DCA forecasting, and CSV analysis."
ROUTE_KEYWORDS = ["production", "dca", "decline", "csv", "forecast", "oil rate", "gas rate", "arps"]
```

Rename:

```python
def build_node():  # was build_prod_node
    ...
```

**Step 4: Auto-discovery loader in graph.py**

```python
# backend/app/agent/graph.py
import importlib
import pkgutil
import app.agent as agent_pkg
from langgraph.graph import StateGraph, START, END
from app.agent.base import GraphState
from app.agent.supervisor import build_supervisor_node


def discover_agents() -> list[dict]:
    """Scan backend/app/agent/ subpackages for modules exposing AGENT_NAME + build_node."""
    agents = []
    pkg_path = agent_pkg.__path__
    for _, module_name, ispkg in pkgutil.iter_modules(pkg_path):
        if not ispkg:
            continue
        try:
            mod = importlib.import_module(f"app.agent.{module_name}.agent")
            if hasattr(mod, "AGENT_NAME") and hasattr(mod, "build_node"):
                agents.append({
                    "name": mod.AGENT_NAME,
                    "description": mod.AGENT_DESCRIPTION,
                    "keywords": getattr(mod, "ROUTE_KEYWORDS", []),
                    "build_node": mod.build_node,
                })
        except Exception:
            continue
    return agents


def build_unified_graph(checkpointer=None):
    agents = discover_agents()
    builder = StateGraph(GraphState)
    builder.add_node("supervisor", build_supervisor_node(agents))
    for agent in agents:
        builder.add_node(agent["name"], agent["build_node"]())
        builder.add_edge(agent["name"], END)
    builder.add_edge(START, "supervisor")
    return builder.compile(checkpointer=checkpointer)
```

**Step 5: Update supervisor to accept dynamic agent list**

In `backend/app/agent/supervisor.py`, change `build_supervisor_node` to accept agents:

```python
def build_supervisor_node(agents: list[dict] | None = None):
    # Build routing description dynamically from agent metadata
    agent_list = agents or []
    agent_descriptions = "\n".join(
        f"- {a['name']}: {a['description']} (keywords: {', '.join(a['keywords'])})"
        for a in agent_list
    )
    # Inject agent_descriptions into the supervisor system prompt
    ...
```

**Step 6: Verify discovery works**

```bash
cd backend && python -c "
from app.agent.graph import discover_agents
for a in discover_agents():
    print(a['name'], '-', a['description'])
"
```

Expected output:
```
memagent - Specialist for LAS file analysis...
prodagent - Specialist for production data...
```

**Step 7: Commit**

```bash
git add backend/app/agent/agent_interface.py \
        backend/app/agent/memagent/agent.py \
        backend/app/agent/prodagent/agent.py \
        backend/app/agent/graph.py \
        backend/app/agent/supervisor.py
git commit -m "feat: agent auto-discovery — drop a module to register a new agent"
```

---

## Execution Order

Run tasks in order — each builds on the previous:

```
Task 1 → Task 2 → Task 3 → Task 4   (summarization + titles, independent of checkpointer)
Task 5 → Task 6                      (checkpointer, then reduce history)
Task 7                               (auto-discovery, independent)
```

Tasks 1-4 and Task 7 can be done without Tasks 5-6 if checkpointer setup is deferred.

## Known Risks

- **Task 5 (checkpointer):** `AsyncPostgresSaver` requires `psycopg` (not `asyncpg`). Check `backend/pyproject.toml` — if only `asyncpg` is listed, add `psycopg[binary]` and `psycopg-pool` as dependencies before starting Task 5.
- **Task 6:** After switching to single-message passing, the first message in a new conversation works fine (no prior state). But if the checkpointer DB is wiped, existing conversations lose their LangGraph state. The UI messages table in Postgres still has the full history — you could add a recovery path that re-seeds LangGraph state from Postgres if the thread is not found in the checkpointer.
- **Task 7:** `pkgutil.iter_modules` only finds packages (folders with `__init__.py`). Each agent folder must have an `__init__.py`.
