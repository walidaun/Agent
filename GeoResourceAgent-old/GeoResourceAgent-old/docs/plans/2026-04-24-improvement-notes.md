# Improvement Notes

Things worth changing before we consider this production-ready. Not in priority order yet — we'll decide that after we've listed everything.

---

## 1. Multi-Agent Architecture: Switch to LangGraph Command/Handoff Pattern

**Current state:**
- "Agent-as-tool" pattern — Orchestrator wraps MemAgent and ProdAgent as plain `@tool` functions
- Orchestrator routes once, calls the specialist like a function, gets a string back, done
- No real collaboration between agents — it's a router with sub-functions, not a true multi-agent system

**What it should be:**
- Each agent is a proper LangGraph graph node
- Agents pass control to each other using `Command(goto=..., update=...)`
- Shared graph state across agents, not just passing message strings
- Supports supervisor patterns, parallel agents, feedback loops
- Agents can hand back to Orchestrator mid-task if needed

**Why it matters:**
- For a product we're selling, it needs to actually be a multi-agent system
- Enables much more flexible and intelligent workflows
- Foundation for adding new agents cleanly

**Streaming and thinking are blocked by this — fixed automatically by the refactor:**

Two UX problems that look like frontend issues are actually caused by this architecture:

1. **Fake token streaming** — MemAgent runs via `mem_agent.run()` which calls `graph.ainvoke()` internally. `ainvoke` is blocking — it waits for the full response, returns one string, and the orchestrator fake-streams it in 80-char Python chunks. Real tokens are gone by the time the orchestrator sees anything. Cannot be fixed without the refactor.

2. **No real thinking content** — the thinking box only shows manual labels ("Calling MemAgent...") because that's all the orchestrator emits. The actual LLM reasoning before tool selection, and all of MemAgent's internal reasoning, happen inside isolated graphs that are already finished by the time anything reaches the SSE stream.

**Why the refactor fixes both automatically:**

With a unified graph, there is one `graph.astream_events()` call at the top level. LangGraph emits `on_chat_model_stream` events for every LLM call across every node, and tags each event with `event["metadata"]["langgraph_node"]`. You just filter:

```python
if event["metadata"].get("langgraph_node") == "supervisor":
    yield {"type": "thinking", ...}   # supervisor reasoning → thinking box
elif event["metadata"].get("langgraph_node") == "memagent":
    yield {"type": "token", ...}      # memagent answer → streamed response
```

This already works on the current single-graph orchestrator (`orchestrator.py:248` uses `astream_events` with `version="v2"`). The metadata is already there. MemAgent just needs to be a node instead of a hidden tool call for its events to appear in the stream.

---

## 2. Prompt Rigidity: Redesign Agent Prompts from Scripts to Principles

**Current state:**
- MemAgent system prompt has 9 numbered rules that hardcode the exact conversation flow
- Rules dictate the exact questions to ask, the exact order to call tools, the exact wording
- The LLM is executing a decision tree, not reasoning
- Result: same exact phrasing every time ("Would you like the depth in feet or meters?"), robotic feel

**What it should be:**
- Give the LLM the goal, domain context, and available tools
- Let it reason about what to do next based on the conversation
- Use examples instead of rigid rules where guidance is needed
- The agent should adapt its language naturally, not repeat a script

**Why it matters:**
- Currently feels like a chatbot, not an intelligent agent
- Users will notice — especially for a paid product
- Natural conversation is a baseline expectation

---

## 3. Test Suite: Write Meaningful Tests Before Refactoring

**Current state:**
- Zero tests anywhere in the project
- No way to know if a change breaks something — flying blind

**What to build (in priority order):**

1. **Layer 1 — Pure logic tests (highest value, easiest to write):**
   - `tools.py` functions: `Calculate_mechanical_Prop`, `get_formation_and_tops`, `_auto_select_curve`, `detect_curve_duplicates`, `_normalize_depth_unit`
   - Use real LAS file fixtures, assert on known outputs
   - These are the most critical — a bug here breaks everything downstream

2. **Layer 2 — API endpoint tests:**
   - Use FastAPI `TestClient` (no server needed)
   - Mock the orchestrator so tests don't call OpenAI
   - Cover: file upload, plot serving, message stream, conversation CRUD

3. **Layer 3 — Agent behavior tests (do last):**
   - Mock LLM responses, assert agent calls the right tools in the right order
   - e.g. "given this conversation, MemAgent calls `compute_mechanical_properties` before `create_facies_plots`"

4. **Frontend:**
   - At minimum: `tsc --noEmit` (TypeScript compilation passes)
   - React Testing Library for `MessageInput` (sends correct payload) and `ChatMessage` (renders plots)

**Why it matters:**
- Safety net for the architecture refactor — refactor, run tests, know nothing broke
- Baseline confidence before onboarding other developers
- Catches regressions in LAS curve logic which is easy to silently break

---

## 4. CI/CD Pipeline: GitHub Actions on Every Pull Request

**Current state:**
- No automated checks — anyone can merge anything without verification

**What to build:**
```
On every PR:
  backend-checks:
    - Install deps (Poetry)
    - Run pytest (backend/tests/)
    - Fail PR if any test fails

  frontend-checks:
    - npm install
    - tsc --noEmit (type check, catches type errors)
    - Run frontend tests if they exist

  Block merge if any check fails
```

**Why it matters:**
- As the team grows, PRs need a gate so broken code can't land on main
- Pairs with the test suite — tests are only useful if they're enforced
- Standard expectation for any product being sold to users

---

## 5. Backend Bug Fixes (Known Issues)

These are confirmed bugs in the current codebase that need fixing:

- **B1** — Missing `comparison-table` route in `files.py`: MemAgent generates URLs for `/api/v1/files/comparison-table/{id}` but the endpoint doesn't exist — always 404s
- **B2** — `get_message` endpoint broken: sync function with async DB session + references `msg.sender` (field is `msg.type`)
- **B3** — `download_file` always 404s: files saved as `{id}.las` / `{id}.csv` but download looks for `{id}` with no extension

---

## 6. Frontend Bug Fixes (Known Issues)

- **F1** — `displayList` computed but never used in `MessageList.tsx:67` — streaming messages can render in wrong order
- **F2/F3** — Mock API handlers broken (wrong content type for login, missing `/` on register) — irrelevant if mocks are disabled
- **F4** — No stream timeout in `conversations.ts` — UI hangs forever if server stalls
- **F5** — `attachment_path` (singular) vs `attachment_paths` (array) mismatch between two send endpoints
- **F6** — Race condition in `ConversationList.tsx` — rapid switching can overwrite list with stale data
- **F7** — setState on unmounted component during stream — memory leak if user switches conversation mid-stream
- **F10** — `createContext(null)` with no generic type in `UserContext.tsx` — breaks type inference everywhere
- **F11** — `setUser` and `setToken` exposed on context — any component can bypass auth logic
- **F12** — Unhandled rejection in login: token set but user null = `isAuthenticated` true with no user
