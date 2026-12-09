\# GeoResourceAgent — Restructure & Hardening Plan

## Context

The agent layer (supervisor, memagent, prodagent, LangGraph graph, SSE streaming) is solid and stays untouched.
Everything else — folder organisation, infrastructure, tests, CI — needs a proper pass.
`src/` is left alone for now (old tooling, separate concern).

---

## Target Structure

```
GeoResourceAgent/
├── .github/
│   └── workflows/
│       ├── ci.yml                  # lint + typecheck + tests on every PR
│       └── deploy.yml              # future: build & deploy on merge to main
│
├── backend/
│   ├── app/
│   │   ├── agent/                  # untouched — already clean
│   │   │   ├── base.py
│   │   │   ├── context.py
│   │   │   ├── graph.py
│   │   │   ├── registry.py
│   │   │   ├── supervisor.py
│   │   │   ├── memagent/
│   │   │   │   ├── agent.py
│   │   │   │   ├── tools.py
│   │   │   │   └── data/
│   │   │   │       ├── curve_aliases.json
│   │   │   │       └── formation_tops.csv
│   │   │   ├── prodagent/
│   │   │   │   └── agent.py
│   │   │   └── orchestrator/
│   │   │       └── orchestrator.py
│   │   │
│   │   ├── core/                   # NEW — replaces scattered config + auth
│   │   │   ├── config.py           # moved from app/config.py
│   │   │   ├── security.py         # moved from app/utils/auth.py
│   │   │   └── exceptions.py       # NEW — custom HTTP exceptions
│   │   │
│   │   ├── db/                     # NEW — replaces flat db.py
│   │   │   ├── session.py          # engine + get_db (moved from app/db.py)
│   │   │   └── migrations/         # Alembic lives here
│   │   │       └── versions/
│   │   │
│   │   ├── models/                 # untouched
│   │   ├── routers/                # untouched
│   │   ├── schemas/                # untouched
│   │   └── main.py
│   │
│   ├── tests/                      # NEW
│   │   ├── conftest.py             # test DB setup + shared fixtures
│   │   ├── unit/
│   │   │   ├── test_supervisor.py
│   │   │   ├── test_memagent_tools.py
│   │   │   └── test_prodagent.py
│   │   └── integration/
│   │       ├── test_auth.py
│   │       ├── test_conversations.py
│   │       └── test_messages.py
│   │
│   ├── alembic.ini
│   ├── pyproject.toml
│   ├── Dockerfile
│   └── .env.example
│
├── frontend/
│   ├── src/
│   │   ├── api/
│   │   │   ├── client.ts           # NEW — base fetch client with auth header
│   │   │   ├── conversations.ts
│   │   │   ├── messages.ts
│   │   │   └── files.ts
│   │   │
│   │   ├── components/             # reusable UI only — not pages
│   │   │   ├── chat/               # ChatMessage, MessageInput, MessageList, ThinkingBox
│   │   │   ├── layout/             # Sidebar, TitleBar, ConversationList, RunningTableList
│   │   │   ├── agents/             # AgentsPanel
│   │   │   └── ui/                 # NEW — Button, Modal, Spinner primitives
│   │   │
│   │   ├── pages/                  # NEW — top-level views (not reusable components)
│   │   │   ├── LoginPage.tsx       # moved from components/LoginPage/
│   │   │   └── ChatPage.tsx        # extracted from components/MainWindow/
│   │   │
│   │   ├── hooks/                  # NEW — data fetching + state logic out of components
│   │   │   ├── useConversations.ts
│   │   │   ├── useMessages.ts
│   │   │   └── useStream.ts
│   │   │
│   │   ├── types/                  # NEW — TypeScript interfaces, one place
│   │   │   ├── conversation.ts
│   │   │   ├── message.ts
│   │   │   └── user.ts
│   │   │
│   │   ├── context/                # untouched
│   │   ├── App.tsx
│   │   └── main.tsx
│   │
│   ├── package.json
│   ├── vite.config.ts
│   └── Dockerfile
│
├── docker-compose.yml              # NEW — spin up everything with one command
├── docker-compose.prod.yml         # NEW — production overrides (Postgres, etc.)
├── .env.example
└── README.md
```

---

## Phases

### Phase 1 — Backend restructure
Pure file moves. Zero logic changes.

- [ ] Create `app/core/` — move `config.py` → `core/config.py`, `utils/auth.py` → `core/security.py`, add `core/exceptions.py`
- [ ] Create `app/db/` — move `db.py` → `db/session.py`
- [ ] Fix all imports across the backend that reference old paths
- [ ] Delete `app/utils/mockdata.py`
- [ ] Clean up `app/seed.py` (dev-only, guard with env flag)
- [ ] Verify: `uvicorn app.main:app` still starts and responds

### Phase 2 — Alembic
- [ ] Add `alembic` to `pyproject.toml`
- [ ] `alembic init app/db/migrations`
- [ ] Configure `alembic.ini` + `env.py` to use app models and DATABASE_URL
- [ ] Generate first migration: `alembic revision --autogenerate -m "initial"`
- [ ] Replace raw `Base.metadata.create_all` in `main.py` with `alembic upgrade head`
- [ ] Verify: fresh run creates tables via migration

### Phase 3 — Frontend restructure
Pure file moves. Zero logic changes.

- [ ] Create `src/pages/` — move `LoginPage`, extract `ChatPage` from `MainWindow`
- [ ] Create `src/hooks/` — extract fetch + stream logic from components
- [ ] Create `src/types/` — centralise TypeScript interfaces
- [ ] Create `src/api/client.ts` — base client with auth header injection
- [ ] Reorganise `components/` into `chat/`, `layout/`, `agents/`, `ui/`
- [ ] Remove `src/mocks/` (or move outside `src/`)
- [ ] Verify: `npm run dev` still works end to end

### Phase 4 — Docker
- [ ] `backend/Dockerfile`
- [ ] `frontend/Dockerfile`
- [ ] `docker-compose.yml` at project root (backend + frontend + postgres)
- [ ] `docker-compose.prod.yml` for production overrides
- [ ] Verify: `docker-compose up` boots the full stack

### Phase 5 — CI
- [ ] `.github/workflows/ci.yml`
  - Backend: `ruff check`, `mypy`, `pytest tests/unit/`, `pytest tests/integration/`
  - Frontend: `tsc --noEmit`, `eslint src/`
- [ ] Runs on every push + every PR to `main` and `agent`

### Phase 6 — Tests
- [ ] `backend/tests/conftest.py` — in-memory SQLite test DB + async fixtures
- [ ] Unit: `test_supervisor.py` — routing decisions
- [ ] Unit: `test_memagent_tools.py` — tool output shapes
- [ ] Integration: `test_auth.py` — register + login flow
- [ ] Integration: `test_conversations.py` — CRUD
- [ ] Integration: `test_messages.py` — create message + stream endpoint

---

## What never changes

The agent layer is already production-quality. These files are not touched:

- `app/agent/supervisor.py`
- `app/agent/graph.py`
- `app/agent/registry.py`
- `app/agent/base.py`
- `app/agent/context.py`
- `app/agent/memagent/agent.py`
- `app/agent/memagent/tools.py`
- `app/agent/prodagent/agent.py`
- `app/agent/orchestrator/orchestrator.py`

---

## Tech stack (final)

| Layer | Technology |
|-------|-----------|
| Frontend | React 19 + TypeScript + Vite + Tailwind CSS 4 |
| Data fetching | TanStack Query (to add) |
| Backend | FastAPI + uvicorn |
| ORM | SQLAlchemy async |
| Migrations | Alembic |
| DB (dev) | SQLite + aiosqlite |
| DB (prod) | PostgreSQL |
| Agent framework | LangGraph + LangChain |
| LLM | OpenAI gpt-4o-mini (routing) + stronger model for specialists TBD |
| Web search | DuckDuckGo via ddgs |
| Containers | Docker + docker-compose |
| CI | GitHub Actions |
| Testing | pytest + pytest-asyncio (backend), vitest (frontend TBD) |
