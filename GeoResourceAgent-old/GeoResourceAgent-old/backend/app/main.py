import os
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from alembic.config import Config
from alembic import command

from app.routers import users, conversations, messages, files, health, running_tables
from app.db.seed import seed_fake_data
from app.agent.orchestrator.orchestrator import OrchestratorAgent
from app.agent.registry import registry

from dotenv import load_dotenv
load_dotenv(".env")

if os.getenv("DEBUG", "").lower() in ("1", "true", "yes"):
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("geoagent").setLevel(logging.INFO)


def _run_migrations():
    """Apply any pending Alembic migrations at startup."""
    alembic_cfg = Config(os.path.join(os.path.dirname(__file__), "..", "alembic.ini"))
    command.upgrade(alembic_cfg, "head")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _run_migrations()
    await seed_fake_data()

    orchestrator = OrchestratorAgent()
    registry.register("orchestrator", orchestrator)
    yield


app = FastAPI(
    title="GeoResourceAgent API",
    version="1.0.0",
    lifespan=lifespan,
)


# CORS
origins = os.getenv("FRONTEND_ORIGINS", "").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include all routers
app.include_router(users.router)
app.include_router(conversations.router)
app.include_router(messages.router)
app.include_router(files.router)
app.include_router(health.router)
app.include_router(running_tables.router)


