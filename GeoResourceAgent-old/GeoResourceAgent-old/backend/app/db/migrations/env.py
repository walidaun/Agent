import os
from logging.config import fileConfig

from sqlalchemy import engine_from_config, pool
from alembic import context
from dotenv import load_dotenv

load_dotenv()

# Alembic Config object
config = context.config

# Set up logging from alembic.ini
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# --- Import all models so Alembic can see them for autogenerate ---
from app.db.session import Base  # noqa: F401 — must import Base first
import app.models.user            # noqa: F401
import app.models.conversation    # noqa: F401
import app.models.message         # noqa: F401

target_metadata = Base.metadata

# --- Build a sync DB URL from .env ---
# Our app uses sqlite+aiosqlite:// (async driver) but Alembic needs the sync driver.
_async_url = os.getenv("DATABASE_URL", "sqlite:///./dev.db")
_sync_url = _async_url.replace("sqlite+aiosqlite", "sqlite")
config.set_main_option("sqlalchemy.url", _sync_url)


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
