"""
Request-scoped context for agent execution (e.g. conversation_id, csv_row_id).
Set by the messages router before calling the orchestrator; read by specialist agents (e.g. ProdAgent).
"""
import asyncio
from contextvars import ContextVar
from typing import Any

_agent_context: ContextVar[dict[str, Any]] = ContextVar(
    "agent_context", default={}
)


def set_agent_context(context: dict[str, Any]) -> None:
    """Set the current request context (e.g. conversation_id, csv_row_id)."""
    _agent_context.set(context.copy())


def get_agent_context() -> dict[str, Any]:
    """Get the current request context. Returns {} if not set."""
    return _agent_context.get().copy()


def update_agent_context(key: str, value: Any) -> None:
    """Update a single key in the live context dict (mutates in place, not a copy)."""
    _agent_context.get()[key] = value


def emit_progress(message: str) -> None:
    """
    Emit a progress status message to the SSE stream.
    Thread-safe: safe to call from sync tool functions running in a thread executor.
    No-op if no progress queue is set in the current context.
    """
    ctx = _agent_context.get()
    queue = ctx.get("progress_queue")
    loop = ctx.get("event_loop")  # captured from async context — avoids get_event_loop() in thread
    if queue is None or loop is None:
        return
    try:
        loop.call_soon_threadsafe(queue.put_nowait, message)
    except Exception:
        pass
