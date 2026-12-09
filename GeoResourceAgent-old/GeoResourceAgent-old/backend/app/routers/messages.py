import asyncio
import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import List, AsyncIterator, AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Message as MessageModel
from app.models import Conversation as ConversationModel
from app.models import User
from app.models.generated_plot import GeneratedPlot
from app.db.session import get_db
from app.utils.summarization import summarize_messages
from app.schemas.messages import (
    MessageCreateRequest,
    MessageResponse,
    ListMessages
)
from app.core.security import get_current_user, verify_access_token
from app.agent.registry import registry
from app.utils.prod_db import register_csv_for_prod_agent, is_csv_attachment

_PLOT_ID_RE = re.compile(r"/api/v1/files/plot/([a-f0-9\-]{36})")

logger = logging.getLogger("geoagent.messages")

STREAM_CHUNK_TIMEOUT = 120  # seconds to wait for the next chunk before killing the stream


async def _with_timeout(ait, timeout: float) -> AsyncGenerator:
    """Wrap an async iterator so each chunk times out individually."""
    while True:
        try:
            yield await asyncio.wait_for(ait.__anext__(), timeout=timeout)
        except StopAsyncIteration:
            break
        except asyncio.TimeoutError:
            raise TimeoutError(f"Agent stream stalled for over {timeout}s")

# Prefix we inject into user message when they attach a LAS file; used to extract path from history.
LAS_PATH_PREFIX = "[Attached LAS file path for analysis: "
LAS_PATH_SUFFIX = "]"
# Non-LAS tables (measured pore pressure / stress, etc.) attached alongside or after a LAS file.
DATA_PATH_PREFIX = "[Attached data file path: "


def _split_attachments(paths: list[str]) -> tuple[list[str], list[str]]:
    """Split attachment paths into (LAS files, other data tables such as csv/txt/xlsx)."""
    las, data = [], []
    for p in paths:
        ext = os.path.splitext(p.strip())[1].lower()
        # extension-less uploads keep the old behaviour (treated as LAS)
        (las if ext in (".las", "") else data).append(p)
    return las, data


def get_all_data_paths_from_message_history(messages: list[dict]) -> list[str]:
    """All measurement/data table paths injected anywhere in the history (most recent last, deduped)."""
    found: list[str] = []
    for msg in messages:
        content = msg.get("content") or ""
        start = 0
        while True:
            idx = content.find(DATA_PATH_PREFIX, start)
            if idx == -1:
                break
            idx += len(DATA_PATH_PREFIX)
            end = content.find(LAS_PATH_SUFFIX, idx)
            if end == -1:
                break
            p = content[idx:end].strip()
            if p and p not in found:
                found.append(p)
            start = end + 1
    return found


def get_las_path_from_message_history(messages: list[dict]) -> str | None:
    """
    Extract the last LAS file path from conversation history (from our injected suffix in message content).
    Used so follow-up messages (e.g. "use all") still have the path for MemAgent when the user did not
    attach a file on the current message.
    """
    for msg in reversed(messages):
        content = msg.get("content") or ""
        start = content.find(LAS_PATH_PREFIX)
        if start != -1:
            start += len(LAS_PATH_PREFIX)
            end = content.find(LAS_PATH_SUFFIX, start)
            if end != -1:
                path = content[start:end].strip()
                if path:
                    return path
    return None


def get_all_las_paths_from_message_history(messages: list[dict]) -> list[str]:
    """Extract all LAS file paths from the last message that contained attachments."""
    for msg in reversed(messages):
        content = msg.get("content") or ""
        paths = []
        start = 0
        while True:
            idx = content.find(LAS_PATH_PREFIX, start)
            if idx == -1:
                break
            idx += len(LAS_PATH_PREFIX)
            end = content.find(LAS_PATH_SUFFIX, idx)
            if end == -1:
                break
            path = content[idx:end].strip()
            if path:
                paths.append(path)
            start = end + 1
        if paths:
            return paths
    return []


async def _get_and_update_summary(db: AsyncSession, conversation_id: int, openai_messages: list[dict]) -> list[dict]:
    """Summarize long conversations and persist the updated summary. Returns trimmed messages."""
    stmt = select(ConversationModel).where(ConversationModel.conversation_id == conversation_id)
    result = await db.execute(stmt)
    conv = result.scalar_one_or_none()
    existing_summary = (conv.summary or "") if conv else ""

    new_summary, trimmed = await summarize_messages(openai_messages, existing_summary)

    if conv and new_summary != existing_summary:
        conv.summary = new_summary
        await db.commit()

    return trimmed


async def _maybe_generate_title(db: AsyncSession, conversation_id: int, openai_messages: list[dict]) -> None:
    """Generate a real title after first exchange if title is still the default 'Chat N'."""
    if len(openai_messages) < 2:
        return
    stmt = select(ConversationModel).where(ConversationModel.conversation_id == conversation_id)
    result = await db.execute(stmt)
    conv = result.scalar_one_or_none()
    if not conv or not conv.title.startswith("Chat "):
        return

    first_user = next((m["content"][:300] for m in openai_messages if m.get("role") == "user"), None)
    if not first_user:
        return

    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": (
            f"Generate a short title (4-6 words) for a conversation that starts with: '{first_user}'. "
            "Return only the title, no quotes, no punctuation at end."
        )}],
        temperature=0.3,
        max_tokens=20,
    )
    title = response.choices[0].message.content.strip()
    if title:
        conv.title = title
        await db.commit()


async def _register_plots(
    db: AsyncSession,
    agent_content: str,
    conversation_id: int,
    user_id: int | None,
) -> None:
    """Extract plot_ids from agent response and insert DB records for any not yet tracked."""
    plot_ids = _PLOT_ID_RE.findall(agent_content)
    if not plot_ids:
        return
    existing = (await db.execute(
        select(GeneratedPlot.plot_id).where(GeneratedPlot.plot_id.in_(plot_ids))
    )).scalars().all()
    existing_set = set(existing)
    for pid in plot_ids:
        if pid not in existing_set:
            db.add(GeneratedPlot(
                plot_id=pid,
                conversation_id=conversation_id,
                user_id=user_id,
                created_at=datetime.now(timezone.utc),
            ))
    await db.commit()


router = APIRouter(
    prefix="/api/v1/conversations/{conversation_id}/messages",
    tags=["messages"],
)

@router.get("/", response_model=List[MessageResponse])
async def list_messages(
    conversation_id: int,
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
):
    """
    List all messages in a conversation.
    """
    stmt = (
        select(MessageModel)
        .where(MessageModel.conversation_id == conversation_id)
        .order_by(MessageModel.timestamp.asc())
    )
    result = await db.execute(stmt)
    records = result.scalars().all()
    return [
        MessageResponse(
            id=msg.message_id,
            conversation_id=msg.conversation_id,
            content=msg.content,
            created_at=msg.timestamp,
            type=msg.type
        )
        for msg in records
    ]

@router.post("/", response_model=MessageResponse)
async def create_message(
        payload: MessageCreateRequest,
        db: AsyncSession = Depends(get_db),
        current_user: User = Depends(get_current_user)):
    """
    Create a new message in a conversation.
    """
    # Debug: log incoming request (visible in CLI when running uvicorn)
    logger.info(
        "create_message: conversation_id=%s content_len=%s attachment_path=%s",
        payload.conversation_id,
        len(payload.content),
        getattr(payload, "attachment_path", None),
    )

    # 1. Save user message to DB
    new_message = MessageModel(
        conversation_id=payload.conversation_id,
        type="user",
        content=payload.content,
        timestamp=datetime.now(timezone.utc),
    )
    db.add(new_message)
    await db.commit()
    await db.refresh(new_message)

    # 2. Fetch conversation history for context
    stmt = (
        select(MessageModel)
        .where(MessageModel.conversation_id == payload.conversation_id)
        .order_by(MessageModel.timestamp.asc())
    )
    result = await db.execute(stmt)
    history = result.scalars().all()

    # 3. Convert to OpenAI message format
    openai_messages = []
    for msg in history:
        if msg.type == "user":
            role = "user"
        else:
            role = "assistant"
        openai_messages.append({"role": role, "content": msg.content})

    # Summarize long conversations
    openai_messages = await _get_and_update_summary(db, payload.conversation_id, openai_messages)

    # If attachment is CSV: register in prod agent running table and pass csv_row_id in context.
    # If attachment is LAS (or other): inject path(s) so orchestrator can use call_mem_agent.

    # Resolve las_paths: prefer explicit list, fall back to single attachment_path (dedup, preserve order)
    las_paths = list(dict.fromkeys(payload.attachment_paths)) if payload.attachment_paths else []
    if not las_paths and payload.attachment_path and not is_csv_attachment(payload.attachment_path):
        las_paths = [payload.attachment_path]
    las_paths, data_paths = _split_attachments(las_paths)

    csv_row_id = None
    if payload.attachment_path and is_csv_attachment(payload.attachment_path):
        csv_row_id = register_csv_for_prod_agent(
            payload.conversation_id,
            payload.attachment_path,
        )
        logger.debug("Registered CSV for prod agent: conversation_id=%s csv_row_id=%s", payload.conversation_id, csv_row_id)
    elif (las_paths or data_paths) and openai_messages and openai_messages[-1].get("role") == "user":
        path_tags = "".join(
            f"\n\n{LAS_PATH_PREFIX}{p}{LAS_PATH_SUFFIX}" for p in las_paths
        ) + "".join(f"\n\n{DATA_PATH_PREFIX}{p}{LAS_PATH_SUFFIX}" for p in data_paths)
        openai_messages[-1] = {
            **openai_messages[-1],
            "content": openai_messages[-1]["content"] + path_tags,
        }
        # Persist paths in DB so follow-up messages can recover them from history
        new_message.content = openai_messages[-1]["content"]
        db.add(new_message)
        await db.commit()
        logger.debug("Injected attachment paths into last user message: %s", las_paths)

    # For follow-up messages with no attachment, recover paths from history
    if not las_paths:
        las_paths = get_all_las_paths_from_message_history(openai_messages)

    attachment_paths = las_paths

    # 4. Get agent response from orchestrator (pass attachment paths and context for prod agent)
    orchestrator = registry.get("orchestrator")
    context = {"conversation_id": payload.conversation_id, "csv_row_id": csv_row_id, "data_paths": get_all_data_paths_from_message_history(openai_messages)}
    # Only send the new message to the orchestrator — checkpointer handles history
    new_msg_only = [openai_messages[-1]] if openai_messages else openai_messages
    agent_content = await orchestrator.run(
        new_msg_only,
        attachment_paths=attachment_paths,
        context=context,
    )

    # 5. Save agent response to DB
    agent_message = MessageModel(
        conversation_id=payload.conversation_id,
        type="agent",
        content=agent_content,
        timestamp=datetime.now(timezone.utc),
    )
    db.add(agent_message)
    await db.commit()
    await db.refresh(agent_message)

    await _maybe_generate_title(db, payload.conversation_id, openai_messages)
    await _register_plots(db, agent_content, payload.conversation_id, current_user.user_id if current_user else None)

    # 6. Return the agent response
    return MessageResponse(
        id=agent_message.message_id,
        conversation_id=agent_message.conversation_id,
        type=agent_message.type,
        content=agent_message.content,
        created_at=agent_message.timestamp,
    )


async def _stream_response_events(
    payload: MessageCreateRequest,
    db: AsyncSession,
    user_id: int | None = None,
) -> AsyncIterator[str]:
    """Build openai_messages and stream orchestrator tokens; save agent message at end."""
    try:
        # 1. Save user message
        new_message = MessageModel(
            conversation_id=payload.conversation_id,
            type="user",
            content=payload.content,
            timestamp=datetime.now(timezone.utc),
        )
        db.add(new_message)
        await db.commit()
        await db.refresh(new_message)

        # 2. Fetch history and build openai_messages (same as create_message)
        stmt = (
            select(MessageModel)
            .where(MessageModel.conversation_id == payload.conversation_id)
            .order_by(MessageModel.timestamp.asc())
        )
        result = await db.execute(stmt)
        history = result.scalars().all()
        openai_messages = []
        for msg in history:
            role = "user" if msg.type == "user" else "assistant"
            openai_messages.append({"role": role, "content": msg.content})

        # Summarize long conversations
        openai_messages = await _get_and_update_summary(db, payload.conversation_id, openai_messages)

        # Resolve las_paths: prefer explicit list, fall back to single attachment_path (dedup, preserve order)
        las_paths = list(dict.fromkeys(payload.attachment_paths)) if payload.attachment_paths else []
        if not las_paths and payload.attachment_path and not is_csv_attachment(payload.attachment_path):
            las_paths = [payload.attachment_path]
        las_paths, data_paths = _split_attachments(las_paths)

        csv_row_id = None
        if payload.attachment_path and is_csv_attachment(payload.attachment_path):
            csv_row_id = register_csv_for_prod_agent(
                payload.conversation_id,
                payload.attachment_path,
            )
        elif (las_paths or data_paths) and openai_messages and openai_messages[-1].get("role") == "user":
            path_tags = "".join(
                f"\n\n{LAS_PATH_PREFIX}{p}{LAS_PATH_SUFFIX}" for p in las_paths
            ) + "".join(f"\n\n{DATA_PATH_PREFIX}{p}{LAS_PATH_SUFFIX}" for p in data_paths)
            openai_messages[-1] = {
                **openai_messages[-1],
                "content": openai_messages[-1]["content"] + path_tags,
            }
            new_message.content = openai_messages[-1]["content"]
            db.add(new_message)
            await db.commit()

        # For follow-up messages with no attachment, recover paths from history
        if not las_paths:
            las_paths = get_all_las_paths_from_message_history(openai_messages)

        attachment_paths = las_paths

        # 3. Stream tokens from orchestrator
        orchestrator = registry.get("orchestrator")
        context = {"conversation_id": payload.conversation_id, "csv_row_id": csv_row_id, "data_paths": get_all_data_paths_from_message_history(openai_messages)}
        # Only send the new message to the orchestrator — checkpointer handles history
        new_msg_only = [openai_messages[-1]] if openai_messages else openai_messages
        full_content: list[str] = []
        try:
            async for event in _with_timeout(
                orchestrator.run_stream(
                    new_msg_only,
                    attachment_paths=attachment_paths,
                    context=context,
                ),
                STREAM_CHUNK_TIMEOUT,
            ):
                if isinstance(event, dict):
                    event_type = event.get("type", "token")
                    content = event.get("content", "")
                else:
                    event_type = "token"
                    content = event
                if event_type == "token":
                    full_content.append(content)
                    yield f"data: {json.dumps({'type': 'token', 'content': content})}\n\n"
                elif event_type in ("progress", "thinking"):
                    yield f"data: {json.dumps({'type': 'thinking', 'content': content})}\n\n"
        except Exception as e:
            logger.exception("Stream error: %s", e)
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"
            return

        agent_content = "".join(full_content)

        # 4. Save agent message
        agent_message = MessageModel(
            conversation_id=payload.conversation_id,
            type="agent",
            content=agent_content,
            timestamp=datetime.now(timezone.utc),
        )
        db.add(agent_message)
        await db.commit()
        await db.refresh(agent_message)

        await _maybe_generate_title(db, payload.conversation_id, openai_messages)
        await _register_plots(db, agent_content, payload.conversation_id, user_id)

        # 5. Send done event with final message
        yield f"data: {json.dumps({'type': 'done', 'message_id': agent_message.message_id, 'content': agent_content, 'created_at': agent_message.timestamp.isoformat()})}\n\n"
    finally:
        await db.close()


@router.post("/stream")
async def create_message_stream(
    conversation_id: int,
    payload: MessageCreateRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Create a message and stream the agent reply as SSE.
    Request body: same as POST / (conversation_id, content, optional attachment_path).
    Events: data: {"type":"token","content":"..."} then data: {"type":"done","message_id":...,"content":...,"created_at":...}
    """
    if payload.conversation_id != conversation_id:
        raise HTTPException(400, "conversation_id in path and body must match")
    user_id = current_user.user_id if current_user else None
    return StreamingResponse(
        _stream_response_events(payload, db, user_id=user_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


#not used yet
@router.get("/{message_id}", response_model=MessageResponse)
async def get_message(conversation_id: int, message_id: int, db: AsyncSession = Depends(get_db)):
    """
    Retrieve a single message by ID.
    """
    stmt = (
        select(MessageModel)
        .where(
            MessageModel.conversation_id == conversation_id,
            MessageModel.message_id == message_id,
        )
    )
    result = await db.execute(stmt)
    message = result.scalar_one_or_none()
    if not message:
        raise HTTPException(status_code=404, detail="Message not found")
    return MessageResponse(
        id=message.message_id,
        conversation_id=message.conversation_id,
        type=message.type,
        content=message.content,
        created_at=message.timestamp,
    )
