from fastapi import APIRouter, Depends, HTTPException
from typing import List
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import verify_access_token
from app.db.session import get_db
from app.schemas.conversations import (
    ConversationCreateRequest,
    ConversationResponse,
    ConversationUpdateRequest,
)
from app.models import Conversation as ConversationModel, User as UserModel
from app.core.security import get_current_user

router = APIRouter(
    prefix="/api/v1/conversations",
    tags=["conversations"],
)

@router.get("/", response_model=List[ConversationResponse])
async def list_conversations(db: AsyncSession = Depends(get_db), current_user: UserModel = Depends(get_current_user)):
    stmt = select(ConversationModel).where(ConversationModel.user_id == current_user.user_id).order_by(ConversationModel.created_at.asc())
    result = await db.execute(stmt)
    records = result.scalars().all()
    return [
        ConversationResponse(
            id=conv.conversation_id,
            title=conv.title,
            created_at=conv.created_at
        )
        for conv in records
    ]

@router.post("/", response_model=ConversationResponse)
async def create_conversation(payload: ConversationCreateRequest, db: AsyncSession = Depends(get_db), current_user: UserModel = Depends(get_current_user)):
    title = (payload.title or "").strip()
    if not title or title.lower() == "new chat":
        count_stmt = select(ConversationModel).where(ConversationModel.user_id == current_user.user_id)
        count_result = await db.execute(count_stmt)
        count = len(count_result.scalars().all())
        title = f"Chat {count + 1}"
    new_conversation = ConversationModel(
        title=title,
        user_id=current_user.user_id,
        created_at=datetime.now(timezone.utc),
    )
    db.add(new_conversation)
    await db.commit()
    await db.refresh(new_conversation)

    return ConversationResponse(
        id=new_conversation.conversation_id,
        title=new_conversation.title,
        created_at=new_conversation.created_at,
    )   

#not used
@router.get("/{conversation_id}", response_model=ConversationResponse)
async def get_conversation(conversation_id: int, db: AsyncSession = Depends(get_db), current_user: UserModel = Depends(get_current_user)):
    stmt = select(ConversationModel).where(ConversationModel.conversation_id == conversation_id)
    result = await db.execute(stmt)
    conversation = result.scalar_one_or_none()
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return ConversationResponse(
        id=conversation.conversation_id,
        title=conversation.title,
        created_at=conversation.created_at,
    )

@router.patch("/{conversation_id}", response_model=ConversationResponse)
async def update_conversation(conversation_id: int, payload: ConversationUpdateRequest, db: AsyncSession = Depends(get_db), current_user: UserModel = Depends(get_current_user)):
    stmt = select(ConversationModel).where(
        ConversationModel.conversation_id == conversation_id,
        ConversationModel.user_id == current_user.user_id,
    )
    result = await db.execute(stmt)
    conversation = result.scalar_one_or_none()
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")

    if payload.title is not None:
        conversation.title = payload.title
    await db.commit()
    await db.refresh(conversation)

    return ConversationResponse(
        id=conversation.conversation_id,
        title=conversation.title,
        created_at=conversation.created_at,
    )

@router.delete("/{conversation_id}")
async def delete_conversation(conversation_id: int, db: AsyncSession = Depends(get_db), current_user: UserModel = Depends(get_current_user)):
    stmt = select(ConversationModel).where(
        ConversationModel.conversation_id == conversation_id,
        ConversationModel.user_id == current_user.user_id,
    )
    result = await db.execute(stmt)
    conversation = result.scalar_one_or_none()
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    db.delete(conversation)
    await db.commit()
    return {"detail": f"Conversation {conversation_id} deleted."}
