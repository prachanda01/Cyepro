import json
from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.database import get_db
from app.models import Conversation, Message, User
from app.schemas import (
    ChatQueryRequest,
    ChatQueryResponse,
    ConversationDetailOut,
    ConversationOut,
    MessageOut,
    SourceReference,
)
from app.services.rag_agent import generate_consultant_reply, serialize_sources
from app.services.vector_store import retrieve_relevant_chunks

router = APIRouter(prefix="/api/chat", tags=["AI Chat"])


def _parse_sources(sources_json: str | None) -> List[SourceReference]:
    if not sources_json:
        return []
    try:
        raw = json.loads(sources_json)
        return [SourceReference(**item) for item in raw]
    except Exception:
        return []


def _to_message_out(msg: Message) -> MessageOut:
    return MessageOut(
        id=msg.id,
        role=msg.role,
        content=msg.content,
        sources=_parse_sources(msg.sources_json),
        model_used=msg.model_used,
        created_at=msg.created_at,
    )


@router.get("/conversations", response_model=List[ConversationOut])
def list_conversations(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    rows = (
        db.query(Conversation, func.count(Message.id).label("msg_count"))
        .outerjoin(Message, Message.conversation_id == Conversation.id)
        .filter(Conversation.user_id == current_user.id)
        .group_by(Conversation.id)
        .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
        .all()
    )
    return [
        ConversationOut(
            id=conv.id,
            title=conv.title,
            created_at=conv.created_at,
            updated_at=conv.updated_at,
            message_count=int(cnt),
        )
        for conv, cnt in rows
    ]


@router.post("/conversations", response_model=ConversationOut, status_code=status.HTTP_201_CREATED)
def create_conversation(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    conv = Conversation(user_id=current_user.id, title="New Consultation")
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return ConversationOut(
        id=conv.id,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        message_count=0,
    )


@router.get("/conversations/{conv_id}", response_model=ConversationDetailOut)
def get_conversation(
    conv_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    conv = (
        db.query(Conversation)
        .filter(Conversation.id == conv_id, Conversation.user_id == current_user.id)
        .first()
    )
    if not conv:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    return ConversationDetailOut(
        id=conv.id,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=[_to_message_out(m) for m in conv.messages],
    )


@router.delete("/conversations/{conv_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(
    conv_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    conv = (
        db.query(Conversation)
        .filter(Conversation.id == conv_id, Conversation.user_id == current_user.id)
        .first()
    )
    if not conv:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    db.delete(conv)
    db.commit()
    return None


@router.post("/query", response_model=ChatQueryResponse)
def chat_query(
    payload: ChatQueryRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query_text = payload.message.strip()
    if not query_text:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Message cannot be empty.")

    if payload.conversation_id is not None:
        conv = (
            db.query(Conversation)
            .filter(
                Conversation.id == payload.conversation_id,
                Conversation.user_id == current_user.id,
            )
            .first()
        )
        if not conv:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    else:
        title = query_text[:68] + ("..." if len(query_text) > 68 else "")
        conv = Conversation(user_id=current_user.id, title=title)
        db.add(conv)
        db.flush()

    history = list(conv.messages)
    if conv.title == "New Consultation" and not history:
        conv.title = query_text[:68] + ("..." if len(query_text) > 68 else "")

    user_msg = Message(
        conversation_id=conv.id,
        role="user",
        content=query_text,
    )
    db.add(user_msg)
    db.flush()

    retrieved_chunks, available_models = retrieve_relevant_chunks(
        db=db,
        query=query_text,
        top_k=12,
        model_filter=payload.model_filter,
    )

    reply_text, model_used = generate_consultant_reply(
        db=db,
        user_query=query_text,
        history_messages=history,
        retrieved_chunks=retrieved_chunks,
        available_models=available_models,
    )

    assistant_msg = Message(
        conversation_id=conv.id,
        role="assistant",
        content=reply_text,
        sources_json=serialize_sources(retrieved_chunks),
        model_used=model_used,
    )
    db.add(assistant_msg)
    db.commit()
    db.refresh(conv)
    db.refresh(user_msg)
    db.refresh(assistant_msg)

    return ChatQueryResponse(
        conversation_id=conv.id,
        conversation_title=conv.title,
        user_message=_to_message_out(user_msg),
        assistant_message=_to_message_out(assistant_msg),
    )
