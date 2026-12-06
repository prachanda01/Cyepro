import httpx
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.config import GEMINI_EMBED_MODEL
from app.database import get_db
from app.models import AppSetting, Document, DocumentChunk, User
from app.schemas import GeminiSettingsRequest, SettingsStatusOut
from app.services.indexing_service import process_document_task
from app.services.rag_agent import resolve_chat_model
from app.services.vector_store import resolve_gemini_api_key

router = APIRouter(prefix="/api/settings", tags=["Settings"])


@router.get("", response_model=SettingsStatusOut)
def get_settings_status(
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    api_key, source = resolve_gemini_api_key(db)
    chat_model = resolve_chat_model(db)
    docs = db.query(Document).all()
    indexed_docs = [d for d in docs if d.status == "indexed"]
    total_chunks = db.query(DocumentChunk).count()
    available_models = sorted({d.vehicle_model for d in indexed_docs})
    return SettingsStatusOut(
        gemini_configured=bool(api_key),
        gemini_source=source,
        chat_model=chat_model,
        embed_model=GEMINI_EMBED_MODEL,
        total_documents=len(docs),
        indexed_documents=len(indexed_docs),
        total_chunks=total_chunks,
        available_models=available_models,
    )


@router.post("/gemini")
def configure_gemini(
    payload: GeminiSettingsRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    key = payload.api_key.strip()
    # Verify key with Gemini API models list endpoint
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                params={"key": key},
            )
            if resp.status_code in (400, 401, 403):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Gemini API rejected this key. Please verify the key in Google AI Studio.",
                )
            resp.raise_for_status()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not reach Gemini API to verify key: {exc}",
        )

    setting = db.query(AppSetting).filter(AppSetting.key == "gemini_api_key").first()
    if setting:
        setting.value = key
    else:
        db.add(AppSetting(key="gemini_api_key", value=key))

    if payload.chat_model and payload.chat_model.strip():
        m_setting = db.query(AppSetting).filter(AppSetting.key == "gemini_chat_model").first()
        if m_setting:
            m_setting.value = payload.chat_model.strip()
        else:
            db.add(AppSetting(key="gemini_chat_model", value=payload.chat_model.strip()))

    # Upgrade any TF-IDF-only documents with dense Gemini embeddings in background
    docs_to_upgrade = (
        db.query(Document)
        .filter(Document.embedding_provider != "gemini+tfidf")
        .all()
    )
    for d in docs_to_upgrade:
        d.status = "queued"
        background_tasks.add_task(process_document_task, d.id)

    db.commit()
    return {
        "status": "ok",
        "gemini_configured": True,
        "reindexing_documents": len(docs_to_upgrade),
    }
