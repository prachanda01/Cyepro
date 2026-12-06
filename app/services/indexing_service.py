import shutil
import uuid
from pathlib import Path
from typing import List, Optional
from sqlalchemy.orm import Session

from app.auth import hash_password
from app.config import GEMINI_EMBED_MODEL, SAMPLE_DIR, UPLOAD_DIR
from app.database import SessionLocal
from app.models import Document, DocumentChunk, User
from app.services.pdf_processor import detect_vehicle_model, extract_pdf_chunks
from app.services.vector_store import (
    embed_texts_gemini,
    invalidate_index_cache,
    resolve_gemini_api_key,
    serialize_vector,
)


def process_document_task(document_id: int) -> None:
    """Extract PDF text/tables, chunk, embed, and store chunks in DB."""
    db: Session = SessionLocal()
    try:
        doc = db.query(Document).filter(Document.id == document_id).first()
        if not doc:
            return

        doc.status = "processing"
        doc.error_message = None
        db.commit()

        pdf_path = UPLOAD_DIR / doc.filename
        if not pdf_path.exists():
            doc.status = "failed"
            doc.error_message = "Uploaded PDF file not found on disk."
            db.commit()
            return

        manual_model = doc.vehicle_model if doc.vehicle_model and doc.vehicle_model != "Auto-detect" else None
        page_count, detected_model, extracted_chunks = extract_pdf_chunks(
            pdf_path, vehicle_model_override=manual_model
        )

        if not extracted_chunks:
            doc.status = "failed"
            doc.page_count = page_count
            doc.error_message = "No selectable text could be extracted from this PDF."
            db.commit()
            return

        # Delete old chunks if reprocessing
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).delete()
        db.flush()

        # Attempt Gemini dense embeddings if API key is configured
        api_key, _ = resolve_gemini_api_key(db)
        texts = [c.content for c in extracted_chunks]
        embeddings = embed_texts_gemini(
            texts,
            api_key=api_key,
            task_type="RETRIEVAL_DOCUMENT",
            model_name=GEMINI_EMBED_MODEL,
        ) if api_key else None

        provider = "gemini+tfidf" if embeddings else "tfidf"
        for idx, ch in enumerate(extracted_chunks):
            emb_blob = None
            emb_dim = 0
            if embeddings is not None and idx < len(embeddings):
                vec = embeddings[idx]
                emb_blob = serialize_vector(vec)
                emb_dim = int(vec.shape[0])

            db.add(
                DocumentChunk(
                    document_id=doc.id,
                    chunk_index=ch.chunk_index,
                    page_number=ch.page_number,
                    section_title=ch.section_title[:160],
                    chunk_type=ch.chunk_type,
                    content=ch.content,
                    embedding_blob=emb_blob,
                    embedding_dim=emb_dim,
                )
            )

        doc.vehicle_model = detected_model
        doc.page_count = page_count
        doc.chunk_count = len(extracted_chunks)
        doc.embedding_provider = provider
        doc.status = "indexed"
        doc.error_message = None
        db.commit()
        invalidate_index_cache()
    except Exception as exc:
        db.rollback()
        doc = db.query(Document).filter(Document.id == document_id).first()
        if doc:
            doc.status = "failed"
            doc.error_message = str(exc)[:500]
            db.commit()
    finally:
        db.close()


def ensure_demo_user(db: Session) -> User:
    demo_email = "consultant@hyundai.demo"
    user = db.query(User).filter(User.email == demo_email).first()
    if not user:
        user = User(
            email=demo_email,
            full_name="Hyundai Senior Consultant",
            password_hash=hash_password("Hyundai@2026"),
        )
        db.add(user)
        db.commit()
        db.refresh(user)
    return user


def seed_sample_brochures(db: Session, user_id: int) -> List[int]:
    """Copy bundled official Hyundai brochures into uploads and create Document records."""
    if not SAMPLE_DIR.exists():
        return []

    existing_names = {
        row[0] for row in db.query(Document.original_filename).all()
    }
    created_ids: List[int] = []

    for pdf_file in sorted(SAMPLE_DIR.glob("*.pdf")):
        if pdf_file.name in existing_names:
            continue
        stored_name = f"{uuid.uuid4().hex}_{pdf_file.name}"
        dest = UPLOAD_DIR / stored_name
        shutil.copy2(pdf_file, dest)
        model_guess = detect_vehicle_model(pdf_file.name)
        doc = Document(
            user_id=user_id,
            filename=stored_name,
            original_filename=pdf_file.name,
            vehicle_model=model_guess,
            file_size=dest.stat().st_size,
            status="queued",
            is_sample=1,
        )
        db.add(doc)
        db.flush()
        created_ids.append(doc.id)

    db.commit()
    return created_ids
