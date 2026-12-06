import re
import uuid
from typing import List, Optional
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.config import UPLOAD_DIR
from app.database import get_db
from app.models import Document, User
from app.schemas import DocumentOut, DocumentUpdateRequest
from app.services.indexing_service import process_document_task, seed_sample_brochures
from app.services.vector_store import invalidate_index_cache

router = APIRouter(prefix="/api/documents", tags=["Documents"])

MAX_FILE_SIZE_BYTES = 35 * 1024 * 1024  # 35 MB


def _safe_filename(name: str) -> str:
    base = re.sub(r"[^A-Za-z0-9._\- ]+", "_", name).strip()
    return base[:180] or "brochure.pdf"


@router.get("", response_model=List[DocumentOut])
def list_documents(
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    docs = db.query(Document).order_by(Document.created_at.desc(), Document.id.desc()).all()
    return [DocumentOut.model_validate(d) for d in docs]


@router.post("/upload", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    vehicle_model: Optional[str] = Form(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    orig_name = _safe_filename(file.filename or "brochure.pdf")
    if not orig_name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files (.pdf) are supported.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="PDF file exceeds the 35 MB size limit.",
        )
    if not content[:8].lstrip().startswith(b"%PDF"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File content does not appear to be a valid PDF document.",
        )

    stored_name = f"{uuid.uuid4().hex}_{orig_name}"
    dest_path = UPLOAD_DIR / stored_name
    dest_path.write_bytes(content)

    clean_model = (vehicle_model or "").strip() or "Auto-detect"
    doc = Document(
        user_id=current_user.id,
        filename=stored_name,
        original_filename=orig_name,
        vehicle_model=clean_model,
        file_size=len(content),
        status="queued",
        is_sample=0,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    background_tasks.add_task(process_document_task, doc.id)
    return DocumentOut.model_validate(doc)


@router.post("/seed-samples", response_model=List[DocumentOut])
def load_sample_brochures(
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    created_ids = seed_sample_brochures(db, current_user.id)
    for doc_id in created_ids:
        background_tasks.add_task(process_document_task, doc_id)
    docs = db.query(Document).order_by(Document.created_at.desc(), Document.id.desc()).all()
    return [DocumentOut.model_validate(d) for d in docs]


@router.post("/reprocess-all")
def reprocess_all_documents(
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    docs = db.query(Document).all()
    for d in docs:
        d.status = "queued"
        background_tasks.add_task(process_document_task, d.id)
    db.commit()
    return {"queued": len(docs)}


@router.get("/{doc_id}", response_model=DocumentOut)
def get_document(
    doc_id: int,
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return DocumentOut.model_validate(doc)


@router.patch("/{doc_id}", response_model=DocumentOut)
def update_document(
    doc_id: int,
    payload: DocumentUpdateRequest,
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    doc.vehicle_model = payload.vehicle_model.strip()
    db.commit()
    db.refresh(doc)
    return DocumentOut.model_validate(doc)


@router.post("/{doc_id}/reprocess", response_model=DocumentOut)
def reprocess_document(
    doc_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    doc.status = "queued"
    doc.error_message = None
    db.commit()
    db.refresh(doc)
    background_tasks.add_task(process_document_task, doc.id)
    return DocumentOut.model_validate(doc)


@router.get("/{doc_id}/file")
def view_document_file(
    doc_id: int,
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    file_path = UPLOAD_DIR / doc.filename
    if not file_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="PDF file missing on server.")
    return FileResponse(
        path=str(file_path),
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{doc.original_filename}"'},
    )


@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    doc_id: int,
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    file_path = UPLOAD_DIR / doc.filename
    db.delete(doc)
    db.commit()
    invalidate_index_cache()
    if file_path.exists():
        try:
            file_path.unlink()
        except OSError:
            pass
    return None
