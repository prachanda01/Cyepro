import threading
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import AUTO_SEED_SAMPLES, STATIC_DIR
from app.database import SessionLocal, init_db
from app.models import Document
from app.routers import auth_router, chat_router, documents_router, settings_router
from app.services.indexing_service import (
    ensure_demo_user,
    process_document_task,
    seed_sample_brochures,
)


def _startup_seed_worker(demo_user_id: int) -> None:
    db = SessionLocal()
    try:
        if AUTO_SEED_SAMPLES and db.query(Document).count() == 0:
            doc_ids = seed_sample_brochures(db, demo_user_id)
            db.close()
            for doc_id in doc_ids:
                process_document_task(doc_id)
            return
    finally:
        db.close()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    db = SessionLocal()
    try:
        demo_user = ensure_demo_user(db)
        demo_user_id = demo_user.id
    finally:
        db.close()
    # Run initial sample brochure indexing in background so server starts immediately
    t = threading.Thread(target=_startup_seed_worker, args=(demo_user_id,), daemon=True)
    t.start()
    yield


app = FastAPI(
    title="Hyundai Automotive AI Assistant (RAG)",
    description="AI-powered Hyundai Automotive Consultant using Retrieval-Augmented Generation over official PDF brochures.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router.router)
app.include_router(documents_router.router)
app.include_router(chat_router.router)
app.include_router(settings_router.router)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/api/health", tags=["Health"])
def health_check():
    return {"status": "healthy", "service": "hyundai-automotive-rag"}


@app.get("/", include_in_schema=False)
def serve_spa():
    index_file = STATIC_DIR / "index.html"
    return FileResponse(str(index_file))
