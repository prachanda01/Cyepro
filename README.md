# Hyundai AI Automotive Assistant (RAG)

An AI-powered Hyundai Automotive Consultant web application built with **FastAPI**, **SQLAlchemy (SQLite)**, **PyMuPDF**, **Hybrid Vector + TF-IDF Retrieval-Augmented Generation (RAG)**, and **Google Gemini**.

The assistant acts as a knowledgeable dealership consultant that explains vehicle specifications, distinguishes trim variants, compares models side-by-side, and recommends vehicles strictly grounded in uploaded official Hyundai PDF brochures—complete with page-level source citations.

---

## Key Features

1. **Secure Authentication**
   - Email-and-password registration and login with `bcrypt` password hashing and `HS256` JWT session tokens.
   - All document management, chat, and settings APIs enforce authenticated access (`401 Unauthorized` without a valid bearer token).
   - Pre-configured reviewer demo account (`consultant@hyundai.demo` / `Hyundai@2026`) plus open account registration.

2. **PDF Brochure Management & Automatic Indexing**
   - Drag-and-drop PDF upload with automatic or manual vehicle model tagging (`Alcazar`, `Creta`, `i20`, `Aura`, `Venue`, `Verna`, `Exter`, `Tucson`, `Ioniq 5`, or custom).
   - Displays **Document Name**, **Vehicle Model**, **Upload Date**, **Pages / Chunks**, and live **Processing Status** (`queued` → `processing` → `indexed` / `failed`).
   - Built-in **Official Sample Brochure Loader** (`sample_brochures/` includes official Hyundai India brochures for **Alcazar**, **Creta**, **i20**, and **Aura**) + inline **PDF Preview Modal**.

3. **Layout-Aware RAG Pipeline**
   - **PDF & Table Parsing (`app/services/pdf_processor.py`)**: Uses PyMuPDF (`pymupdf`) with coordinate-aware cell recovery to extract narrative sections *and* multi-column Hyundai variant/specification tables as self-contained Markdown tables (preserving variant headers such as `Executive`, `Prestige`, `Corporate`, `Platinum`, `Signature` across chunks).
   - **Hybrid Retrieval (`app/services/vector_store.py`)**: Combines **Gemini Dense Embeddings** (`gemini-embedding-001` / `text-embedding-004`) with **TF-IDF n-gram sparse scoring** so exact automotive codes (`1.5 l Turbo GDi`, `U2 CRDi`, `7 DCT`, `iVT`, `ADAS`) and semantic intent both rank accurately.
   - **Balanced Multi-Model Retrieval**: Automatically detects when a query compares two or more vehicles (e.g., *Alcazar vs Creta*, *i20 vs Aura*) and allocates balanced top chunks from each model's brochure.
   - **Strict Grounding (`app/services/rag_agent.py`)**: Prompts Gemini (`gemini-3.5-flash`) to answer *only* from retrieved brochure excerpts, produce comparison tables, cite `[Document Name, p. X]`, and explicitly state when the brochures do not support an answer. If no Gemini API key is configured, it automatically falls back to a grounded retrieval summary displaying verified brochure excerpts.

4. **Interactive Consultant Chat UI**
   - Persistent multi-turn conversation history per user.
   - Model scope filter pills (`All Indexed`, `Alcazar`, `Creta`, `i20`, `Aura`).
   - Quick-start consultant prompts for Alcazar features, Alcazar vs Creta, Alcazar variants, and i20 vs Aura recommendations.
   - Expandable **Brochure Sources** drawer on every reply with direct **Open PDF** preview links.

---

## Tech Stack

- **Backend**: Python, FastAPI, Uvicorn, SQLAlchemy, SQLite (`WAL` mode)
- **Auth**: `bcrypt`, `python-jose` (JWT)
- **PDF & RAG**: `PyMuPDF` (`pymupdf`), `scikit-learn` (TF-IDF), `numpy`, Google Gemini API (`gemini-2.5-flash` & `gemini-embedding-001`)
- **Frontend**: Responsive HTML5 / CSS3 / Vanilla ES6 SPA with `marked` + `DOMPurify` Markdown table rendering

---

## Project Structure

```text
├── app/
│   ├── main.py                     # FastAPI entry point, lifespan seeding, SPA static serving
│   ├── config.py                   # Environment configuration & paths
│   ├── database.py                 # SQLAlchemy engine & session management
│   ├── models.py                   # User, Document, DocumentChunk, Conversation, Message, AppSetting
│   ├── schemas.py                  # Pydantic v2 request/response contracts
│   ├── auth.py                     # Bcrypt hashing & JWT verification dependency
│   ├── routers/
│   │   ├── auth_router.py          # /api/auth/*
│   │   ├── documents_router.py     # /api/documents/*
│   │   ├── chat_router.py          # /api/chat/*
│   │   └── settings_router.py      # /api/settings/*
│   └── services/
│       ├── pdf_processor.py        # Coordinate-aware PDF text + variant matrix extractor
│       ├── vector_store.py         # Hybrid Gemini + TF-IDF retrieval & multi-model balancing
│       ├── rag_agent.py            # Consultant prompting, grounding guard, citation serializer
│       └── indexing_service.py     # Background PDF indexing & official brochure seeding
├── static/
│   ├── index.html                  # Responsive web application shell
│   ├── styles.css                  # Hyundai showroom UI theme & responsive layout
│   └── app.js                      # Auth, Brochure Library, PDF Modal, AI Consultant Chat
├── sample_brochures/               # Official Hyundai India PDF brochures (Alcazar, Creta, i20, Aura)
├── tests/
│   └── test_app.py                 # End-to-end API, auth, PDF indexing, and RAG tests
├── Dockerfile
├── render.yaml
├── requirements.txt
└── .env.example
```

---

## Local Setup & Run

### 1. Prerequisites
- Python 3.11+
- (Optional) A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

### 2. Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_key_here and JWT_SECRET
```
*(You can also configure your Gemini API key directly inside the web app via the bottom-left **AI Engine Configuration** button after signing in.)*

### 4. Start the Application
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Open [http://localhost:8000](http://localhost:8000) in your browser.

On first startup (`AUTO_SEED_SAMPLES=true`), the server automatically creates the reviewer demo user (`consultant@hyundai.demo` / `Hyundai@2026`) and indexes the 4 official Hyundai brochures in `sample_brochures/`.

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## Deployment Guide (Render / Docker)

The repository includes both `Dockerfile` and `render.yaml` for one-click deployment:

1. Push this repository to a public GitHub repository.
2. On [Render](https://render.com), choose **New → Blueprint** (or **Web Service → Docker**) and connect the GitHub repository.
3. Set the secret environment variable `GEMINI_API_KEY` in the Render dashboard (`JWT_SECRET` is auto-generated via `render.yaml`).
4. Deploy and share the public HTTPS URL (e.g., `https://hyundai-automotive-assistant.onrender.com`).

---

## API Overview

| Method | Endpoint | Auth | Description |
| :--- | :--- | :---: | :--- |
| `GET` | `/api/health` | No | Service health check |
| `POST` | `/api/auth/register` | No | Register user & issue JWT |
| `POST` | `/api/auth/login` | No | Email/password login & issue JWT |
| `GET` | `/api/auth/me` | Yes | Current authenticated user profile |
| `GET` | `/api/documents` | Yes | List brochures & processing status |
| `POST` | `/api/documents/upload` | Yes | Upload PDF brochure & auto-index |
| `POST` | `/api/documents/seed-samples` | Yes | Load bundled official Hyundai brochures |
| `GET` | `/api/documents/{id}/file` | Yes | Stream brochure PDF inline |
| `POST` | `/api/documents/{id}/reprocess` | Yes | Re-parse & re-index a brochure |
| `DELETE` | `/api/documents/{id}` | Yes | Delete brochure & its vector chunks |
| `GET` | `/api/chat/conversations` | Yes | List user consultation threads |
| `POST` | `/api/chat/query` | Yes | Run RAG retrieval & generate consultant reply |
| `GET` | `/api/settings` | Yes | Check Gemini API & corpus status |
| `POST` | `/api/settings/gemini` | Yes | Verify & save Gemini API key |
