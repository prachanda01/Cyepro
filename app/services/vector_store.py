import re
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import httpx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy.orm import Session

from app.config import GEMINI_API_KEY, GEMINI_EMBED_MODEL
from app.models import AppSetting, Document, DocumentChunk


@dataclass
class RetrievedChunk:
    chunk_id: int
    document_id: int
    document_name: str
    vehicle_model: str
    page_number: int
    section_title: str
    chunk_type: str
    content: str
    score: float


class SparseIndexCache:
    """Thread-safe in-memory TF-IDF cache rebuilt automatically when corpus changes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._signature: Optional[Tuple[int, int]] = None
        self._chunk_ids: List[int] = []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._matrix = None

    def invalidate(self) -> None:
        with self._lock:
            self._signature = None

    def get_index(self, chunks_rows: List[Tuple[int, str]]):
        sig = (len(chunks_rows), sum(r[0] for r in chunks_rows))
        with self._lock:
            if self._signature == sig and self._vectorizer is not None:
                return self._chunk_ids, self._vectorizer, self._matrix

            if not chunks_rows:
                self._signature = sig
                self._chunk_ids = []
                self._vectorizer = None
                self._matrix = None
                return self._chunk_ids, self._vectorizer, self._matrix

            ids = [r[0] for r in chunks_rows]
            texts = [r[1] for r in chunks_rows]
            vec = TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=35000,
                sublinear_tf=True,
                token_pattern=r"(?u)\b[A-Za-z0-9][A-Za-z0-9\.\-/()]*\b",
            )
            mat = vec.fit_transform(texts)
            self._signature = sig
            self._chunk_ids = ids
            self._vectorizer = vec
            self._matrix = mat
            return self._chunk_ids, self._vectorizer, self._matrix


_sparse_cache = SparseIndexCache()


def invalidate_index_cache() -> None:
    _sparse_cache.invalidate()


def resolve_gemini_api_key(db: Session) -> Tuple[str, str]:
    """Return (api_key, source_label) checking DB settings first, then environment."""
    setting = db.query(AppSetting).filter(AppSetting.key == "gemini_api_key").first()
    if setting and setting.value.strip():
        return setting.value.strip(), "ui_settings"
    if GEMINI_API_KEY:
        return GEMINI_API_KEY, "environment"
    return "", "none"


def embed_texts_gemini(
    texts: List[str],
    api_key: str,
    task_type: str = "RETRIEVAL_DOCUMENT",
    model_name: str = GEMINI_EMBED_MODEL,
) -> Optional[List[np.ndarray]]:
    """
    Generate normalized float32 embeddings via Gemini API.
    Returns None if api_key is empty or embedding fails so caller can gracefully use TF-IDF.
    """
    if not api_key or not texts:
        return None

    candidate_models = [model_name]
    if "text-embedding-004" not in candidate_models:
        candidate_models.append("text-embedding-004")
    if "gemini-embedding-001" not in candidate_models:
        candidate_models.append("gemini-embedding-001")

    batch_size = 40
    for m_name in candidate_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m_name}:batchEmbedContents"
        all_vecs: List[np.ndarray] = []
        failed = False
        try:
            with httpx.Client(timeout=45.0) as client:
                for start in range(0, len(texts), batch_size):
                    batch = texts[start : start + batch_size]
                    payload = {
                        "requests": [
                            {
                                "model": f"models/{m_name}",
                                "content": {"parts": [{"text": t[:8000]}]},
                                "taskType": task_type,
                            }
                            for t in batch
                        ]
                    }
                    resp = client.post(url, params={"key": api_key}, json=payload)
                    if resp.status_code == 404:
                        failed = True
                        break
                    resp.raise_for_status()
                    data = resp.json()
                    embeddings = data.get("embeddings", [])
                    if len(embeddings) != len(batch):
                        failed = True
                        break
                    for item in embeddings:
                        vec = np.asarray(item["values"], dtype=np.float32)
                        norm = np.linalg.norm(vec)
                        if norm > 0:
                            vec = vec / norm
                        all_vecs.append(vec)
            if not failed and len(all_vecs) == len(texts):
                return all_vecs
        except Exception:
            continue
    return None


def serialize_vector(vec: np.ndarray) -> bytes:
    return vec.astype(np.float32).tobytes()


def deserialize_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def detect_query_models(query: str, available_models: List[str]) -> List[str]:
    """Identify which indexed vehicle models are explicitly mentioned in the user query."""
    q_low = query.lower()
    matched: List[str] = []
    # Sort longer names first so 'Creta N Line' matches before 'Creta'
    for model in sorted(available_models, key=len, reverse=True):
        m_low = model.lower()
        # Word-boundary match
        if re.search(rf"\b{re.escape(m_low)}\b", q_low):
            # Avoid double-adding 'Creta' if 'Creta N Line' already matched unless 'Creta' appears standalone
            if any(m_low in existing.lower() and m_low != existing.lower() for existing in matched):
                stripped = q_low
                for ex in matched:
                    stripped = re.sub(rf"\b{re.escape(ex.lower())}\b", " ", stripped)
                if not re.search(rf"\b{re.escape(m_low)}\b", stripped):
                    continue
            matched.append(model)
    return matched


def retrieve_relevant_chunks(
    db: Session,
    query: str,
    top_k: int = 12,
    model_filter: Optional[List[str]] = None,
) -> Tuple[List[RetrievedChunk], List[str]]:
    """
    Hybrid dense (Gemini cosine) + sparse (TF-IDF cosine) retrieval with
    balanced multi-model allocation for comparisons & recommendations.
    Returns (retrieved_chunks, available_models).
    """
    docs_q = db.query(Document).filter(Document.status == "indexed")
    indexed_docs = docs_q.all()
    if not indexed_docs:
        return [], []

    available_models = sorted({d.vehicle_model for d in indexed_docs})
    doc_map: Dict[int, Document] = {d.id: d for d in indexed_docs}

    if model_filter:
        allowed_set = {m.lower() for m in model_filter}
        target_doc_ids = [d.id for d in indexed_docs if d.vehicle_model.lower() in allowed_set]
    else:
        target_doc_ids = [d.id for d in indexed_docs]

    if not target_doc_ids:
        return [], available_models

    # Load all indexed chunks for sparse corpus + target filtering
    all_indexed_rows = (
        db.query(DocumentChunk)
        .join(Document, Document.id == DocumentChunk.document_id)
        .filter(Document.status == "indexed")
        .all()
    )
    if not all_indexed_rows:
        return [], available_models

    chunk_by_id: Dict[int, DocumentChunk] = {c.id: c for c in all_indexed_rows}
    corpus_pairs = [(c.id, c.content) for c in all_indexed_rows]
    chunk_ids_order, vectorizer, tfidf_matrix = _sparse_cache.get_index(corpus_pairs)

    # 1. Sparse TF-IDF similarity
    sparse_scores: Dict[int, float] = {}
    if vectorizer is not None and tfidf_matrix is not None:
        q_vec = vectorizer.transform([query])
        sims = cosine_similarity(q_vec, tfidf_matrix).ravel()
        for idx, cid in enumerate(chunk_ids_order):
            sparse_scores[cid] = float(sims[idx])

    # 2. Dense Gemini embedding similarity (if query can be embedded and chunks have matching dims)
    api_key, _ = resolve_gemini_api_key(db)
    dense_scores: Dict[int, float] = {}
    q_embs = embed_texts_gemini([query], api_key=api_key, task_type="RETRIEVAL_QUERY") if api_key else None
    if q_embs:
        q_dense = q_embs[0]
        q_dim = q_dense.shape[0]
        for c in all_indexed_rows:
            if c.embedding_blob and c.embedding_dim == q_dim:
                c_vec = deserialize_vector(c.embedding_blob)
                dense_scores[c.id] = float(np.dot(q_dense, c_vec))

    # 3. Hybrid scoring with keyword & table-awareness bonuses
    q_lower = query.lower()
    wants_comparison_or_variants = any(
        kw in q_lower
        for kw in ("variant", "trim", "compare", "comparison", "difference", "vs", "versus", "spec", "feature", "engine", "safety", "adas", "recommend")
    )

    target_set = set(target_doc_ids)
    scored_items: List[Tuple[float, DocumentChunk]] = []

    max_sparse = max(sparse_scores.values()) if sparse_scores else 1.0
    max_sparse = max(max_sparse, 1e-6)

    for c in all_indexed_rows:
        if c.document_id not in target_set:
            continue
        sp = sparse_scores.get(c.id, 0.0) / max_sparse
        if c.id in dense_scores:
            # Cosine similarity typically in [0.3, 0.85] -> rescale smoothly
            dn = max(0.0, dense_scores[c.id])
            hybrid = 0.62 * dn + 0.38 * sp
        else:
            hybrid = sp

        # Small boost for structured variant/spec tables when user asks about variants/specs/comparisons
        if wants_comparison_or_variants and c.chunk_type == "table":
            hybrid += 0.08

        scored_items.append((hybrid, c))

    scored_items.sort(key=lambda x: x[0], reverse=True)

    # 4. Balanced allocation across mentioned models (or across all models for open recommendation)
    mentioned_models = detect_query_models(query, available_models)
    if model_filter:
        active_models = [m for m in available_models if m.lower() in {f.lower() for f in model_filter}]
    elif mentioned_models:
        active_models = mentioned_models
    else:
        active_models = []

    selected: List[Tuple[float, DocumentChunk]] = []
    seen_ids = set()

    if len(active_models) >= 2:
        per_model_quota = max(4, top_k // len(active_models) + 1)
        for m in active_models:
            m_items = [
                item for item in scored_items
                if doc_map[item[1].document_id].vehicle_model.lower() == m.lower()
            ]
            # Ensure mix of tables and text for each model
            tables = [it for it in m_items if it[1].chunk_type == "table"][: max(2, per_model_quota // 2)]
            texts = [it for it in m_items if it[1].chunk_type != "table"][: max(2, per_model_quota // 2)]
            merged = sorted(tables + texts, key=lambda x: x[0], reverse=True)
            for it in m_items:
                if len(merged) >= per_model_quota:
                    break
                if it[1].id not in {x[1].id for x in merged}:
                    merged.append(it)
            for sc, ch in merged[:per_model_quota]:
                if ch.id not in seen_ids:
                    selected.append((sc, ch))
                    seen_ids.add(ch.id)
    elif len(active_models) == 1:
        m = active_models[0]
        m_items = [
            item for item in scored_items
            if doc_map[item[1].document_id].vehicle_model.lower() == m.lower()
        ]
        # Ensure we include top tables + top narrative text for comprehensive single-model answers
        tables = [it for it in m_items if it[1].chunk_type == "table"][: max(5, top_k // 2)]
        texts = [it for it in m_items if it[1].chunk_type != "table"][: max(5, top_k // 2)]
        for sc, ch in sorted(tables + texts, key=lambda x: x[0], reverse=True):
            if ch.id not in seen_ids:
                selected.append((sc, ch))
                seen_ids.add(ch.id)
        for sc, ch in m_items:
            if len(selected) >= top_k:
                break
            if ch.id not in seen_ids:
                selected.append((sc, ch))
                seen_ids.add(ch.id)
    else:
        # Open-ended recommendation across all brochures: ensure every model gets representation
        per_doc_cap = max(3, top_k // max(1, len(indexed_docs)) + 1)
        doc_counts: Dict[int, int] = {}
        for sc, ch in scored_items:
            cnt = doc_counts.get(ch.document_id, 0)
            if cnt < per_doc_cap:
                selected.append((sc, ch))
                seen_ids.add(ch.id)
                doc_counts[ch.document_id] = cnt + 1
            if len(selected) >= top_k:
                break

    # Fill up to top_k if still under quota
    for sc, ch in scored_items:
        if len(selected) >= max(top_k, len(selected)):
            break
        if ch.id not in seen_ids:
            selected.append((sc, ch))
            seen_ids.add(ch.id)

    selected.sort(key=lambda x: x[0], reverse=True)
    # Keep up to max(top_k, 14) when comparing multiple models so context stays rich
    final_cap = max(top_k, 14) if len(active_models) >= 2 else top_k
    results: List[RetrievedChunk] = []
    for sc, ch in selected[:final_cap]:
        d = doc_map[ch.document_id]
        results.append(
            RetrievedChunk(
                chunk_id=ch.id,
                document_id=d.id,
                document_name=d.original_filename,
                vehicle_model=d.vehicle_model,
                page_number=ch.page_number,
                section_title=ch.section_title,
                chunk_type=ch.chunk_type,
                content=ch.content,
                score=round(float(sc), 4),
            )
        )
    return results, available_models
