import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import httpx
import numpy as np
from sqlalchemy.orm import Session

from app.config import GEMINI_API_KEY, GEMINI_EMBED_MODEL
from app.models import AppSetting, Document, DocumentChunk

TOKEN_PATTERN = re.compile(r"\b[A-Za-z0-9][A-Za-z0-9\.\-/()]*\b")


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


def _tokenize_with_bigrams(text: str) -> List[str]:
    unigrams = [t.lower() for t in TOKEN_PATTERN.findall(text)]
    if len(unigrams) < 2:
        return unigrams
    bigrams = [f"{unigrams[i]}_{unigrams[i+1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams


class SparseBM25Index:
    """Lightweight pure-Python TF-IDF/BM25 sparse index (zero scipy/sklearn RAM overhead)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._signature: Optional[Tuple[int, int]] = None
        self._idf: Dict[str, float] = {}
        self._doc_vectors: Dict[int, Tuple[Dict[str, float], float]] = {}

    def invalidate(self) -> None:
        with self._lock:
            self._signature = None

    def _ensure_built(self, chunks_rows: List[Tuple[int, str]]) -> None:
        sig = (len(chunks_rows), sum(r[0] for r in chunks_rows))
        with self._lock:
            if self._signature == sig:
                return

            if not chunks_rows:
                self._signature = sig
                self._idf = {}
                self._doc_vectors = {}
                return

            n_docs = len(chunks_rows)
            df: Counter = Counter()
            doc_tfs: List[Tuple[int, Counter]] = []

            for cid, text in chunks_rows:
                tf = Counter(_tokenize_with_bigrams(text))
                doc_tfs.append((cid, tf))
                df.update(tf.keys())

            idf = {
                term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
                for term, freq in df.items()
            }

            vectors: Dict[int, Tuple[Dict[str, float], float]] = {}
            for cid, tf in doc_tfs:
                weights: Dict[str, float] = {}
                sq_sum = 0.0
                for term, count in tf.items():
                    w = (1.0 + math.log(count)) * idf.get(term, 1.0)
                    weights[term] = w
                    sq_sum += w * w
                norm = math.sqrt(sq_sum) or 1.0
                vectors[cid] = (weights, norm)

            self._signature = sig
            self._idf = idf
            self._doc_vectors = vectors

    def score_query(self, query: str, chunks_rows: List[Tuple[int, str]]) -> Dict[int, float]:
        self._ensure_built(chunks_rows)
        with self._lock:
            if not self._doc_vectors:
                return {}
            q_tf = Counter(_tokenize_with_bigrams(query))
            q_weights: Dict[str, float] = {}
            q_sq = 0.0
            for term, count in q_tf.items():
                if term not in self._idf:
                    continue
                w = (1.0 + math.log(count)) * self._idf[term]
                q_weights[term] = w
                q_sq += w * w
            q_norm = math.sqrt(q_sq)
            if q_norm == 0.0:
                return {}

            scores: Dict[int, float] = {}
            for cid, (d_weights, d_norm) in self._doc_vectors.items():
                dot = 0.0
                for term, qw in q_weights.items():
                    dw = d_weights.get(term)
                    if dw:
                        dot += qw * dw
                if dot > 0.0:
                    scores[cid] = dot / (q_norm * d_norm)
            return scores


_sparse_cache = SparseBM25Index()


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
    if "gemini-embedding-001" not in candidate_models:
        candidate_models.append("gemini-embedding-001")

    batch_size = 20
    req_timeout = 8.0 if task_type == "RETRIEVAL_QUERY" else 25.0
    for m_name in candidate_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m_name}:batchEmbedContents"
        all_vecs: List[np.ndarray] = []
        failed = False
        try:
            with httpx.Client(timeout=req_timeout) as client:
                for start in range(0, len(texts), batch_size):
                    batch = texts[start : start + batch_size]
                    payload = {
                        "requests": [
                            {
                                "model": f"models/{m_name}",
                                "content": {"parts": [{"text": t[:6000]}]},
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
    for model in sorted(available_models, key=len, reverse=True):
        m_low = model.lower()
        if re.search(rf"\b{re.escape(m_low)}\b", q_low):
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
    indexed_docs = db.query(Document).filter(Document.status == "indexed").all()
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

    all_indexed_rows = (
        db.query(DocumentChunk)
        .join(Document, Document.id == DocumentChunk.document_id)
        .filter(Document.status == "indexed")
        .all()
    )
    if not all_indexed_rows:
        return [], available_models

    corpus_pairs = [(c.id, c.content) for c in all_indexed_rows]
    sparse_scores = _sparse_cache.score_query(query, corpus_pairs)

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
            dn = max(0.0, dense_scores[c.id])
            hybrid = 0.62 * dn + 0.38 * sp
        else:
            hybrid = sp

        if wants_comparison_or_variants and c.chunk_type == "table":
            hybrid += 0.08

        scored_items.append((hybrid, c))

    scored_items.sort(key=lambda x: x[0], reverse=True)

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

    for sc, ch in scored_items:
        if len(selected) >= max(top_k, len(selected)):
            break
        if ch.id not in seen_ids:
            selected.append((sc, ch))
            seen_ids.add(ch.id)

    selected.sort(key=lambda x: x[0], reverse=True)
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
