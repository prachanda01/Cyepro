import json
from typing import Dict, List, Optional, Tuple
import httpx
from sqlalchemy.orm import Session

from app.config import GEMINI_CHAT_MODEL
from app.models import AppSetting, Message
from app.services.vector_store import RetrievedChunk, resolve_gemini_api_key

CONSULTANT_SYSTEM_PROMPT = """You are the official Hyundai Automotive Assistant, an expert automotive consultant helping customers and dealership advisors understand Hyundai vehicles strictly from the uploaded official PDF brochures.

CORE RULES (STRICT GROUNDING & ZERO HALLUCINATION):
1. Answer ONLY using facts, figures, variant mappings, and features explicitly present in the provided [RETRIEVED BROCHURE EXCERPTS].
2. NEVER invent, guess, or recall from outside memory any specification, price, mileage/ARAI figure, engine output, dimension, colour, or variant availability that is not stated in the retrieved excerpts.
3. If the user asks about a vehicle model, variant, or attribute (for example: ex-showroom price, fuel economy/mileage, or a Hyundai model whose brochure is not uploaded) that is NOT supported by the retrieved excerpts, clearly state:
   "The currently indexed brochures do not contain information about [specific missing item]." and suggest uploading the relevant brochure if applicable.
4. When a variant table uses symbols like `S` (Standard), `●` (Available), `-` (Not available), `PL only`, or footnotes (`#`, `*`, `^^`), interpret them accurately and never misread a `-` as available.
5. Cite your sources inline using exact brochure references like `[Hyundai_Alcazar_Brochure.pdf, p. 7]` so reviewers can verify every claim.

CONSULTANT CAPABILITIES & RESPONSE STRUCTURE:
- **Feature Lists**: Organize clearly by category (Engine & Transmission, Safety & ADAS, Exterior, Interior & Comfort, Infotainment & Connectivity).
- **Model vs Model Comparisons (e.g., Alcazar vs Creta, i20 vs Aura)**: Always include a structured Markdown comparison table covering **Engine Specifications**, **Safety**, **Comfort**, **Technology**, and **Performance / Seating & Dimensions**, followed by key takeaways.
- **Variant Comparisons (e.g., Alcazar Executive vs Prestige vs Corporate vs Platinum vs Signature)**: Present a clean Markdown table highlighting differences in powertrain, seating layout (5/6/7-seater), safety/ADAS, and comfort/tech features.
- **Customer Recommendations**: Analyze the customer's stated needs (budget priority, family size/seating, city vs highway driving, performance vs practicality, sedan vs hatchback vs SUV) and recommend the best-fitting model/variant backed strictly by brochure evidence, noting trade-offs honestly.
"""


def resolve_chat_model(db: Session) -> str:
    setting = db.query(AppSetting).filter(AppSetting.key == "gemini_chat_model").first()
    if setting and setting.value.strip():
        chosen = setting.value.strip()
    else:
        chosen = GEMINI_CHAT_MODEL
    # Upgrade deprecated model IDs automatically so Render/old .env configs never 404
    if chosen in ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"):
        return "gemini-3.5-flash-lite"
    return chosen


def _build_context_block(chunks: List[RetrievedChunk]) -> str:
    if not chunks:
        return "NO BROCHURE EXCERPTS RETRIEVED."
    parts: List[str] = []
    for idx, ch in enumerate(chunks, start=1):
        parts.append(
            f"### Excerpt [S{idx}] — Document: {ch.document_name} | Model: {ch.vehicle_model} | "
            f"Page {ch.page_number} | Section: {ch.section_title} | Type: {ch.chunk_type}\n"
            f"{ch.content}"
        )
    return "\n\n---\n\n".join(parts)


def _format_grounded_fallback(
    query: str,
    chunks: List[RetrievedChunk],
    available_models: List[str],
    reason: str,
) -> str:
    if not chunks:
        return (
            "### No Matching Brochure Data Found\n\n"
            "There are currently no indexed brochure chunks matching your query. "
            "Please upload the relevant Hyundai PDF brochure in the **Brochure Library** tab and wait for indexing to complete.\n\n"
            f"*Note: {reason}*"
        )

    grouped: Dict[str, List[RetrievedChunk]] = {}
    for ch in chunks[:8]:
        grouped.setdefault(ch.vehicle_model, []).append(ch)

    lines = [
        "### Grounded Brochure Retrieval Summary",
        f"> **Note:** {reason} Below are the exact verified excerpts retrieved from your indexed brochures for: *{query}*\n",
        f"**Indexed Models Available:** {', '.join(available_models) if available_models else 'None'}\n",
    ]
    for model, model_chunks in grouped.items():
        lines.append(f"#### Hyundai {model}")
        for ch in model_chunks[:3]:
            snippet = ch.content.strip()
            if len(snippet) > 650:
                snippet = snippet[:650].rsplit(" ", 1)[0] + "..."
            lines.append(
                f"- **Source:** `{ch.document_name}` (Page {ch.page_number}, *{ch.section_title}*)\n\n"
                f"{snippet}\n"
            )
    return "\n".join(lines)


def generate_consultant_reply(
    db: Session,
    user_query: str,
    history_messages: List[Message],
    retrieved_chunks: List[RetrievedChunk],
    available_models: List[str],
) -> Tuple[str, str]:
    """
    Generate an automotive consultant response grounded strictly in retrieved_chunks.
    Returns (response_markdown, model_used_label).
    """
    if not available_models:
        return (
            "### No Brochures Indexed Yet\n\n"
            "Your Brochure Library does not have any indexed Hyundai PDF brochures yet. "
            "Please go to **Brochure Library**, upload one or more Hyundai PDF brochures (or click **Load Official Sample Brochures**), "
            "and ask your question once the status shows **Indexed**.",
            "system-guard",
        )

    if not retrieved_chunks:
        return (
            "### Insufficient Brochure Evidence\n\n"
            f"The currently indexed brochures ({', '.join(available_models)}) did not yield relevant matching content for your query. "
            "Please verify that the brochure for the requested Hyundai model is uploaded and indexed.",
            "retrieval-guard",
        )

    api_key, _ = resolve_gemini_api_key(db)
    chat_model = resolve_chat_model(db)

    if not api_key:
        fallback = _format_grounded_fallback(
            user_query,
            retrieved_chunks,
            available_models,
            "Gemini API key is not configured yet. Add GEMINI_API_KEY in `.env` or Settings to enable full conversational synthesis.",
        )
        return fallback, "grounded-retrieval-fallback"

    context_block = _build_context_block(retrieved_chunks)

    # Build multi-turn Gemini contents
    contents = []
    recent_history = history_messages[-6:]
    for msg in recent_history:
        gemini_role = "user" if msg.role == "user" else "model"
        contents.append({"role": gemini_role, "parts": [{"text": msg.content[:3000]}]})

    final_user_prompt = (
        f"INDEXED BROCHURE MODELS AVAILABLE IN SYSTEM: {', '.join(available_models)}\n\n"
        f"RETRIEVED BROCHURE EXCERPTS:\n{context_block}\n\n"
        f"CUSTOMER / USER QUESTION:\n{user_query}\n\n"
        "Remember: Strictly rely ONLY on the retrieved brochure excerpts above, include Markdown comparison tables where helpful, "
        "cite `[Document Name, p. X]` for claims, and explicitly state if any requested detail is not supported by the uploaded brochures."
    )
    contents.append({"role": "user", "parts": [{"text": final_user_prompt}]})

    payload = {
        "system_instruction": {"parts": [{"text": CONSULTANT_SYSTEM_PROMPT}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.2,
            "topP": 0.9,
            "maxOutputTokens": 4096,
        },
    }

    candidate_models = [chat_model]
    for fallback_m in ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.1-flash-lite"):
        if fallback_m not in candidate_models:
            candidate_models.append(fallback_m)

    last_err = ""
    with httpx.Client(timeout=28.0) as client:
        for m_name in candidate_models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{m_name}:generateContent"
            try:
                resp = client.post(url, params={"key": api_key}, json=payload)
                if resp.status_code == 404:
                    last_err = f"Model {m_name} not found."
                    continue
                if resp.status_code >= 400:
                    err_body = resp.text[:300]
                    last_err = f"Gemini API error ({resp.status_code}): {err_body}"
                    break
                data = resp.json()
                candidates = data.get("candidates", [])
                if not candidates:
                    last_err = "Gemini returned no response candidates."
                    continue
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts).strip()
                if text:
                    return text, m_name
            except Exception as exc:
                last_err = str(exc)

    fallback = _format_grounded_fallback(
        user_query,
        retrieved_chunks,
        available_models,
        f"Gemini synthesis unavailable ({last_err}). Showing verified brochure excerpts instead.",
    )
    return fallback, "grounded-retrieval-fallback"


def serialize_sources(chunks: List[RetrievedChunk]) -> str:
    items = []
    for ch in chunks:
        excerpt = ch.content.strip()
        if len(excerpt) > 500:
            excerpt = excerpt[:500].rsplit(" ", 1)[0] + "..."
        items.append(
            {
                "document_id": ch.document_id,
                "document_name": ch.document_name,
                "vehicle_model": ch.vehicle_model,
                "page_number": ch.page_number,
                "section_title": ch.section_title,
                "chunk_type": ch.chunk_type,
                "score": ch.score,
                "excerpt": excerpt,
            }
        )
    return json.dumps(items)
