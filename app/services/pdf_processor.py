import gc
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import pymupdf

KNOWN_MODELS: List[Tuple[str, str]] = [
    (r"\bcreta\s*n\s*line\b", "Creta N Line"),
    (r"\bcreta\s*electric\b|\bcreta\s*ev\b", "Creta Electric"),
    (r"\bi20\s*n\s*line\b", "i20 N Line"),
    (r"\balcazar\b", "Alcazar"),
    (r"\bcreta\b", "Creta"),
    (r"\bi20\b", "i20"),
    (r"\baura\b", "Aura"),
    (r"\bvenue\b", "Venue"),
    (r"\bverna\b", "Verna"),
    (r"\bexter\b", "Exter"),
    (r"\btucson\b", "Tucson"),
    (r"\bioniq\s*5\b", "Ioniq 5"),
    (r"\bgrand\s*i10\s*nios\b|\bnios\b", "Grand i10 Nios"),
    (r"\bkona\b", "Kona Electric"),
]


@dataclass
class ExtractedChunk:
    chunk_index: int
    page_number: int
    section_title: str
    chunk_type: str  # "text" or "table"
    content: str


def detect_vehicle_model(filename: str, sample_text: str = "") -> str:
    """Detect Hyundai model name from filename first, then from brochure text."""
    fn_clean = re.sub(r"[_\-]+", " ", filename.lower())
    for pattern, model_name in KNOWN_MODELS:
        if re.search(pattern, fn_clean, re.I):
            return model_name

    head_text = sample_text[:4000].lower()
    best_model = None
    best_count = 0
    for pattern, model_name in KNOWN_MODELS:
        matches = len(re.findall(pattern, head_text, re.I))
        if matches > best_count:
            best_count = matches
            best_model = model_name
    return best_model or "Hyundai Vehicle"


def _clean_whitespace(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _words_in_box(words: list, bbox: Tuple[float, float, float, float]) -> str:
    bx0, by0, bx1, by1 = bbox
    matched = [
        w for w in words
        if (w[0] + w[2]) / 2.0 >= bx0 - 1.0
        and (w[0] + w[2]) / 2.0 <= bx1 + 1.0
        and (w[1] + w[3]) / 2.0 >= by0 - 0.5
        and (w[1] + w[3]) / 2.0 <= by1 + 0.5
    ]
    matched.sort(key=lambda w: (round(w[1], 1), w[0]))
    # Deduplicate exact overlapping word tokens at same coordinates
    deduped = []
    seen = set()
    for w in matched:
        key = (round(w[0], 1), round(w[1], 1), w[4])
        if key not in seen:
            seen.add(key)
            deduped.append(w[4])
    return " ".join(deduped).strip()


def _extract_table_rows_with_words(tab, words: list) -> List[List[str]]:
    """
    Extract table rows cleanly, recovering left-column labels that PyMuPDF
    sometimes leaves as None in borderless or merged brochure matrices.
    """
    raw_rows = tab.extract()
    if not raw_rows:
        return []

    num_cols = max(len(r) for r in raw_rows)
    if num_cols < 2:
        return []

    # Determine x-boundaries of columns from row 0 or the widest populated row
    col_bounds: List[Optional[Tuple[float, float]]] = [None] * num_cols
    for t_row in tab.rows:
        for ci, cell in enumerate(t_row.cells):
            if ci < num_cols and cell is not None and col_bounds[ci] is None:
                col_bounds[ci] = (cell[0], cell[2])

    # Fallback evenly spaced bounds if needed
    tx0, ty0, tx1, ty1 = tab.bbox
    if any(b is None for b in col_bounds):
        # Fill missing bounds from neighbors
        for ci in range(num_cols):
            if col_bounds[ci] is None:
                left = col_bounds[ci - 1][1] if ci > 0 and col_bounds[ci - 1] else tx0
                right = col_bounds[ci + 1][0] if ci + 1 < num_cols and col_bounds[ci + 1] else tx1
                if right <= left:
                    right = tx1
                col_bounds[ci] = (left, right)

    extracted: List[List[str]] = []
    for ri, t_row in enumerate(tab.rows):
        ry0, ry1 = t_row.bbox[1], t_row.bbox[3]
        raw_row = raw_rows[ri] if ri < len(raw_rows) else []
        row_cells: List[str] = []
        for ci in range(num_cols):
            raw_val = raw_row[ci] if ci < len(raw_row) else None
            # Prefer raw_val if clean and non-empty, except header/label columns where word-recovery helps
            if raw_val is not None and str(raw_val).strip():
                val = re.sub(r"\s+", " ", str(raw_val)).strip()
            else:
                cx0, cx1 = col_bounds[ci]  # type: ignore[misc]
                val = _words_in_box(words, (cx0, ry0, cx1, ry1))
            row_cells.append(val)

        if any(c.strip() for c in row_cells):
            extracted.append(row_cells)

    return extracted


def _format_table_chunks(
    rows: List[List[str]],
    vehicle_model: str,
    page_number: int,
    max_rows_per_chunk: int = 20,
) -> List[Tuple[str, str]]:
    """
    Convert extracted table rows into self-contained Markdown table chunks.
    Carries forward header row and current feature category (e.g. Safety, Exterior).
    Returns list of (section_title, markdown_content).
    """
    if len(rows) < 2:
        return []

    header = [c if c else f"Col{i+1}" for i, c in enumerate(rows[0])]
    # Clean header cells
    header_line = "| " + " | ".join(header) + " |"
    sep_line = "| " + " | ".join(["---"] * len(header)) + " |"

    data_rows = rows[1:]
    chunks: List[Tuple[str, str]] = []
    current_section = "Specifications & Variant Matrix"
    buffer: List[str] = []
    chunk_section = current_section

    for r in data_rows:
        padded = (r + [""] * len(header))[: len(header)]
        non_empty = [c for c in padded if c.strip()]
        if not non_empty:
            continue

        # Detect category divider row (e.g. ['Safety', '', '', ...] or ['Comfort & convenience', ...])
        if padded[0].strip() and all(not c.strip() for c in padded[2:]):
            current_section = padded[0].strip()[:100]
            if not buffer:
                chunk_section = current_section

        line = "| " + " | ".join(c.replace("|", "/") for c in padded) + " |"
        buffer.append(line)

        if len(buffer) >= max_rows_per_chunk:
            md = (
                f"[{vehicle_model} | Page {page_number} | {chunk_section}]\n"
                f"{header_line}\n{sep_line}\n" + "\n".join(buffer)
            )
            chunks.append((chunk_section, md))
            buffer = []
            chunk_section = current_section

    if buffer:
        md = (
            f"[{vehicle_model} | Page {page_number} | {chunk_section}]\n"
            f"{header_line}\n{sep_line}\n" + "\n".join(buffer)
        )
        chunks.append((chunk_section, md))

    return chunks


def _infer_section_title(text: str, page_number: int) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in lines[:4]:
        if 4 <= len(ln) <= 90 and not ln.endswith("."):
            return ln
    return f"Page {page_number} Overview"


def _split_text_overlapping(text: str, chunk_size: int = 1000, overlap: int = 160) -> List[str]:
    text = _clean_whitespace(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}".strip() if current else para
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap:] if len(current) > overlap else current
                current = f"{tail}\n\n{para}".strip()
            else:
                current = para

            # Handle oversized single paragraph
            while len(current) > chunk_size:
                cut = current.rfind(". ", 0, chunk_size)
                if cut < chunk_size // 2:
                    cut = current.rfind(" ", 0, chunk_size)
                if cut < chunk_size // 2:
                    cut = chunk_size
                piece = current[: cut + 1].strip()
                if piece:
                    chunks.append(piece)
                current = current[max(0, cut + 1 - overlap) :].strip()

    if current:
        chunks.append(current)
    return chunks


def extract_pdf_chunks(
    pdf_path: Path,
    vehicle_model_override: Optional[str] = None,
) -> Tuple[int, str, List[ExtractedChunk]]:
    """
    Parse a Hyundai PDF brochure and return:
    (page_count, detected_or_overridden_vehicle_model, list_of_ExtractedChunk)
    """
    doc = pymupdf.open(str(pdf_path))
    try:
        page_count = len(doc)
        first_pages_text = "\n".join(doc[i].get_text("text") for i in range(min(3, page_count)))
        vehicle_model = (
            vehicle_model_override.strip()
            if vehicle_model_override and vehicle_model_override.strip()
            else detect_vehicle_model(pdf_path.name, first_pages_text)
        )

        all_chunks: List[ExtractedChunk] = []
        chunk_idx = 0

        for page_idx in range(page_count):
            page = doc[page_idx]
            page_num = page_idx + 1
            raw_page_text = page.get_text("text") or ""
            raw_low = raw_page_text.lower()
            looks_like_table_page = any(
                kw in raw_low
                for kw in (
                    "variant",
                    "key features",
                    "technical specifications",
                    "engine & trim",
                    "engine and trim",
                    "dimensions",
                    "●",
                )
            )
            words = page.get_text("words") if looks_like_table_page else []
            large_table_boxes: List[Tuple[float, float, float, float]] = []

            if looks_like_table_page:
                try:
                    tabs = page.find_tables()
                    tables_list = tabs.tables if tabs else []
                except Exception:
                    tables_list = []
            else:
                tables_list = []

            for tab in tables_list:
                rows = _extract_table_rows_with_words(tab, words)
                if len(rows) >= 3 and len(rows[0]) >= 3:
                    # Large variant/spec matrix: suppress duplicate raw text in this box
                    if len(rows) >= 8 and len(rows[0]) >= 4:
                        large_table_boxes.append(tab.bbox)
                    for sec_title, md_table in _format_table_chunks(rows, vehicle_model, page_num):
                        all_chunks.append(
                            ExtractedChunk(
                                chunk_index=chunk_idx,
                                page_number=page_num,
                                section_title=sec_title,
                                chunk_type="table",
                                content=md_table,
                            )
                        )
                        chunk_idx += 1

            # Extract page text blocks outside large variant matrices
            blocks = page.get_text("blocks")
            kept_blocks: List[str] = []
            for blk in blocks:
                if len(blk) < 5:
                    continue
                bx0, by0, bx1, by1, btext = blk[0], blk[1], blk[2], blk[3], blk[4]
                if not isinstance(btext, str) or not btext.strip():
                    continue
                cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
                inside_large_table = any(
                    tx0 <= cx <= tx1 and ty0 <= cy <= ty1
                    for (tx0, ty0, tx1, ty1) in large_table_boxes
                )
                if not inside_large_table:
                    kept_blocks.append(btext.strip())

            page_text = _clean_whitespace("\n\n".join(kept_blocks))
            if len(page_text) >= 40:
                sec_title = _infer_section_title(page_text, page_num)
                for text_piece in _split_text_overlapping(page_text, chunk_size=1000, overlap=160):
                    enriched = f"[{vehicle_model} | Page {page_num} | {sec_title}]\n{text_piece}"
                    all_chunks.append(
                        ExtractedChunk(
                            chunk_index=chunk_idx,
                            page_number=page_num,
                            section_title=sec_title,
                            chunk_type="text",
                            content=enriched,
                        )
                    )
                    chunk_idx += 1

            # Free PyMuPDF internal page caches promptly on low-memory containers
            try:
                pymupdf.TOOLS.store_shrink(100)
            except Exception:
                pass
            gc.collect()

        return page_count, vehicle_model, all_chunks
    finally:
        doc.close()
