import json
import sys
from pathlib import Path
from app.services.pdf_processor import extract_pdf_chunks


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m app.services.pdf_worker <pdf_path> [vehicle_model]")
    pdf_path = Path(sys.argv[1])
    model_override = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else None
    pages, model, chunks = extract_pdf_chunks(pdf_path, vehicle_model_override=model_override)
    payload = {
        "page_count": pages,
        "vehicle_model": model,
        "chunks": [
            {
                "chunk_index": c.chunk_index,
                "page_number": c.page_number,
                "section_title": c.section_title,
                "chunk_type": c.chunk_type,
                "content": c.content,
            }
            for c in chunks
        ],
    }
    sys.stdout.write(json.dumps(payload))


if __name__ == "__main__":
    main()
