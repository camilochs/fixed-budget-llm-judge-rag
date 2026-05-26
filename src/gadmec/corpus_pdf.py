"""Parse ArXiv PDFs into section-level chunks for evo-RAG.

Uses PyMuPDF to extract text with font metadata, detect section headers,
and chunk by section with overlap.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import fitz  # pymupdf

logger = logging.getLogger("gadmec")

SECTION_RE = re.compile(
    r'(?:(?:[IVX]+|[\d]+)[\.\s]+\d*\.?\s*)?'
    r'(Abstract|Introduction|Related\s*[Ww]ork|Background|Preliminar\w*|'
    r'Methodology?|Methods?|Approach|Model|Framework|Architecture|'
    r'Experiment\w*|Evaluation\w*|Results?|Analysis\w*|'
    r'Discussion|Conclusion\w*|'
    r'ABSTRACT|INTRODUCTION|RELATED\s*WORK|BACKGROUND|PRELIMINAR\w*|'
    r'METHODOLOGY?|METHODS?|APPROACH|MODEL|FRAMEWORK|ARCHITECTURE|'
    r'EXPERIMENT\w*|EVALUATION\w*|RESULTS?|ANALYSIS\w*|'
    r'DISCUSSION|CONCLUSION\w*)',
    re.IGNORECASE
)

DISCARD_RE = re.compile(
    r'^(acknowledgm|references?|appendix|bibliography)',
    re.IGNORECASE
)

IEEE_HEADER_RE = re.compile(r'^[IVX]+\.\s+[A-Z][A-Z\s\-]+$')


def _get_body_size(doc: fitz.Document, max_pages: int = 5) -> float:
    """Find the most common font size (= body text size)."""
    size_counts: dict[float, int] = {}
    for pnum in range(min(max_pages, len(doc))):
        for block in doc[pnum].get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    sz = round(span["size"], 1)
                    size_counts[sz] = size_counts.get(sz, 0) + len(span["text"])
    return max(size_counts, key=size_counts.get) if size_counts else 10.0


def _normalize_section(raw: str) -> str:
    """'1. Introduction', 'II. INTRODUCTION' -> 'Introduction'."""
    s = re.sub(r'^\s*(?:[IVX]+|[\d]+)[\.\s]+\d*\.?\s*', '', raw).strip()
    s = re.sub(r'\s+', ' ', s)
    return s.title() if s.isupper() else s


def _extract_sections(doc: fitz.Document) -> list[dict]:
    """Extract sections from PDF using font-size heuristic + regex."""
    body_size = _get_body_size(doc)

    # Collect all lines with metadata
    events = []
    for pnum in range(len(doc)):
        for block in doc[pnum].get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue
            for line in block["lines"]:
                spans = line.get("spans", [])
                if not spans:
                    continue
                text = re.sub(r'\s+', ' ', " ".join(s["text"] for s in spans)).strip()
                if not text:
                    continue
                max_sz = max(s["size"] for s in spans)
                is_bold = bool(spans[0]["flags"] & 16)
                is_header = (
                    2 < len(text) < 80 and
                    (max_sz >= body_size * 1.05 or is_bold) and
                    SECTION_RE.search(text)
                )
                events.append((pnum + 1, text, is_header))

    # Pass 1: Font-size based section detection
    sections = []
    current_name = "preamble"
    current_page = 1
    current_lines = []
    method = "font_size"

    for page, text, is_hdr in events:
        if is_hdr and SECTION_RE.search(text):
            if current_lines:
                sections.append({
                    "name": _normalize_section(current_name),
                    "text": " ".join(current_lines),
                    "page_start": current_page,
                    "method": method,
                })
            current_name = text
            current_page = page
            current_lines = []
            continue
        current_lines.append(text)

    if current_lines:
        sections.append({
            "name": _normalize_section(current_name),
            "text": " ".join(current_lines),
            "page_start": current_page,
            "method": method,
        })

    # Check if we got enough real sections
    real = [s for s in sections
            if SECTION_RE.search(s["name"]) and s["name"].lower() != "preamble"]

    # Pass 2: IEEE all-caps fallback if < 2 sections detected
    if len(real) < 2:
        ieee_sections = []
        current_name = "preamble"
        current_page = 1
        current_lines = []

        for page, text, _ in events:
            if IEEE_HEADER_RE.match(text.strip()):
                if current_lines:
                    ieee_sections.append({
                        "name": _normalize_section(current_name),
                        "text": " ".join(current_lines),
                        "page_start": current_page,
                        "method": "font_size+ieee",
                    })
                current_name = text.strip()
                current_page = page
                current_lines = []
            else:
                current_lines.append(text)

        if current_lines:
            ieee_sections.append({
                "name": _normalize_section(current_name),
                "text": " ".join(current_lines),
                "page_start": current_page,
                "method": "font_size+ieee",
            })

        ieee_real = [s for s in ieee_sections
                     if SECTION_RE.search(s["name"]) and s["name"].lower() != "preamble"]
        if len(ieee_real) >= 2:
            sections = ieee_sections

    return sections


def _chunk_text(
    text: str,
    target_chars: int = 1600,
    max_chars: int = 2400,
    overlap_chars: int = 200,
) -> list[tuple[int, str]]:
    """Split text into overlapping chunks. Returns (char_start, chunk_text)."""
    if len(text) <= max_chars:
        return [(0, text)]

    chunks = []
    start = 0
    while start < len(text):
        end = start + target_chars
        if end < len(text):
            boundary = text.rfind('.', start + target_chars // 2, end)
            if boundary > start:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append((start, chunk))
        start = end - overlap_chars
        if start >= len(text):
            break
    return chunks


def parse_pdf(
    pdf_path: Path,
    paper_id: str,
    arxiv_id: str,
    title: str,
    target_chars: int = 1600,
    overlap_chars: int = 200,
) -> tuple[list[dict], str]:
    """Parse one PDF into section-level chunks.

    Returns (chunks, status) where status is "ok" | "fallback_page" | "no_text" | "open_failed".
    """
    try:
        doc = fitz.open(str(pdf_path))
    except Exception as e:
        logger.warning(f"Cannot open {pdf_path}: {e}")
        return [], "open_failed"

    sample = doc[0].get_text("text") if len(doc) > 0 else ""
    if len(sample.strip()) < 50:
        return [], "no_text"

    sections = _extract_sections(doc)

    # Filter to real content sections (discard references, acknowledgments)
    real = [s for s in sections
            if SECTION_RE.search(s["name"])
            and not DISCARD_RE.match(s["name"])
            and len(s["text"].strip()) > 100]

    chunks = []

    if len(real) < 2:
        # Fallback: page-level chunking
        for pnum in range(len(doc)):
            page_text = doc[pnum].get_text("text").strip()
            if not page_text or len(page_text) < 50:
                continue
            sub = _chunk_text(page_text, target_chars, overlap_chars=overlap_chars)
            for cidx, (cstart, ctext) in enumerate(sub):
                chunks.append({
                    "paper_id": paper_id,
                    "arxiv_id": arxiv_id,
                    "title": title,
                    "section_name": f"page_{pnum+1}",
                    "section_index": pnum,
                    "chunk_index": cidx,
                    "chunk_type": "fallback_page",
                    "page_start": pnum + 1,
                    "text": ctext,
                    "token_count": len(ctext) // 4,
                    "detection_method": "page_fallback",
                })
        return chunks, "fallback_page"

    for sidx, section in enumerate(real):
        sub = _chunk_text(section["text"], target_chars, overlap_chars=overlap_chars)
        for cidx, (cstart, ctext) in enumerate(sub):
            chunks.append({
                "paper_id": paper_id,
                "arxiv_id": arxiv_id,
                "title": title,
                "section_name": section["name"],
                "section_index": sidx,
                "chunk_index": cidx,
                "chunk_type": "section",
                "page_start": section["page_start"],
                "text": ctext,
                "token_count": len(ctext) // 4,
                "detection_method": section["method"],
            })

    return chunks, "ok"


def parse_corpus(
    pdf_dir: Path = Path("data/pdfs"),
    metadata_path: Path = Path("data/arxiv_papers_500.jsonl"),
    output_path: Path = Path("data/corpus_fulltext_chunks.jsonl"),
    target_chars: int = 1600,
    overlap_chars: int = 200,
) -> dict:
    """Parse all PDFs into section-level chunks."""
    # Build metadata index
    meta_index = {}
    with open(metadata_path) as f:
        for line in f:
            d = json.loads(line)
            bare_id = d["arxiv_id"].rstrip("/").split("/")[-1]
            meta_index[bare_id] = d

    all_chunks = []
    stats = {"ok": 0, "fallback_page": 0, "no_text": 0, "open_failed": 0, "no_meta": 0}
    section_counts = {}

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    logger.info(f"Parsing {len(pdf_files)} PDFs from {pdf_dir}")

    for i, pdf_path in enumerate(pdf_files):
        paper_id = pdf_path.stem
        meta = meta_index.get(paper_id)
        if meta is None:
            stats["no_meta"] += 1
            continue

        chunks, status = parse_pdf(
            pdf_path, paper_id, meta["arxiv_id"], meta["title"],
            target_chars, overlap_chars,
        )
        stats[status] += 1
        all_chunks.extend(chunks)

        # Track section distribution
        for c in chunks:
            sn = c["section_name"]
            section_counts[sn] = section_counts.get(sn, 0) + 1

        if (i + 1) % 50 == 0:
            logger.info(f"  Progress: {i+1}/{len(pdf_files)} | Chunks: {len(all_chunks)} | Status: {stats}")

    logger.info(f"\nParse complete:")
    logger.info(f"  Status: {stats}")
    logger.info(f"  Total chunks: {len(all_chunks)}")
    logger.info(f"  Avg chunks/paper: {len(all_chunks)/max(1, stats['ok']+stats['fallback_page']):.1f}")

    # Top section types
    top_sections = sorted(section_counts.items(), key=lambda x: -x[1])[:15]
    logger.info(f"  Top sections: {top_sections}")

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    logger.info(f"  Saved to {output_path}")

    return {
        "stats": stats,
        "total_chunks": len(all_chunks),
        "section_distribution": dict(top_sections),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
    result = parse_corpus()
    print(f"\nTotal chunks: {result['total_chunks']}")
    print(f"Stats: {result['stats']}")
    print(f"Top sections: {result['section_distribution']}")
