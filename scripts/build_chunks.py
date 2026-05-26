"""Download PDFs and build section chunks + embeddings for corpus.

For each area:
  1. Read papers_arxiv_{area}.jsonl
  2. Download missing PDFs to data/pdfs/{arxiv_id}.pdf
  3. Chunk each PDF (section-level via corpus_pdf.parse_pdf)
  4. Write data/corpus_arxiv_{area}_chunks.jsonl (chunks preserve combo_ids)
  5. Compute embeddings → data/embeddings_arxiv_{area}.npz

Resume-safe: skips PDFs already on disk, skips chunks already in jsonl.

Usage:
    python scripts/build_chunks.py csml
    python scripts/build_chunks.py matsci
    python scripts/build_chunks.py both
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import requests

from gadmec.corpus_pdf import parse_pdf


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("chunks-")

BASE = Path(__file__).parent.parent
DATA = BASE / "data"
PDFS_DIR = DATA / "pdfs_v3"
PDFS_DIR.mkdir(exist_ok=True)


def download_pdf(pdf_url: str, dest: Path, max_retries: int = 3) -> bool:
    """Download a single PDF if not already on disk. Return True on success."""
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    for attempt in range(max_retries):
        try:
            r = requests.get(pdf_url, timeout=60, stream=True)
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            if dest.stat().st_size < 1000:
                dest.unlink(missing_ok=True)
                return False
            return True
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                log.warning(f"Failed {pdf_url}: {e}")
                return False
    return False


def build_for_area(area_key: str):
    papers_path = DATA / f"papers_arxiv_{area_key}.jsonl"
    chunks_path = DATA / f"corpus_arxiv_{area_key}_chunks.jsonl"
    embs_path = DATA / f"embeddings_arxiv_{area_key}.npz"

    papers = []
    with open(papers_path) as f:
        for line in f:
            papers.append(json.loads(line))
    log.info(f"\n=== {area_key}: {len(papers)} papers ===")

    # Already-chunked arxiv_ids
    done_ids = set()
    if chunks_path.exists():
        with open(chunks_path) as f:
            for line in f:
                done_ids.add(json.loads(line)["arxiv_id"])
        log.info(f"Resuming: {len(done_ids)} papers already chunked")

    # 1+2: download PDFs (in order)
    log.info("Downloading PDFs...")
    fails = []
    for i, p in enumerate(papers, 1):
        aid = p["arxiv_id"]
        if aid in done_ids:
            continue
        dest = PDFS_DIR / f"{aid}.pdf"
        ok = download_pdf(p["pdf_url"], dest)
        if not ok:
            fails.append(aid)
        if i % 25 == 0:
            log.info(f"  {i}/{len(papers)} ({len(fails)} fails)")
    log.info(f"PDF download: {len(papers) - len(fails)}/{len(papers)} ok")

    # 3: chunk PDFs (append-only)
    log.info("Chunking PDFs...")
    status_counts = {"ok": 0, "fallback_page": 0, "no_text": 0, "open_failed": 0}
    new_chunks_total = 0
    with open(chunks_path, "a") as f_out:
        for i, p in enumerate(papers, 1):
            aid = p["arxiv_id"]
            if aid in done_ids:
                continue
            pdf_path = PDFS_DIR / f"{aid}.pdf"
            if not pdf_path.exists():
                continue
            chunks, status = parse_pdf(
                pdf_path=pdf_path,
                paper_id=aid,
                arxiv_id=aid,
                title=p["title"],
            )
            status_counts[status] = status_counts.get(status, 0) + 1
            # Inject combo_ids and area into each chunk for downstream stratification
            for c in chunks:
                c["combo_ids"] = p.get("combo_ids", [])
                c["area"] = area_key
                f_out.write(json.dumps(c, ensure_ascii=False) + "\n")
            new_chunks_total += len(chunks)
            if i % 25 == 0:
                log.info(f"  {i}/{len(papers)}: total {new_chunks_total} new chunks")
    log.info(f"Chunking: {dict(status_counts)} | total new chunks: {new_chunks_total}")

    # 4: count final chunks
    n_chunks = 0
    with open(chunks_path) as f:
        for _ in f:
            n_chunks += 1
    log.info(f"Total chunks: {n_chunks}")

    # 5: embeddings
    log.info("Computing embeddings...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = []
    with open(chunks_path) as f:
        for line in f:
            c = json.loads(line)
            # Use title + section_name + text for the embedding
            text = f"{c.get('title','')} [{c.get('section_name','')}] {c.get('text','')}"
            texts.append(text[:3000])  # cap long sections to keep embedding stable
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True)
    np.savez_compressed(embs_path, embeddings=embeddings)
    log.info(f"Embeddings shape: {embeddings.shape} → {embs_path}")

    return {
        "n_papers": len(papers),
        "n_pdf_fails": len(fails),
        "n_chunks": n_chunks,
        "embeddings_shape": list(embeddings.shape),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("area", choices=["csml", "matsci", "both"])
    args = p.parse_args()
    summary = {}
    if args.area in ("csml", "both"):
        summary["csml"] = build_for_area("csml")
    if args.area in ("matsci", "both"):
        summary["matsci"] = build_for_area("matsci")
    print()
    for k, v in summary.items():
        print(f"{k}: {v}")
