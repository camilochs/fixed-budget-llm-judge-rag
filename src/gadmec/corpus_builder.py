"""Robust, reproducible corpus builder for GADMEC benchmarks.

Methodology:
1. Query ArXiv API with FIXED parameters (query, date range, sort by submittedDate)
2. Download exactly N papers (verify count, retry failures)
3. Parse PDFs into section-level chunks (using corpus_pdf.py)
4. Save manifest with all ArXiv IDs for reproducibility
5. Compute and cache embeddings

All parameters are logged and saved in a manifest file so any reviewer
can reproduce the exact corpus.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import arxiv
import numpy as np

from gadmec.corpus_pdf import parse_pdf

logger = logging.getLogger("gadmec")


@dataclass
class CorpusConfig:
    name: str
    query: str
    date_from: str  # YYYY-MM-DD
    date_to: str    # YYYY-MM-DD
    n_papers: int
    sort_by: str = "submittedDate"
    sort_order: str = "descending"
    chunk_target_chars: int = 1600
    chunk_overlap_chars: int = 200
    seed: int = 42


CORPUS_CSML = CorpusConfig(
    name="arxiv_csml",
    query="cat:cs.LG OR cat:cs.AI OR cat:stat.ML",
    date_from="2023-01-01",
    date_to="2024-06-30",
    n_papers=500,
)

CORPUS_MATSCI = CorpusConfig(
    name="arxiv_matsci",
    query="cat:cond-mat.mtrl-sci OR cat:cond-mat.mes-hall OR cat:physics.app-ph",
    date_from="2023-01-01",
    date_to="2024-06-30",
    n_papers=500,
)


def _build_arxiv_query(config: CorpusConfig) -> str:
    """Build ArXiv API query with date range."""
    date_filter = f" AND submittedDate:[{config.date_from.replace('-','')} TO {config.date_to.replace('-','')}]"
    return config.query + date_filter


def download_papers(
    config: CorpusConfig,
    output_dir: Path,
    max_retries: int = 3,
) -> list[dict]:
    """Download papers from ArXiv with full metadata. Returns list of paper dicts."""

    pdf_dir = output_dir / "pdfs" / config.name
    pdf_dir.mkdir(parents=True, exist_ok=True)

    query = _build_arxiv_query(config)
    logger.info(f"ArXiv query: {query}")
    logger.info(f"Requesting {config.n_papers} papers, sorted by {config.sort_by} {config.sort_order}")

    sort_by = getattr(arxiv.SortCriterion, config.sort_by, arxiv.SortCriterion.SubmittedDate)
    sort_order = arxiv.SortOrder.Descending if config.sort_order == "descending" else arxiv.SortOrder.Ascending

    client = arxiv.Client(page_size=100, delay_seconds=3, num_retries=5)
    search = arxiv.Search(
        query=query,
        max_results=config.n_papers + 50,
        sort_by=sort_by,
        sort_order=sort_order,
    )

    papers = []
    seen_ids = set()

    for result in client.results(search):
        arxiv_id = result.entry_id.split("/abs/")[-1]
        if arxiv_id in seen_ids:
            continue
        seen_ids.add(arxiv_id)

        paper = {
            "arxiv_id": arxiv_id,
            "title": result.title,
            "authors": [a.name for a in result.authors],
            "abstract": result.summary,
            "categories": result.categories,
            "published": result.published.isoformat() if result.published else None,
            "updated": result.updated.isoformat() if result.updated else None,
            "pdf_url": result.pdf_url,
        }

        pdf_path = pdf_dir / f"{arxiv_id.replace('/', '_')}.pdf"
        if not pdf_path.exists():
            for attempt in range(max_retries):
                try:
                    result.download_pdf(dirpath=str(pdf_dir), filename=pdf_path.name)
                    break
                except Exception as e:
                    if attempt < max_retries - 1:
                        logger.warning(f"  Download retry {attempt+1} for {arxiv_id}: {e}")
                        time.sleep(2 ** attempt)
                    else:
                        logger.error(f"  FAILED to download {arxiv_id} after {max_retries} attempts")
                        pdf_path = None

        if pdf_path and pdf_path.exists():
            paper["pdf_path"] = str(pdf_path)
            paper["pdf_size"] = pdf_path.stat().st_size
            papers.append(paper)
        else:
            logger.warning(f"  Skipping {arxiv_id} — no PDF")

        if len(papers) >= config.n_papers:
            break

        if len(papers) % 50 == 0 and len(papers) > 0:
            logger.info(f"  Downloaded {len(papers)}/{config.n_papers}")

    if len(papers) < config.n_papers:
        logger.error(
            f"CRITICAL: Only got {len(papers)} papers, requested {config.n_papers}. "
            f"Increase max_results or broaden the query."
        )
        raise RuntimeError(f"Insufficient papers: {len(papers)} < {config.n_papers}")

    papers = papers[:config.n_papers]
    logger.info(f"Downloaded exactly {len(papers)} papers")
    return papers


def parse_corpus(
    papers: list[dict],
    config: CorpusConfig,
    output_dir: Path,
) -> list[dict]:
    """Parse all PDFs into section-level chunks."""
    logger.info(f"Parsing {len(papers)} PDFs into section-level chunks...")

    all_chunks = []
    status_counts = {"ok": 0, "fallback_page": 0, "no_text": 0, "open_failed": 0}

    for i, paper in enumerate(papers):
        pdf_path = Path(paper["pdf_path"])
        paper_id = f"{config.name}_{i:04d}"

        chunks, status = parse_pdf(
            pdf_path=pdf_path,
            paper_id=paper_id,
            arxiv_id=paper["arxiv_id"],
            title=paper["title"],
            target_chars=config.chunk_target_chars,
            overlap_chars=config.chunk_overlap_chars,
        )

        status_counts[status] = status_counts.get(status, 0) + 1

        for chunk in chunks:
            chunk["paper_idx"] = i
            all_chunks.append(chunk)

        if (i + 1) % 50 == 0:
            logger.info(f"  Parsed {i+1}/{len(papers)} papers, {len(all_chunks)} chunks so far")

    logger.info(f"Parse status: {status_counts}")
    logger.info(f"Total chunks: {len(all_chunks)} from {len(papers)} papers")
    logger.info(f"Average chunks/paper: {len(all_chunks)/len(papers):.1f}")

    chunks_path = output_dir / f"corpus_{config.name}_chunks.jsonl"
    with open(chunks_path, "w") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    logger.info(f"Saved chunks to {chunks_path}")

    return all_chunks


def compute_embeddings(
    chunks: list[dict],
    config: CorpusConfig,
    output_dir: Path,
) -> np.ndarray:
    """Compute and cache MiniLM embeddings."""
    from sentence_transformers import SentenceTransformer

    logger.info(f"Computing embeddings for {len(chunks)} chunks...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=256)

    emb_path = output_dir / f"embeddings_{config.name}.npz"
    np.savez_compressed(emb_path, embeddings=embeddings)
    logger.info(f"Saved embeddings to {emb_path} (shape: {embeddings.shape})")
    return embeddings


def save_manifest(
    papers: list[dict],
    chunks: list[dict],
    config: CorpusConfig,
    output_dir: Path,
):
    """Save reproducibility manifest with all parameters and paper IDs."""
    manifest = {
        "config": asdict(config),
        "arxiv_query_full": _build_arxiv_query(config),
        "n_papers_requested": config.n_papers,
        "n_papers_downloaded": len(papers),
        "n_chunks": len(chunks),
        "avg_chunks_per_paper": round(len(chunks) / len(papers), 1) if papers else 0,
        "paper_ids": [p["arxiv_id"] for p in papers],
        "section_distribution": _count_sections(chunks),
        "checksum": hashlib.sha256(
            json.dumps([p["arxiv_id"] for p in papers]).encode()
        ).hexdigest()[:16],
    }

    manifest_path = output_dir / f"manifest_{config.name}.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved manifest to {manifest_path}")

    papers_path = output_dir / f"papers_{config.name}.jsonl"
    with open(papers_path, "w") as f:
        for p in papers:
            entry = {k: v for k, v in p.items() if k != "pdf_path"}
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    logger.info(f"Saved paper metadata to {papers_path}")


def _count_sections(chunks: list[dict]) -> dict[str, int]:
    sections = {}
    for c in chunks:
        s = c.get("section_name", "unknown")
        sections[s] = sections.get(s, 0) + 1
    return dict(sorted(sections.items(), key=lambda x: -x[1])[:15])


def build_corpus(config: CorpusConfig, data_dir: Path = Path("data")):
    """Full pipeline: download → parse → embed → manifest."""
    data_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"{'='*60}")
    logger.info(f"Building corpus: {config.name}")
    logger.info(f"Query: {config.query}")
    logger.info(f"Date range: {config.date_from} to {config.date_to}")
    logger.info(f"Papers: {config.n_papers}")
    logger.info(f"{'='*60}")

    papers = download_papers(config, data_dir)
    assert len(papers) == config.n_papers, (
        f"Expected {config.n_papers} papers, got {len(papers)}"
    )

    chunks = parse_corpus(papers, config, data_dir)
    embeddings = compute_embeddings(chunks, config, data_dir)
    save_manifest(papers, chunks, config, data_dir)

    print(f"\n{'='*60}")
    print(f"CORPUS: {config.name}")
    print(f"  Papers: {len(papers)} (exactly {config.n_papers})")
    print(f"  Chunks: {len(chunks)}")
    print(f"  Embeddings: {embeddings.shape}")
    print(f"  Manifest: data/manifest_{config.name}.json")
    print(f"{'='*60}")

    return papers, chunks, embeddings


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")

    if len(sys.argv) < 2:
        print("Usage: python -m gadmec.corpus_builder [csml|matsci|both]")
        print("  csml   — CS/ML/AI papers (ArXiv cs.LG, cs.AI, stat.ML)")
        print("  matsci — Materials Science papers (ArXiv cond-mat.mtrl-sci)")
        print("  both   — Build both corpora")
        sys.exit(1)

    target = sys.argv[1]

    if target in ("csml", "both"):
        build_corpus(CORPUS_CSML)
    if target in ("matsci", "both"):
        build_corpus(CORPUS_MATSCI)
