"""Download and chunk ArXiv papers for evo-RAG full-text experiments."""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import arxiv

logger = logging.getLogger("gadmec")


def download_arxiv_papers(
    query: str = "data science machine learning",
    max_results: int = 500,
    output_path: Path = Path("data/arxiv_papers_500.jsonl"),
) -> list[dict]:
    """Download papers from ArXiv with full abstracts and summaries.

    ArXiv API provides abstracts, not full text. For full text we'd need
    PDF parsing. We use the abstract + title + categories as a richer
    representation than OpenAlex abstracts.
    """
    logger.info(f"Searching ArXiv: '{query}', max_results={max_results}")

    client = arxiv.Client(
        page_size=100,
        delay_seconds=3,
        num_retries=3,
    )

    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    papers = []
    for i, result in enumerate(client.results(search)):
        paper = {
            "title": result.title,
            "abstract": result.summary,
            "authors": [a.name for a in result.authors],
            "categories": result.categories,
            "published": result.published.isoformat() if result.published else None,
            "arxiv_id": result.entry_id,
            "pdf_url": result.pdf_url,
        }
        papers.append(paper)

        if (i + 1) % 50 == 0:
            logger.info(f"  Downloaded {i+1}/{max_results} papers")

    logger.info(f"Downloaded {len(papers)} papers total")

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for paper in papers:
            f.write(json.dumps(paper, ensure_ascii=False) + "\n")

    logger.info(f"Saved to {output_path}")
    return papers


def chunk_papers(
    papers: list[dict],
    chunk_size: int = 500,
    overlap: int = 50,
    output_path: Path = Path("data/corpus_arxiv_chunks.jsonl"),
) -> list[dict]:
    """Chunk papers into overlapping segments.

    Each abstract is split into chunks of ~chunk_size characters with overlap.
    For short abstracts (< chunk_size), the whole abstract is one chunk.
    We also create a title+categories chunk for diversity.
    """
    logger.info(f"Chunking {len(papers)} papers (chunk_size={chunk_size}, overlap={overlap})")

    chunks = []
    for paper_idx, paper in enumerate(papers):
        title = paper["title"]
        abstract = paper["abstract"]
        categories = ", ".join(paper.get("categories", []))

        # Clean abstract
        abstract = re.sub(r'\s+', ' ', abstract).strip()

        # Chunk the abstract
        if len(abstract) <= chunk_size:
            chunks.append({
                "text": abstract,
                "title": title,
                "paper_idx": paper_idx,
                "chunk_type": "abstract_full",
                "categories": categories,
            })
        else:
            # Split into overlapping chunks
            start = 0
            chunk_num = 0
            while start < len(abstract):
                end = start + chunk_size
                # Try to break at sentence boundary
                if end < len(abstract):
                    last_period = abstract.rfind('.', start + chunk_size // 2, end)
                    if last_period > start:
                        end = last_period + 1

                chunk_text = abstract[start:end].strip()
                if chunk_text:
                    chunks.append({
                        "text": chunk_text,
                        "title": f"{title} (part {chunk_num + 1})",
                        "paper_idx": paper_idx,
                        "chunk_type": "abstract_part",
                        "categories": categories,
                    })
                    chunk_num += 1

                start = end - overlap
                if start >= len(abstract):
                    break

        # Add a metadata chunk (title + categories + author info)
        author_str = ", ".join(paper.get("authors", [])[:3])
        meta_text = f"{title}. Authors: {author_str}. Categories: {categories}."
        chunks.append({
            "text": meta_text,
            "title": f"{title} (metadata)",
            "paper_idx": paper_idx,
            "chunk_type": "metadata",
            "categories": categories,
        })

    logger.info(f"Created {len(chunks)} chunks from {len(papers)} papers")
    logger.info(f"  Average chunks per paper: {len(chunks)/len(papers):.1f}")

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    logger.info(f"Saved to {output_path}")
    return chunks


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")

    # Download
    papers = download_arxiv_papers(
        query="cat:cs.LG OR cat:cs.AI OR cat:stat.ML",
        max_results=500,
        output_path=Path("data/arxiv_papers_500.jsonl"),
    )

    # Chunk
    chunks = chunk_papers(
        papers,
        chunk_size=500,
        overlap=50,
        output_path=Path("data/corpus_arxiv_chunks.jsonl"),
    )

    print(f"\nPapers: {len(papers)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Avg chunks/paper: {len(chunks)/len(papers):.1f}")
