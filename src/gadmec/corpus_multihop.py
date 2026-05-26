"""Download and chunk MultiHop-RAG benchmark for GADMEC evaluation."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np

logger = logging.getLogger("gadmec")

CORPUS_OUT = Path("data/corpus_multihop_chunks.jsonl")
QUERIES_OUT = Path("data/queries_multihop.json")
EMBEDDINGS_OUT = Path("data/embeddings_multihop.npz")


def download_multihop_rag() -> tuple[list[dict], list[dict]]:
    """Download MultiHop-RAG from HuggingFace. Returns (corpus, queries)."""
    from datasets import load_dataset

    logger.info("Downloading MultiHop-RAG corpus from HuggingFace...")
    corpus_ds = load_dataset("yixuantt/MultiHopRAG", "corpus", split="train")
    corpus = [dict(row) for row in corpus_ds]
    logger.info(f"  Corpus: {len(corpus)} articles")

    logger.info("Downloading MultiHop-RAG queries from HuggingFace...")
    queries_ds = load_dataset("yixuantt/MultiHopRAG", "MultiHopRAG", split="train")
    queries = [dict(row) for row in queries_ds]
    logger.info(f"  Queries: {len(queries)} total")

    return corpus, queries


def chunk_articles(
    articles: list[dict],
    chunk_size: int = 500,
    overlap: int = 50,
    output_path: Path = CORPUS_OUT,
) -> list[dict]:
    """Chunk news articles into overlapping segments.

    Matches the format of corpus_arxiv.py: each chunk has fields
    'text', 'title', 'paper_idx', 'chunk_type'.
    """
    logger.info(f"Chunking {len(articles)} articles (chunk_size={chunk_size}, overlap={overlap})")

    chunks = []
    for art_idx, article in enumerate(articles):
        title = article.get("title", "")
        body = article.get("body", "")
        source = article.get("source", "")

        body = re.sub(r'\s+', ' ', body).strip()

        if not body:
            logger.warning(f"  Article {art_idx} '{title[:50]}' has empty body, skipping")
            continue

        if len(body) <= chunk_size:
            chunks.append({
                "text": body,
                "title": title,
                "paper_idx": art_idx,
                "chunk_type": "article_full",
                "source": source,
            })
        else:
            start = 0
            chunk_num = 0
            while start < len(body):
                end = start + chunk_size
                if end < len(body):
                    last_period = body.rfind('.', start + chunk_size // 2, end)
                    if last_period > start:
                        end = last_period + 1

                chunk_text = body[start:end].strip()
                if chunk_text:
                    chunks.append({
                        "text": chunk_text,
                        "title": f"{title} (part {chunk_num + 1})",
                        "paper_idx": art_idx,
                        "chunk_type": "article_part",
                        "source": source,
                    })
                    chunk_num += 1

                start = end - overlap
                if start >= len(body):
                    break

        author_str = article.get("author", "Unknown")
        category = article.get("category", "")
        published = article.get("published_at", "")
        meta_text = f"{title}. Author: {author_str}. Source: {source}. Category: {category}. Published: {published}."
        chunks.append({
            "text": meta_text,
            "title": f"{title} (metadata)",
            "paper_idx": art_idx,
            "chunk_type": "metadata",
            "source": source,
        })

    logger.info(f"Created {len(chunks)} chunks from {len(articles)} articles")
    if articles:
        logger.info(f"  Average chunks per article: {len(chunks)/len(articles):.1f}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    logger.info(f"Saved chunks to {output_path}")
    return chunks


def filter_queries(
    queries: list[dict],
    output_path: Path = QUERIES_OUT,
) -> list[dict]:
    """Filter out null_query type and save usable queries."""
    usable = [q for q in queries if q.get("question_type") != "null_query"]
    null_count = len(queries) - len(usable)
    logger.info(f"Filtered {null_count} null_query, {len(usable)} usable queries remain")

    type_counts = {}
    for q in usable:
        qt = q.get("question_type", "unknown")
        type_counts[qt] = type_counts.get(qt, 0) + 1
    logger.info(f"  Query types: {type_counts}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(usable, f, ensure_ascii=False, indent=2)

    logger.info(f"Saved {len(usable)} queries to {output_path}")
    return usable


def compute_embeddings(
    chunks_path: Path = CORPUS_OUT,
    output_path: Path = EMBEDDINGS_OUT,
) -> np.ndarray:
    """Compute and cache MiniLM embeddings for all chunks."""
    from sentence_transformers import SentenceTransformer

    chunks = []
    with open(chunks_path) as f:
        for line in f:
            chunks.append(json.loads(line))

    logger.info(f"Computing embeddings for {len(chunks)} chunks...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=256)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, embeddings=embeddings)
    logger.info(f"Saved embeddings to {output_path} (shape: {embeddings.shape})")
    return embeddings


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")

    corpus, queries = download_multihop_rag()
    chunks = chunk_articles(corpus)
    filtered = filter_queries(queries)
    embeddings = compute_embeddings()

    print(f"\nArticles: {len(corpus)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Usable queries: {len(filtered)}")
    print(f"Embeddings shape: {embeddings.shape}")
