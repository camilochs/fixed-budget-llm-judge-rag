"""Download and chunk QASPER dataset for GADMEC evaluation.

QASPER has 1,585 NLP papers with full text organized by sections.
Each paper has multiple questions with ground-truth answers and evidence.
Papers are chunked by paragraph (within sections) to create a shared corpus.
"""

from __future__ import annotations

import json
import logging
import random
import re
from pathlib import Path

import numpy as np

logger = logging.getLogger("gadmec")

CORPUS_OUT = Path("data/corpus_qasper_chunks.jsonl")
QUERIES_OUT = Path("data/queries_qasper.json")
EMBEDDINGS_OUT = Path("data/embeddings_qasper.npz")


def download_qasper() -> tuple[list[dict], list[dict]]:
    """Download QASPER from HuggingFace via parquet. Returns (papers, queries)."""
    import pandas as pd

    url = "https://huggingface.co/datasets/allenai/qasper/resolve/refs%2Fconvert%2Fparquet/qasper/validation/0000.parquet"
    logger.info("Downloading QASPER validation split from parquet...")
    df = pd.read_parquet(url)
    papers = df.to_dict(orient="records")
    logger.info(f"  Papers: {len(papers)}")

    queries = []
    for paper in papers:
        paper_id = paper["id"]
        title = paper["title"]
        qas = paper["qas"]

        questions = list(qas["question"])
        answers_list = list(qas["answers"])

        for q_idx, question in enumerate(questions):
            answer_data = list(answers_list[q_idx]["answer"])

            best_answer = None
            best_evidence = []
            for ann in answer_data:
                if ann["unanswerable"]:
                    continue

                raw_spans = ann.get("extractive_spans")
                ext_spans = list(raw_spans) if raw_spans is not None and len(raw_spans) > 0 else []
                free_form = ann.get("free_form_answer", "") or ""
                yes_no = ann.get("yes_no")

                if ext_spans and any(str(s).strip() for s in ext_spans):
                    answer_text = "; ".join(str(s) for s in ext_spans if str(s).strip())
                elif free_form and str(free_form).strip():
                    answer_text = str(free_form)
                elif yes_no is not None:
                    answer_text = "Yes" if yes_no else "No"
                else:
                    continue

                raw_ev = ann.get("evidence")
                raw_evidence = list(raw_ev) if raw_ev is not None and len(raw_ev) > 0 else []
                evidence = [str(e) for e in raw_evidence if e and not str(e).startswith("FLOAT")]
                if best_answer is None or len(evidence) > len(best_evidence):
                    best_answer = answer_text
                    best_evidence = evidence

            if best_answer is None:
                continue

            queries.append({
                "question": str(question),
                "answer": best_answer,
                "evidence": best_evidence,
                "paper_id": paper_id,
                "paper_title": title,
            })

    logger.info(f"  Answerable queries: {len(queries)}")
    return papers, queries


def chunk_papers(
    papers: list[dict],
    output_path: Path = CORPUS_OUT,
) -> list[dict]:
    """Chunk papers by paragraph within sections.

    Each paragraph becomes a chunk with section context in the title.
    This preserves the heterogeneous section structure (intro/methods/results)
    that GADMEC needs.
    """
    logger.info(f"Chunking {len(papers)} papers by paragraph...")

    chunks = []
    for paper_idx, paper in enumerate(papers):
        title = paper["title"]
        abstract = paper["abstract"]
        full_text = paper["full_text"]
        section_names = list(full_text["section_name"])
        paragraphs_by_section = [list(p) for p in full_text["paragraphs"]]

        if abstract and abstract.strip():
            chunks.append({
                "text": abstract.strip(),
                "title": f"{title} [Abstract]",
                "paper_idx": paper_idx,
                "paper_id": paper["id"],
                "section": "Abstract",
                "chunk_type": "abstract",
            })

        for sec_idx, sec_name in enumerate(section_names):
            if sec_idx >= len(paragraphs_by_section):
                break
            paras = paragraphs_by_section[sec_idx]
            for para_idx, para in enumerate(paras):
                para_clean = re.sub(r'\s+', ' ', para).strip()
                if len(para_clean) < 30:
                    continue
                chunks.append({
                    "text": para_clean,
                    "title": f"{title} [{sec_name}]",
                    "paper_idx": paper_idx,
                    "paper_id": paper["id"],
                    "section": sec_name,
                    "chunk_type": "paragraph",
                })

    logger.info(f"Created {len(chunks)} chunks from {len(papers)} papers")
    if papers:
        logger.info(f"  Average chunks per paper: {len(chunks)/len(papers):.1f}")

    sections = {}
    for c in chunks:
        sec = (c.get("section") or "unknown").split(":::")[0].strip().lower()
        sections[sec] = sections.get(sec, 0) + 1
    top_sections = sorted(sections.items(), key=lambda x: -x[1])[:10]
    logger.info(f"  Top sections: {top_sections}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    logger.info(f"Saved chunks to {output_path}")
    return chunks


def save_queries(
    queries: list[dict],
    output_path: Path = QUERIES_OUT,
) -> list[dict]:
    """Save filtered queries."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(queries, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved {len(queries)} queries to {output_path}")
    return queries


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

    papers, queries = download_qasper()
    chunks = chunk_papers(papers)
    save_queries(queries)
    embeddings = compute_embeddings()

    print(f"\nPapers: {len(papers)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Answerable queries: {len(queries)}")
    print(f"Embeddings shape: {embeddings.shape}")
