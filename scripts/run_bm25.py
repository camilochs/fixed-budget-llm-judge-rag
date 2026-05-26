"""Run BM25 retrieval baseline on corpus, paired against existing GA.

For each  question:
  - Compute top-100 candidates by cosine sim (same retrieval pool as
    greedy/MMR/GA — parity guaranteed)
  - Generate BM25 plan over those candidates (2000-token budget,
    budget_fill)
  - Generate answer for the BM25 plan with GPT-5.4-mini @ T=0, seed=42
  - Reuse existing GA answer from results/arxiv_{area}_pairs.jsonl
  - Randomize A/B with a distinct seed for BM25 pair
  - Output: results/arxiv_{area}_bm25_pairs.jsonl with field
    'ga_vs_bm25' = {answer_a, answer_b, mapping}

Usage:
    uv run python scripts/run_bm25.py csml
    uv run python scripts/run_bm25.py matsci
"""

import argparse
import json
import logging
import random
import time
from copy import copy
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from dotenv import load_dotenv
load_dotenv()

import openai

from gadmec.calibration import Chunk, EvidencePlan, estimate_tokens
from gadmec.comparison import bm25_plan


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("run-bm25")


def generate_answer(question: str, plan: EvidencePlan, chunks: list[Chunk], max_retries: int = 5) -> str:
    context = "\n\n".join(
        f"[{i+1}] {chunks[idx].title}\n{chunks[idx].text}"
        for i, idx in enumerate(plan.chunk_indices)
    )
    client = openai.OpenAI()
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model="gpt-5.4-mini-2026-03-17",
                max_completion_tokens=300,
                temperature=0,
                seed=42,
                messages=[{
                    "role": "user",
                    "content": f"""Answer the question using ONLY the provided evidence. Cite chunk numbers [1], [2], etc. If evidence is insufficient, say so.

Evidence:
{context}

Question: {question}

Answer:""",
                }],
            )
            return resp.choices[0].message.content
        except (openai.APIConnectionError, openai.APITimeoutError) as e:
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                log.warning(f"API error (attempt {attempt+1}/{max_retries}), retrying in {wait}s")
                time.sleep(wait)
            else:
                raise


def run(area_key: str):
    base = Path(__file__).parent.parent
    data = base / "data"
    results = base / "results"

    chunks_path = data / f"corpus_arxiv_{area_key}_chunks.jsonl"
    embs_path = data / f"embeddings_arxiv_{area_key}.npz"
    questions_path = data / f"questions_arxiv_{area_key}.json"
    main_pairs_path = results / f"arxiv_{area_key}_pairs.jsonl"
    out_path = results / f"arxiv_{area_key}_bm25_pairs.jsonl"

    for p in [chunks_path, embs_path, questions_path, main_pairs_path]:
        if not p.exists():
            log.error(f"Missing: {p}")
            return

    main_pairs_by_qidx = {}
    with open(main_pairs_path) as f:
        for line in f:
            entry = json.loads(line)
            main_pairs_by_qidx[entry["q_idx"]] = entry
    log.info(f"Reusing GA answers from {len(main_pairs_by_qidx)} main pairs")

    raw_chunks = [json.loads(l) for l in open(chunks_path)]
    chunks = []
    for i, c in enumerate(raw_chunks):
        text = c.get("text", "")
        chunks.append(Chunk(
            index=i, text=text, title=c.get("title", ""),
            token_count=estimate_tokens(text),
        ))
    embeddings = np.load(embs_path)["embeddings"]
    for i, c in enumerate(chunks):
        c.embedding = embeddings[i]
    log.info(f"Loaded {len(chunks)} chunks, embeddings {embeddings.shape}")

    with open(questions_path) as f:
        question_records = json.load(f)

    model = SentenceTransformer("all-MiniLM-L6-v2")
    judge_rng = random.Random(43)  # distinct from main (42) for A/B independence

    already_done = 0
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                entry = json.loads(line)
                already_done = max(already_done, entry["q_idx"])
        log.info(f"Resuming from q_idx > {already_done}")
    for _ in range(already_done):
        judge_rng.random()

    with open(out_path, "a") as f_out:
        for q_rec in question_records:
            if q_rec["q_idx"] <= already_done:
                continue
            if q_rec["q_idx"] not in main_pairs_by_qidx:
                log.warning(f"q_idx {q_rec['q_idx']} not in main pairs, skipping")
                continue

            q_text = q_rec["question"]
            combo_id = q_rec["combo_id"]
            regime = q_rec["regime"]
            main = main_pairs_by_qidx[q_rec["q_idx"]]

            log.info(f"Q{q_rec['q_idx']}/{len(question_records)} [{regime} | {combo_id}]")

            query_emb = model.encode(q_text)
            sims = np.array([
                float(np.dot(query_emb, c.embedding) /
                      (np.linalg.norm(query_emb) * np.linalg.norm(c.embedding) + 1e-8))
                for c in chunks
            ])
            top100 = np.argsort(-sims)[:100]
            cand_chunks = [copy(chunks[int(i)]) for i in top100]
            for j, c in enumerate(cand_chunks):
                c.index = j

            plan_bm25 = bm25_plan(q_text, cand_chunks, budget=2000)
            log.info(f"  BM25: {len(plan_bm25.chunk_indices)} chunks, "
                     f"{plan_bm25.total_tokens} tok")

            ans_bm25 = generate_answer(q_text, plan_bm25, cand_chunks)

            # Reuse GA answer from main run
            m_main = main["ga_vs_greedy"]["mapping"]
            if m_main["A"] == "ga":
                ans_ga = main["ga_vs_greedy"]["answer_a"]
            else:
                ans_ga = main["ga_vs_greedy"]["answer_b"]

            coin = judge_rng.random() < 0.5
            if coin:
                a, b, mapping = ans_bm25, ans_ga, {"A": "bm25", "B": "ga"}
            else:
                a, b, mapping = ans_ga, ans_bm25, {"A": "ga", "B": "bm25"}

            entry = {
                "q_idx": q_rec["q_idx"],
                "combo_id": combo_id,
                "regime": regime,
                "question": q_text,
                "ga_vs_bm25": {"answer_a": a, "answer_b": b, "mapping": mapping},
                "meta": {
                    "bm25_chunks": len(plan_bm25.chunk_indices),
                    "bm25_tokens": plan_bm25.total_tokens,
                },
            }
            f_out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f_out.flush()

            if q_rec["q_idx"] % 10 == 0:
                log.info(f"  === Progress: {q_rec['q_idx']}/{len(question_records)} ===")

    log.info(f"Saved → {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("area", choices=["csml", "matsci", "both"])
    args = p.parse_args()
    if args.area in ("csml", "both"):
        run("csml")
    if args.area in ("matsci", "both"):
        run("matsci")
