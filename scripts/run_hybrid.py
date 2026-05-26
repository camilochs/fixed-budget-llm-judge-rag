"""GA-Hybrid : BM25 lexical signal integrated into fitness (ζ > 0).

Configuration: same as CONFIG_V3 but with ζ=0.3 (BM25 lexical bonus in fitness).
GA still optimizes coverage + diversity + coherence + sub_aspect, plus now
rewards plans whose chunks lexically match the query.

For each question: fresh GA run with hybrid fitness, fresh answer.
Output pairs:
  - hybrid_vs_greedy: hybrid GA answer vs existing Greedy answer (reused)
  - hybrid_vs_bm25: hybrid GA answer vs existing BM25 answer (reused)
  - hybrid_vs_ga: hybrid GA answer vs existing GA answer (reused)

Output: results/arxiv_{area}_hybrid_pairs.jsonl

Usage:
    uv run python scripts/run_hybrid.py csml
    uv run python scripts/run_hybrid.py matsci
"""

import argparse
import json
import logging
import random
import time
from copy import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from dotenv import load_dotenv
load_dotenv()

import openai

from gadmec.calibration import (
    Chunk, EvidencePlan, estimate_tokens,
    decompose_query, embed_sub_aspects, precompute_bm25,
)
from gadmec.ga import run_ga, GAConfig


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("run-hybrid")

def make_hybrid_config(zeta: float) -> GAConfig:
    return GAConfig(
        alpha=0.30, beta=0.15, gamma=0.00, delta=0.15,
        epsilon=0.40, sub_coverage_threshold=0.40,
        zeta=zeta,
        redundancy_threshold=0.80, min_clusters=3,
        min_similarity=0.15, seed=42,
        population_size=20, elite_fraction=0.24,
        max_generations=50, early_stop_generations=15,
    )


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
                max_completion_tokens=300, temperature=0, seed=42,
                messages=[{"role": "user", "content": f"""Answer the question using ONLY the provided evidence. Cite chunk numbers [1], [2], etc. If evidence is insufficient, say so.

Evidence:
{context}

Question: {question}

Answer:"""}],
            )
            return resp.choices[0].message.content
        except (openai.APIConnectionError, openai.APITimeoutError):
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise


def run(area_key: str, zeta: float = 0.3, tag: str = ""):
    base = Path(__file__).parent.parent
    data = base / "data"
    results = base / "results"
    CONFIG_HYBRID = make_hybrid_config(zeta)

    chunks_path = data / f"corpus_arxiv_{area_key}_chunks.jsonl"
    embs_path = data / f"embeddings_arxiv_{area_key}.npz"
    questions_path = data / f"questions_arxiv_{area_key}.json"
    main_pairs_path = results / f"arxiv_{area_key}_pairs.jsonl"
    bm25_pairs_path = results / f"arxiv_{area_key}_bm25_pairs.jsonl"
    suffix = f"_z{int(zeta*100)}" if tag else ""
    out_path = results / f"arxiv_{area_key}_hybrid{suffix}_pairs.jsonl"

    # Load existing pairs to reuse answers
    main_pairs_by_qidx = {}
    with open(main_pairs_path) as f:
        for line in f:
            entry = json.loads(line)
            main_pairs_by_qidx[entry["q_idx"]] = entry

    bm25_pairs_by_qidx = {}
    with open(bm25_pairs_path) as f:
        for line in f:
            entry = json.loads(line)
            bm25_pairs_by_qidx[entry["q_idx"]] = entry

    log.info(f"Reusing answers: {len(main_pairs_by_qidx)} main, {len(bm25_pairs_by_qidx)} BM25")

    raw_chunks = [json.loads(l) for l in open(chunks_path)]
    chunks = []
    for i, c in enumerate(raw_chunks):
        text = c.get("text", "")
        chunks.append(Chunk(index=i, text=text, title=c.get("title", ""), token_count=estimate_tokens(text)))
    embeddings = np.load(embs_path)["embeddings"]
    for i, c in enumerate(chunks):
        c.embedding = embeddings[i]
    log.info(f"Loaded {len(chunks)} chunks")

    with open(questions_path) as f:
        question_records = json.load(f)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    judge_rng = random.Random(44)  # distinct seed from main (42) and BM25 (43)

    already_done = 0
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                already_done = max(already_done, json.loads(line)["q_idx"])
        log.info(f"Resuming from q_idx > {already_done}")
    for _ in range(already_done * 3):  # 3 coin flips per pair (vs greedy, vs bm25, vs ga)
        judge_rng.random()

    with open(out_path, "a") as f_out:
        for q_rec in question_records:
            if q_rec["q_idx"] <= already_done:
                continue
            if q_rec["q_idx"] not in main_pairs_by_qidx or q_rec["q_idx"] not in bm25_pairs_by_qidx:
                continue

            q_text = q_rec["question"]
            main = main_pairs_by_qidx[q_rec["q_idx"]]
            bm25 = bm25_pairs_by_qidx[q_rec["q_idx"]]

            query_emb = model.encode(q_text)
            sims = np.array([float(np.dot(query_emb, c.embedding) /
                             (np.linalg.norm(query_emb) * np.linalg.norm(c.embedding) + 1e-8))
                             for c in chunks])
            top100 = np.argsort(-sims)[:100]
            cand_chunks = [copy(chunks[int(i)]) for i in top100]
            for j, c in enumerate(cand_chunks):
                c.index = j

            sub_aspects = decompose_query(q_text)
            sub_embs = embed_sub_aspects(sub_aspects, model)

            # Pre-compute BM25 for candidates (the GA fitness needs this)
            bm25_data = precompute_bm25(cand_chunks)

            plan_hybrid, fitness_hist = run_ga(
                cand_chunks, query_emb, CONFIG_HYBRID, sub_embs,
                question=q_text, bm25_data=bm25_data,
            )
            log.info(f"Q{q_rec['q_idx']}: HYBRID {len(plan_hybrid.chunk_indices)} chunks, "
                     f"{plan_hybrid.total_tokens} tok, fitness {fitness_hist[0]:.3f}->{fitness_hist[-1]:.3f}")

            ans_hybrid = generate_answer(q_text, plan_hybrid, cand_chunks)

            # Reuse existing answers
            m_main = main["ga_vs_greedy"]["mapping"]
            ans_greedy = main["ga_vs_greedy"]["answer_a"] if m_main["A"] == "greedy" else main["ga_vs_greedy"]["answer_b"]
            ans_ga = main["ga_vs_greedy"]["answer_a"] if m_main["A"] == "ga" else main["ga_vs_greedy"]["answer_b"]

            m_bm25 = bm25["ga_vs_bm25"]["mapping"]
            ans_bm25 = bm25["ga_vs_bm25"]["answer_a"] if m_bm25["A"] == "bm25" else bm25["ga_vs_bm25"]["answer_b"]

            # Pair vs Greedy
            coin1 = judge_rng.random() < 0.5
            if coin1:
                a1, b1, map1 = ans_greedy, ans_hybrid, {"A": "greedy", "B": "hybrid"}
            else:
                a1, b1, map1 = ans_hybrid, ans_greedy, {"A": "hybrid", "B": "greedy"}

            # Pair vs BM25
            coin2 = judge_rng.random() < 0.5
            if coin2:
                a2, b2, map2 = ans_bm25, ans_hybrid, {"A": "bm25", "B": "hybrid"}
            else:
                a2, b2, map2 = ans_hybrid, ans_bm25, {"A": "hybrid", "B": "bm25"}

            # Pair vs GA (original semantic-only)
            coin3 = judge_rng.random() < 0.5
            if coin3:
                a3, b3, map3 = ans_ga, ans_hybrid, {"A": "ga", "B": "hybrid"}
            else:
                a3, b3, map3 = ans_hybrid, ans_ga, {"A": "hybrid", "B": "ga"}

            entry = {
                "q_idx": q_rec["q_idx"], "combo_id": q_rec["combo_id"],
                "regime": q_rec["regime"], "question": q_text,
                "hybrid_vs_greedy": {"answer_a": a1, "answer_b": b1, "mapping": map1},
                "hybrid_vs_bm25":   {"answer_a": a2, "answer_b": b2, "mapping": map2},
                "hybrid_vs_ga":     {"answer_a": a3, "answer_b": b3, "mapping": map3},
                "meta": {"hybrid_chunks": len(plan_hybrid.chunk_indices),
                         "hybrid_tokens": plan_hybrid.total_tokens,
                         "fitness_start": fitness_hist[0], "fitness_end": fitness_hist[-1],
                         "config_zeta": CONFIG_HYBRID.zeta},
            }
            f_out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f_out.flush()

            if q_rec["q_idx"] % 10 == 0:
                log.info(f"=== Progress: {q_rec['q_idx']}/{len(question_records)} ===")

    log.info(f"Saved → {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("area", choices=["csml", "matsci", "both"])
    p.add_argument("--zeta", type=float, default=0.3, help="BM25 lexical weight in fitness")
    p.add_argument("--tag", type=str, default="", help="optional suffix for output file (uses zeta if any tag set)")
    args = p.parse_args()
    if args.area in ("csml", "both"):
        run("csml", args.zeta, args.tag)
    if args.area in ("matsci", "both"):
        run("matsci", args.zeta, args.tag)
