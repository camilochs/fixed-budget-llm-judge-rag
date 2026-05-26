"""Run GA/greedy/MMR + GPT-5.4-mini answers on  questions.

Differences vs run_arxiv_v2.py:
  - Reads  question file (list of dicts, not list of strings).
  - Extracts q["question"] cleanly (no silent str(dict) corruption).
  - Reads  chunks + embeddings.
  - Writes  pairs with combo_id + regime preserved.

Usage:
    python scripts/run_arxiv.py csml
    python scripts/run_arxiv.py matsci
    python scripts/run_arxiv.py both
"""

import argparse
import json
import logging
import random
import sys
import time
from copy import copy
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from dotenv import load_dotenv
load_dotenv()

import openai

from gadmec.calibration import (
    Chunk, EvidencePlan, estimate_tokens,
    decompose_query, embed_sub_aspects,
)
from gadmec.comparison import top_k_plan, mmr_plan
from gadmec.ga import run_ga, GAConfig


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("run-")

CONFIG_V3 = GAConfig(
    alpha=0.30, beta=0.15, gamma=0.00, delta=0.15,
    epsilon=0.40, sub_coverage_threshold=0.40,
    zeta=0.0,
    redundancy_threshold=0.80, min_clusters=3,
    min_similarity=0.15, seed=42,
    population_size=20, elite_fraction=0.24,
    max_generations=50, early_stop_generations=15,
    two_phase=False,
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
                log.warning(f"API error (attempt {attempt+1}/{max_retries}), retrying in {wait}s: {e}")
                time.sleep(wait)
            else:
                raise


def run(area_key: str):
    """area_key is 'csml' or 'matsci'."""
    base = Path(__file__).parent.parent
    data = base / "data"
    results = base / "results"
    results.mkdir(parents=True, exist_ok=True)

    chunks_path = data / f"corpus_arxiv_{area_key}_chunks.jsonl"
    embs_path = data / f"embeddings_arxiv_{area_key}.npz"
    questions_path = data / f"questions_arxiv_{area_key}.json"
    out_path = results / f"arxiv_{area_key}_pairs.jsonl"

    for p in [chunks_path, embs_path, questions_path]:
        if not p.exists():
            log.error(f"Missing: {p}")
            return

    log.info(f"Loading chunks: {chunks_path}")
    raw_chunks = []
    with open(chunks_path) as f:
        for line in f:
            raw_chunks.append(json.loads(line))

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

    #  questions are LIST OF DICTS — extract cleanly
    with open(questions_path) as f:
        question_records = json.load(f)
    log.info(f"Loaded {len(question_records)} questions ()")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    judge_rng = random.Random(42)

    already_done = 0
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                entry = json.loads(line)
                already_done = entry["q_idx"]
        log.info(f"Resuming from q_idx > {already_done}")

    # Replay random coin flips for skipped entries to keep seed consistency
    for _ in range(already_done):
        judge_rng.random()
        judge_rng.random()

    with open(out_path, "a") as f_out:
        for q_rec in question_records:
            if q_rec["q_idx"] <= already_done:
                continue

            q_text = q_rec["question"]
            combo_id = q_rec["combo_id"]
            regime = q_rec["regime"]

            log.info(f"Q{q_rec['q_idx']}/{len(question_records)} [{regime} | {combo_id}]: {q_text[:80]}...")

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

            sub_aspects = decompose_query(q_text)
            sub_embs = embed_sub_aspects(sub_aspects, model)

            plan_greedy = top_k_plan(query_emb, cand_chunks, budget=2000, budget_fill=True)
            plan_mmr = mmr_plan(query_emb, cand_chunks, budget=2000, lambda_param=0.5)
            plan_ga, fitness_hist = run_ga(
                cand_chunks, query_emb, CONFIG_V3, sub_embs, question=q_text,
            )

            log.info(f"  GA: {len(plan_ga.chunk_indices)} chunks, {plan_ga.total_tokens} tok, "
                     f"fitness {fitness_hist[0]:.3f}->{fitness_hist[-1]:.3f}")

            ans_ga = generate_answer(q_text, plan_ga, cand_chunks)
            ans_greedy = generate_answer(q_text, plan_greedy, cand_chunks)
            ans_mmr = generate_answer(q_text, plan_mmr, cand_chunks)

            coin1 = judge_rng.random() < 0.5
            if coin1:
                a1, b1, map1 = ans_greedy, ans_ga, {"A": "greedy", "B": "ga"}
            else:
                a1, b1, map1 = ans_ga, ans_greedy, {"A": "ga", "B": "greedy"}

            coin2 = judge_rng.random() < 0.5
            if coin2:
                a2, b2, map2 = ans_mmr, ans_ga, {"A": "mmr", "B": "ga"}
            else:
                a2, b2, map2 = ans_ga, ans_mmr, {"A": "ga", "B": "mmr"}

            entry = {
                "q_idx": q_rec["q_idx"],
                "combo_id": combo_id,
                "regime": regime,
                "source_arxiv_ids": q_rec.get("source_arxiv_ids", []),
                "question": q_text,
                "sub_aspects": sub_aspects,
                "ga_vs_greedy": {"answer_a": a1, "answer_b": b1, "mapping": map1},
                "ga_vs_mmr": {"answer_a": a2, "answer_b": b2, "mapping": map2},
                "meta": {
                    "ga_chunks": len(plan_ga.chunk_indices),
                    "ga_tokens": plan_ga.total_tokens,
                    "greedy_chunks": len(plan_greedy.chunk_indices),
                    "greedy_tokens": plan_greedy.total_tokens,
                    "mmr_chunks": len(plan_mmr.chunk_indices),
                    "mmr_tokens": plan_mmr.total_tokens,
                    "fitness_start": fitness_hist[0],
                    "fitness_end": fitness_hist[-1],
                    "generations": len(fitness_hist),
                },
            }
            f_out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f_out.flush()

            if q_rec["q_idx"] % 10 == 0:
                log.info(f"  === Progress: {q_rec['q_idx']}/{len(question_records)} ===")

    log.info(f"\nSaved {len(question_records)} pairs to {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("area", choices=["csml", "matsci", "both"])
    args = p.parse_args()
    if args.area in ("csml", "both"):
        run("csml")
    if args.area in ("matsci", "both"):
        run("matsci")
