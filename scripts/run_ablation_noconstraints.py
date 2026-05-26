"""Mechanism check: random_fitness + NO constraints (k=0, redundancy=0).

Test hypothesis: random_fitness's low WR (37-43%) is because GA constraints
(k≥3 clusters, redundancy≤0.80) push selection away from greedy optimum.

If WR returns toward 50% when constraints are removed, the constraint-push
hypothesis is supported. If still ≤45%, something else is going on.

Output: results/arxiv_{area}_ablation_random_fitness_noconstraints_pairs.jsonl

Usage:
    uv run python scripts/run_ablation_noconstraints.py csml
    uv run python scripts/run_ablation_noconstraints.py matsci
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
    decompose_query, embed_sub_aspects,
)
from gadmec.ga import run_ga, GAConfig


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("run-rfnc")

# random_fitness + no_constraints (k=0, redundancy=0, others same as )
CONFIG = GAConfig(
    alpha=0.30, beta=0.15, gamma=0.00, delta=0.15,
    epsilon=0.40, sub_coverage_threshold=0.40, zeta=0.0,
    redundancy_threshold=0.0,   # disabled (was 0.80)
    min_clusters=0,             # disabled (was 3)
    min_similarity=0.15, seed=42,
    population_size=20, elite_fraction=0.24,
    max_generations=50, early_stop_generations=15,
    random_fitness=True,        # random fitness, no constraints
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


def run(area_key: str):
    base = Path(__file__).parent.parent
    data = base / "data"
    results = base / "results"

    chunks_path = data / f"corpus_arxiv_{area_key}_chunks.jsonl"
    embs_path = data / f"embeddings_arxiv_{area_key}.npz"
    questions_path = data / f"questions_arxiv_{area_key}.json"
    main_pairs_path = results / f"arxiv_{area_key}_pairs.jsonl"
    out_path = results / f"arxiv_{area_key}_ablation_random_fitness_noconstraints_pairs.jsonl"

    main_pairs_by_qidx = {}
    with open(main_pairs_path) as f:
        for line in f:
            entry = json.loads(line)
            main_pairs_by_qidx[entry["q_idx"]] = entry

    raw_chunks = [json.loads(l) for l in open(chunks_path)]
    chunks = []
    for i, c in enumerate(raw_chunks):
        text = c.get("text", "")
        chunks.append(Chunk(index=i, text=text, title=c.get("title", ""), token_count=estimate_tokens(text)))
    embeddings = np.load(embs_path)["embeddings"]
    for i, c in enumerate(chunks):
        c.embedding = embeddings[i]

    with open(questions_path) as f:
        question_records = json.load(f)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    judge_rng = random.Random(42 + hash("rfnc") % 1000)

    already_done = 0
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                already_done = max(already_done, json.loads(line)["q_idx"])
    for _ in range(already_done):
        judge_rng.random()

    with open(out_path, "a") as f_out:
        for q_rec in question_records:
            if q_rec["q_idx"] <= already_done:
                continue
            if q_rec["q_idx"] not in main_pairs_by_qidx:
                continue
            q_text = q_rec["question"]
            main = main_pairs_by_qidx[q_rec["q_idx"]]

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

            plan_ga, fitness_hist = run_ga(cand_chunks, query_emb, CONFIG, sub_embs, question=q_text)
            log.info(f"Q{q_rec['q_idx']}: GA[rf+noconstraints] {len(plan_ga.chunk_indices)} chunks, "
                     f"{plan_ga.total_tokens} tok")

            ans_ga = generate_answer(q_text, plan_ga, cand_chunks)

            m_main = main["ga_vs_greedy"]["mapping"]
            ans_greedy = main["ga_vs_greedy"]["answer_a"] if m_main["A"] == "greedy" else main["ga_vs_greedy"]["answer_b"]

            coin = judge_rng.random() < 0.5
            if coin:
                a, b, mapping = ans_greedy, ans_ga, {"A": "greedy", "B": "ga_ablation"}
            else:
                a, b, mapping = ans_ga, ans_greedy, {"A": "ga_ablation", "B": "greedy"}

            entry = {
                "q_idx": q_rec["q_idx"], "combo_id": q_rec["combo_id"],
                "regime": q_rec["regime"], "ablation": "random_fitness_noconstraints",
                "question": q_text, "sub_aspects": sub_aspects,
                "ga_vs_greedy": {"answer_a": a, "answer_b": b, "mapping": mapping},
                "meta": {"ga_chunks": len(plan_ga.chunk_indices),
                         "ga_tokens": plan_ga.total_tokens,
                         "fitness_start": fitness_hist[0], "fitness_end": fitness_hist[-1]},
            }
            f_out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f_out.flush()

    log.info(f"Saved → {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("area", choices=["csml", "matsci", "both"])
    args = p.parse_args()
    if args.area in ("csml", "both"):
        run("csml")
    if args.area in ("matsci", "both"):
        run("matsci")
