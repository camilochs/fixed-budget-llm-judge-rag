"""Sanity check: do the 3 GA configs (full , random_fitness, no_subaspect)
produce DIFFERENT chunk-index outputs on the same 10 questions?

Per memory `feedback_evorag_ablation_anomaly`, an earlier ablation had
no_redundancy ≡ no_decoder_diversity (250/250 identical chunk selections).
This script catches that bug BEFORE running the full pipeline.

Output: results/operator_diff_check.json
        Pass criterion: ≥70% of the 10 questions have at least one chunk
        index different between any two configs.

Usage:
    uv run python scripts/operator_diff_ablations.py csml
"""

import argparse
import json
import random
from copy import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from dotenv import load_dotenv
load_dotenv()

from gadmec.calibration import Chunk, estimate_tokens, decompose_query, embed_sub_aspects
from gadmec.ga import run_ga, GAConfig


CONFIG_V3 = GAConfig(
    alpha=0.30, beta=0.15, gamma=0.00, delta=0.15,
    epsilon=0.40, sub_coverage_threshold=0.40, zeta=0.0,
    redundancy_threshold=0.80, min_clusters=3,
    min_similarity=0.15, seed=42,
    population_size=20, elite_fraction=0.24,
    max_generations=50, early_stop_generations=15,
)


def run(area_key: str, n_questions: int = 10):
    base = Path(__file__).parent.parent
    data = base / "data"
    results = base / "results"

    raw_chunks = [json.loads(l) for l in open(data / f"corpus_arxiv_{area_key}_chunks.jsonl")]
    chunks = []
    for i, c in enumerate(raw_chunks):
        text = c.get("text", "")
        chunks.append(Chunk(
            index=i, text=text, title=c.get("title", ""),
            token_count=estimate_tokens(text),
        ))
    embeddings = np.load(data / f"embeddings_arxiv_{area_key}.npz")["embeddings"]
    for i, c in enumerate(chunks):
        c.embedding = embeddings[i]

    with open(data / f"questions_arxiv_{area_key}.json") as f:
        question_records = json.load(f)
    # Take first 10 questions (deterministic)
    sample = question_records[:n_questions]

    model = SentenceTransformer("all-MiniLM-L6-v2")

    configs = {
        "full_v3":         CONFIG_V3,
        "random_fitness":  replace(CONFIG_V3, random_fitness=True),
        "no_subaspect":    replace(CONFIG_V3, epsilon=0.0),
    }

    per_question = []
    for q_rec in sample:
        q_text = q_rec["question"]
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

        plans = {}
        for name, cfg in configs.items():
            plan, _ = run_ga(cand_chunks, query_emb, cfg, sub_embs, question=q_text)
            plans[name] = sorted(plan.chunk_indices)

        per_question.append({
            "q_idx": q_rec["q_idx"],
            "question_preview": q_text[:80],
            "full_v3":         plans["full_v3"],
            "random_fitness":  plans["random_fitness"],
            "no_subaspect":    plans["no_subaspect"],
            "diff_full_vs_random":   plans["full_v3"] != plans["random_fitness"],
            "diff_full_vs_nosub":    plans["full_v3"] != plans["no_subaspect"],
            "diff_random_vs_nosub":  plans["random_fitness"] != plans["no_subaspect"],
        })
        print(f"Q{q_rec['q_idx']}: "
              f"full≠random={per_question[-1]['diff_full_vs_random']}, "
              f"full≠nosub={per_question[-1]['diff_full_vs_nosub']}, "
              f"random≠nosub={per_question[-1]['diff_random_vs_nosub']}")

    # Summary
    n = len(per_question)
    pct_full_vs_random = sum(p["diff_full_vs_random"] for p in per_question) / n
    pct_full_vs_nosub = sum(p["diff_full_vs_nosub"] for p in per_question) / n
    pct_random_vs_nosub = sum(p["diff_random_vs_nosub"] for p in per_question) / n

    print(f"\n=== {area_key.upper()} operator-diff check (n={n}) ===")
    print(f"full_v3 ≠ random_fitness:  {pct_full_vs_random*100:.0f}%")
    print(f"full_v3 ≠ no_subaspect:    {pct_full_vs_nosub*100:.0f}%")
    print(f"random ≠ no_subaspect:     {pct_random_vs_nosub*100:.0f}%")

    pass_criterion = (
        pct_full_vs_random >= 0.7 and
        pct_full_vs_nosub >= 0.7 and
        pct_random_vs_nosub >= 0.7
    )
    print(f"\nPass criterion (all ≥70%): {'PASS' if pass_criterion else 'FAIL'}")
    if not pass_criterion:
        print("⚠ ABLATIONS HAVE OVERLAP — INVESTIGATE BEFORE RUNNING FULL PIPELINE")

    out = {
        "area": area_key,
        "n_questions": n,
        "pct_full_vs_random": pct_full_vs_random,
        "pct_full_vs_nosub": pct_full_vs_nosub,
        "pct_random_vs_nosub": pct_random_vs_nosub,
        "pass_criterion_70pct": pass_criterion,
        "per_question": per_question,
    }
    out_path = results / f"operator_diff_check_{area_key}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("area", choices=["csml", "matsci"])
    p.add_argument("--n", type=int, default=10)
    args = p.parse_args()
    run(args.area, args.n)
