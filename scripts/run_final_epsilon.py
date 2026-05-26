"""Final evaluation: two-phase decoder.

GA vs Greedy + GA vs MMR on 250 final questions.
Two-phase decoder: seeds per cluster first, then fill by quality.
Same surrogate, same top-100 candidates, same pop=20.
"""

import json
import logging
import random
from copy import copy
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sentence_transformers import SentenceTransformer

from dotenv import load_dotenv
load_dotenv()

from gadmec.calibration import (
    Chunk, EvidencePlan, estimate_tokens,
)
from gadmec.comparison import (
    top_k_plan, mmr_plan, generate_answer, judge_comparison,
)
from gadmec.ga import run_ga, GAConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("final-epsilon")

# Config: two-phase decoder, same surrogate as best result
CONFIG = GAConfig(
    alpha=0.50, beta=0.20, gamma=0.10, delta=0.20,
    epsilon=0.0, sub_coverage_threshold=0.3,
    zeta=0.0,
    redundancy_threshold=0.80, min_clusters=3,
    min_similarity=0.15, seed=42,
    population_size=20, elite_fraction=0.24,
    max_generations=50, early_stop_generations=15,
    two_phase=True,
)
TOP_K_CANDIDATES = 100


def main():
    # Load corpus
    logger.info("Loading corpus...")
    abstracts = []
    with open("data/corpus_fulltext_chunks.jsonl") as f:
        for line in f:
            abstracts.append(json.loads(line))

    chunks = []
    for i, a in enumerate(abstracts):
        text = a.get("text", "")
        chunks.append(Chunk(
            index=i, text=text, title=a.get("title", ""),
            token_count=estimate_tokens(text),
        ))

    embeddings = np.load("data/embeddings_fulltext.npz")["embeddings"]
    for i, c in enumerate(chunks):
        c.embedding = embeddings[i]
    logger.info(f"Loaded {len(chunks)} chunks")

    # Load questions
    questions = json.load(open("data/splits/final_questions.json"))
    logger.info(f"Loaded {len(questions)} final questions")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    judge_rng = random.Random(42)

    # Trackers
    ga_vs_greedy = {"ga": 0, "baseline": 0, "tie": 0}
    ga_vs_mmr = {"ga": 0, "baseline": 0, "tie": 0}
    results = []

    for q_idx, question in enumerate(questions):
        q_text = str(question) if isinstance(question, str) else question.get("question", str(question))
        logger.info(f"\nQ{q_idx+1}/{len(questions)}: {q_text[:80]}...")

        query_emb = model.encode(q_text)

        # Top-100 candidates
        sims = np.array([
            float(np.dot(query_emb, c.embedding) /
                  (np.linalg.norm(query_emb) * np.linalg.norm(c.embedding) + 1e-8))
            for c in chunks
        ])
        top_indices = np.argsort(-sims)[:TOP_K_CANDIDATES]
        cand_chunks = [copy(chunks[int(i)]) for i in top_indices]
        for j, c in enumerate(cand_chunks):
            c.index = j

        # Plan A: Greedy budget-fill
        plan_greedy = top_k_plan(query_emb, cand_chunks, budget=2000, budget_fill=True)

        # Plan B: MMR
        plan_mmr = mmr_plan(query_emb, cand_chunks, budget=2000, lambda_param=0.5)

        # Plan C: GA with two-phase decoder
        plan_ga, fitness_hist = run_ga(
            cand_chunks, query_emb, CONFIG, question=q_text,
        )
        logger.info(f"  GA: {len(plan_ga.chunk_indices)} chunks, {plan_ga.total_tokens} tok, "
                     f"fitness {fitness_hist[0]:.3f}->{fitness_hist[-1]:.3f} ({len(fitness_hist)} gen)")

        # Generate answers
        ans_greedy = generate_answer(q_text, plan_greedy, cand_chunks)
        ans_mmr = generate_answer(q_text, plan_mmr, cand_chunks)
        ans_ga = generate_answer(q_text, plan_ga, cand_chunks)

        # Judge: GA vs Greedy
        coin1 = judge_rng.random() < 0.5
        if coin1:
            v1, r1 = judge_comparison(q_text, ans_greedy, ans_ga)
            w1 = "ga" if v1 == "B" else ("baseline" if v1 == "A" else "tie")
        else:
            v1, r1 = judge_comparison(q_text, ans_ga, ans_greedy)
            w1 = "ga" if v1 == "A" else ("baseline" if v1 == "B" else "tie")
        ga_vs_greedy[w1] += 1

        # Judge: GA vs MMR
        coin2 = judge_rng.random() < 0.5
        if coin2:
            v2, r2 = judge_comparison(q_text, ans_mmr, ans_ga)
            w2 = "ga" if v2 == "B" else ("baseline" if v2 == "A" else "tie")
        else:
            v2, r2 = judge_comparison(q_text, ans_ga, ans_mmr)
            w2 = "ga" if v2 == "A" else ("baseline" if v2 == "B" else "tie")
        ga_vs_mmr[w2] += 1

        results.append({
            "q_idx": q_idx + 1,
            "question": q_text,
            "ga_vs_greedy": w1,
            "ga_vs_mmr": w2,
            "ga_chunks": len(plan_ga.chunk_indices),
            "ga_tokens": plan_ga.total_tokens,
            "greedy_chunks": len(plan_greedy.chunk_indices),
            "mmr_chunks": len(plan_mmr.chunk_indices),
            "fitness_start": fitness_hist[0],
            "fitness_end": fitness_hist[-1],
            "generations": len(fitness_hist),
        })

        logger.info(f"  GA vs Greedy: {w1} | GA vs MMR: {w2}")

        # Progress every 10 questions
        if (q_idx + 1) % 10 == 0:
            n_g = ga_vs_greedy["ga"] + ga_vs_greedy["baseline"]
            wr_g = ga_vs_greedy["ga"] / n_g if n_g > 0 else 0
            n_m = ga_vs_mmr["ga"] + ga_vs_mmr["baseline"]
            wr_m = ga_vs_mmr["ga"] / n_m if n_m > 0 else 0
            logger.info(f"\n  ========== PROGRESS {q_idx+1}/{len(questions)} ==========")
            logger.info(f"  GA vs Greedy: {ga_vs_greedy} | WR={wr_g:.0%}")
            logger.info(f"  GA vs MMR:    {ga_vs_mmr} | WR={wr_m:.0%}")
            logger.info(f"  ================================================\n")

    # Final stats
    for name, tracker in [("GA vs Greedy", ga_vs_greedy), ("GA vs MMR", ga_vs_mmr)]:
        n_dec = tracker["ga"] + tracker["baseline"]
        if n_dec > 0:
            wr = tracker["ga"] / n_dec
            binom = binomtest(tracker["ga"], n_dec, 0.5, alternative="greater")
            logger.info(f"\n{name}: GA {tracker['ga']} - Baseline {tracker['baseline']} - Ties {tracker['tie']}")
            logger.info(f"  Win rate: {wr:.0%} | p={binom.pvalue:.4f}")

    # Save
    import datetime
    import dataclasses
    output = {
        "config": dataclasses.asdict(CONFIG),
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "n_questions": len(questions),
        "ga_vs_greedy": ga_vs_greedy,
        "ga_vs_mmr": ga_vs_mmr,
        "results": results,
    }

    # Compute final p-values
    for name, key in [("ga_vs_greedy", ga_vs_greedy), ("ga_vs_mmr", ga_vs_mmr)]:
        n_dec = key["ga"] + key["baseline"]
        if n_dec > 0:
            binom = binomtest(key["ga"], n_dec, 0.5, alternative="greater")
            output[f"{name}_win_rate"] = key["ga"] / n_dec
            output[f"{name}_p_value"] = binom.pvalue

    out_path = Path("results/final_two_phase_decoder.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
