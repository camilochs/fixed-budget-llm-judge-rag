"""Run GADMEC vs baselines on MultiHop-RAG benchmark.

Design decisions (from agent review):
- Config  frozen (generalization test, not retuning)
- 300 queries, stratified by type (no null_query)
- Evaluation: LLM-as-judge pairwise + ground-truth string containment
- Homogeneity check must pass first (run analyze_multihop_homogeneity.py)
"""

import json
import logging
import random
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
logger = logging.getLogger("multihop")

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

N_QUERIES = 300


def stratified_sample(queries: list[dict], n: int, seed: int = 42) -> list[dict]:
    """Stratified sample by question_type, proportional allocation."""
    rng = random.Random(seed)
    by_type = {}
    for q in queries:
        qt = q.get("question_type", "unknown")
        by_type.setdefault(qt, []).append(q)

    total = sum(len(v) for v in by_type.values())
    sampled = []
    for qt, qs in sorted(by_type.items()):
        k = max(1, round(n * len(qs) / total))
        k = min(k, len(qs))
        sampled.extend(rng.sample(qs, k))

    rng.shuffle(sampled)
    return sampled[:n]


def check_ground_truth(generated: str, ground_truth: str) -> bool:
    """Normalized string containment check."""
    gen_lower = generated.lower().strip()
    gt_lower = ground_truth.lower().strip()
    for article in ["the ", "a ", "an "]:
        if gt_lower.startswith(article):
            gt_lower_no_article = gt_lower[len(article):]
            if gt_lower_no_article in gen_lower:
                return True
    return gt_lower in gen_lower


def generate_answer(question: str, plan: EvidencePlan, chunks: list[Chunk], max_retries: int = 5) -> str:
    context = "\n\n".join(
        f"[{i+1}] {chunks[idx].title}\n{chunks[idx].text}"
        for i, idx in enumerate(plan.chunk_indices)
    )
    client = openai.OpenAI()
    import time
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-5.4-mini-2026-03-17",
                max_completion_tokens=300,
                temperature=0,
                seed=42,
                messages=[{
                    "role": "user",
                    "content": f"""Answer the question using ONLY the provided evidence. Be specific and concise. If evidence is insufficient, say so.

Evidence:
{context}

Question: {question}

Answer:"""
                }],
            )
            return response.choices[0].message.content
        except (openai.APIConnectionError, openai.APITimeoutError) as e:
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                logger.warning(f"API error (attempt {attempt+1}/{max_retries}), retrying in {wait}s: {e}")
                time.sleep(wait)
            else:
                raise


def main():
    homogeneity_path = Path("results/multihop_homogeneity.json")
    if not homogeneity_path.exists():
        logger.error("Run analyze_multihop_homogeneity.py first!")
        return
    with open(homogeneity_path) as f:
        hom = json.load(f)
    logger.info(f"Corpus homogeneity: intra_mean={hom['intra_mean']:.4f}")
    if hom["intra_mean"] > 0.85:
        logger.warning("HIGH HOMOGENEITY — results will be framed as boundary-condition test")

    logger.info("Loading corpus...")
    raw_chunks = []
    with open("data/corpus_multihop_chunks.jsonl") as f:
        for line in f:
            raw_chunks.append(json.loads(line))

    chunks = []
    for i, c in enumerate(raw_chunks):
        text = c.get("text", "")
        chunks.append(Chunk(
            index=i, text=text, title=c.get("title", ""),
            token_count=estimate_tokens(text),
        ))

    embeddings = np.load("data/embeddings_multihop.npz")["embeddings"]
    for i, c in enumerate(chunks):
        c.embedding = embeddings[i]
    logger.info(f"Loaded {len(chunks)} chunks")

    all_queries = json.load(open("data/queries_multihop.json"))
    queries = stratified_sample(all_queries, N_QUERIES)
    logger.info(f"Selected {len(queries)} queries (stratified)")

    type_counts = {}
    for q in queries:
        qt = q.get("question_type", "unknown")
        type_counts[qt] = type_counts.get(qt, 0) + 1
    logger.info(f"  Types: {type_counts}")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    judge_rng = random.Random(42)

    out_path = Path("results/multihop_pairs.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gt_results = {"ga": 0, "greedy": 0, "mmr": 0}
    gt_total = 0

    already_done = 0
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                entry = json.loads(line)
                already_done = entry["q_idx"]
                gt_check = entry.get("ground_truth_check", {})
                gt_answer_existing = entry.get("ground_truth", "")
                if gt_answer_existing:
                    gt_total += 1
                    if gt_check.get("ga_correct"):
                        gt_results["ga"] += 1
                    if gt_check.get("greedy_correct"):
                        gt_results["greedy"] += 1
                    if gt_check.get("mmr_correct"):
                        gt_results["mmr"] += 1
        logger.info(f"Resuming from query {already_done + 1} ({already_done} already done)")

    for i in range(already_done):
        judge_rng.random()
        judge_rng.random()

    with open(out_path, "a") as f_out:
        for q_idx, query_data in enumerate(queries):
            if q_idx < already_done:
                continue
            q_text = query_data["query"]
            gt_answer = query_data.get("answer", "")
            q_type = query_data.get("question_type", "unknown")
            logger.info(f"Q{q_idx+1}/{len(queries)} [{q_type}]: {q_text[:80]}...")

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
            logger.info(f"  Sub-aspects ({len(sub_aspects)}): {sub_aspects}")

            plan_greedy = top_k_plan(query_emb, cand_chunks, budget=2000, budget_fill=True)
            plan_mmr = mmr_plan(query_emb, cand_chunks, budget=2000, lambda_param=0.5)
            plan_ga, fitness_hist = run_ga(
                cand_chunks, query_emb, CONFIG_V3, sub_embs, question=q_text,
            )

            logger.info(f"  GA: {len(plan_ga.chunk_indices)} chunks, {plan_ga.total_tokens} tok, "
                         f"fitness {fitness_hist[0]:.3f}->{fitness_hist[-1]:.3f}")
            logger.info(f"  Greedy: {len(plan_greedy.chunk_indices)} chunks, {plan_greedy.total_tokens} tok")
            logger.info(f"  MMR: {len(plan_mmr.chunk_indices)} chunks, {plan_mmr.total_tokens} tok")

            ans_ga = generate_answer(q_text, plan_ga, cand_chunks)
            ans_greedy = generate_answer(q_text, plan_greedy, cand_chunks)
            ans_mmr = generate_answer(q_text, plan_mmr, cand_chunks)

            gt_ga = check_ground_truth(ans_ga, gt_answer) if gt_answer else None
            gt_greedy = check_ground_truth(ans_greedy, gt_answer) if gt_answer else None
            gt_mmr = check_ground_truth(ans_mmr, gt_answer) if gt_answer else None

            if gt_answer:
                gt_total += 1
                if gt_ga:
                    gt_results["ga"] += 1
                if gt_greedy:
                    gt_results["greedy"] += 1
                if gt_mmr:
                    gt_results["mmr"] += 1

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
                "q_idx": q_idx + 1,
                "question": q_text,
                "question_type": q_type,
                "ground_truth": gt_answer,
                "sub_aspects": sub_aspects,
                "ga_vs_greedy": {"answer_a": a1, "answer_b": b1, "mapping": map1},
                "ga_vs_mmr": {"answer_a": a2, "answer_b": b2, "mapping": map2},
                "ground_truth_check": {
                    "ga_correct": gt_ga,
                    "greedy_correct": gt_greedy,
                    "mmr_correct": gt_mmr,
                },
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

            if (q_idx + 1) % 10 == 0:
                logger.info(f"  === Progress: {q_idx+1}/{len(queries)} ===")
                if gt_total > 0:
                    logger.info(f"  Ground-truth accuracy so far: "
                                 f"GA={gt_results['ga']}/{gt_total} ({100*gt_results['ga']/gt_total:.1f}%), "
                                 f"Greedy={gt_results['greedy']}/{gt_total} ({100*gt_results['greedy']/gt_total:.1f}%), "
                                 f"MMR={gt_results['mmr']}/{gt_total} ({100*gt_results['mmr']/gt_total:.1f}%)")

    logger.info(f"\nSaved {len(queries)} pairs to {out_path}")
    if gt_total > 0:
        print(f"\n{'='*60}")
        print(f"GROUND-TRUTH ACCURACY (string containment)")
        print(f"  GA:     {gt_results['ga']}/{gt_total} ({100*gt_results['ga']/gt_total:.1f}%)")
        print(f"  Greedy: {gt_results['greedy']}/{gt_total} ({100*gt_results['greedy']/gt_total:.1f}%)")
        print(f"  MMR:    {gt_results['mmr']}/{gt_total} ({100*gt_results['mmr']/gt_total:.1f}%)")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
