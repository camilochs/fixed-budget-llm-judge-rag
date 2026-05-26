"""Run GADMEC vs baselines on QASPER benchmark.

Design decisions (from agent review):
- Config  frozen (generalization test)
- 300 queries, random sample from answerable questions
- Retrieval from shared corpus (all papers pooled)
- Evaluation: LLM-as-judge pairwise + evidence retrieval precision
- Evidence precision: fraction of gold evidence paragraphs retrieved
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
import time

from gadmec.calibration import (
    Chunk, EvidencePlan, estimate_tokens,
    decompose_query, embed_sub_aspects,
)
from gadmec.comparison import top_k_plan, mmr_plan
from gadmec.ga import run_ga, GAConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("qasper")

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


def evidence_precision(plan: EvidencePlan, chunks: list[Chunk], gold_evidence: list[str], all_chunks_data: list[dict]) -> float:
    """Fraction of gold evidence paragraphs that overlap with retrieved chunks."""
    if not gold_evidence:
        return 0.0

    retrieved_texts = []
    for idx in plan.chunk_indices:
        retrieved_texts.append(chunks[idx].text.lower().strip())

    hits = 0
    for gold in gold_evidence:
        gold_lower = gold.lower().strip()
        if len(gold_lower) < 30:
            continue
        for rt in retrieved_texts:
            if gold_lower[:100] in rt or rt[:100] in gold_lower:
                hits += 1
                break

    return hits / len(gold_evidence) if gold_evidence else 0.0


def generate_answer(question: str, plan: EvidencePlan, chunks: list[Chunk], max_retries: int = 5) -> str:
    context = "\n\n".join(
        f"[{i+1}] {chunks[idx].title}\n{chunks[idx].text}"
        for i, idx in enumerate(plan.chunk_indices)
    )
    client = openai.OpenAI()
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-5.4-mini-2026-03-17",
                max_completion_tokens=300,
                temperature=0,
                seed=42,
                messages=[{
                    "role": "user",
                    "content": f"""Answer the question using ONLY the provided evidence from a scientific paper. Be specific and cite evidence chunk numbers. If evidence is insufficient, say so.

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
    logger.info("Loading corpus...")
    raw_chunks = []
    with open("data/corpus_qasper_chunks.jsonl") as f:
        for line in f:
            raw_chunks.append(json.loads(line))

    chunks = []
    for i, c in enumerate(raw_chunks):
        text = c.get("text", "")
        chunks.append(Chunk(
            index=i, text=text, title=c.get("title", ""),
            token_count=estimate_tokens(text),
        ))

    embeddings = np.load("data/embeddings_qasper.npz")["embeddings"]
    for i, c in enumerate(chunks):
        c.embedding = embeddings[i]
    logger.info(f"Loaded {len(chunks)} chunks")

    all_queries = json.load(open("data/queries_qasper.json"))
    rng = random.Random(42)
    queries = rng.sample(all_queries, min(N_QUERIES, len(all_queries)))
    logger.info(f"Selected {len(queries)} queries")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    judge_rng = random.Random(42)

    out_path = Path("results/qasper_pairs.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ev_precision = {"ga": [], "greedy": [], "mmr": []}

    already_done = 0
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                entry = json.loads(line)
                already_done = entry["q_idx"]
        logger.info(f"Resuming from query {already_done + 1} ({already_done} already done)")

    for i in range(already_done):
        judge_rng.random()
        judge_rng.random()

    with open(out_path, "a") as f_out:
        for q_idx, query_data in enumerate(queries):
            if q_idx < already_done:
                continue
            q_text = query_data["question"]
            gt_answer = query_data.get("answer", "")
            gold_evidence = query_data.get("evidence", [])
            paper_title = query_data.get("paper_title", "")
            logger.info(f"Q{q_idx+1}/{len(queries)}: {q_text[:80]}...")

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

            ep_ga = evidence_precision(plan_ga, cand_chunks, gold_evidence, raw_chunks)
            ep_greedy = evidence_precision(plan_greedy, cand_chunks, gold_evidence, raw_chunks)
            ep_mmr = evidence_precision(plan_mmr, cand_chunks, gold_evidence, raw_chunks)
            ev_precision["ga"].append(ep_ga)
            ev_precision["greedy"].append(ep_greedy)
            ev_precision["mmr"].append(ep_mmr)

            logger.info(f"  GA: {len(plan_ga.chunk_indices)} chunks, {plan_ga.total_tokens} tok, "
                         f"fitness {fitness_hist[0]:.3f}->{fitness_hist[-1]:.3f}, ev_prec={ep_ga:.2f}")
            logger.info(f"  Greedy: {len(plan_greedy.chunk_indices)} chunks, {plan_greedy.total_tokens} tok, ev_prec={ep_greedy:.2f}")
            logger.info(f"  MMR: {len(plan_mmr.chunk_indices)} chunks, {plan_mmr.total_tokens} tok, ev_prec={ep_mmr:.2f}")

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
                "q_idx": q_idx + 1,
                "question": q_text,
                "ground_truth": gt_answer,
                "paper_title": paper_title,
                "ga_vs_greedy": {"answer_a": a1, "answer_b": b1, "mapping": map1},
                "ga_vs_mmr": {"answer_a": a2, "answer_b": b2, "mapping": map2},
                "evidence_precision": {
                    "ga": ep_ga,
                    "greedy": ep_greedy,
                    "mmr": ep_mmr,
                    "n_gold": len(gold_evidence),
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
                n = len(ev_precision["ga"])
                logger.info(f"  === Progress: {q_idx+1}/{len(queries)} ===")
                logger.info(f"  Evidence precision (mean): "
                             f"GA={np.mean(ev_precision['ga']):.3f}, "
                             f"Greedy={np.mean(ev_precision['greedy']):.3f}, "
                             f"MMR={np.mean(ev_precision['mmr']):.3f}")

    n = len(ev_precision["ga"])
    if n > 0:
        print(f"\n{'='*60}")
        print(f"EVIDENCE RETRIEVAL PRECISION ({n} queries)")
        print(f"  GA:     {np.mean(ev_precision['ga']):.3f}")
        print(f"  Greedy: {np.mean(ev_precision['greedy']):.3f}")
        print(f"  MMR:    {np.mean(ev_precision['mmr']):.3f}")
        print(f"{'='*60}")

    logger.info(f"\nSaved {len(queries)} pairs to {out_path}")


if __name__ == "__main__":
    main()
