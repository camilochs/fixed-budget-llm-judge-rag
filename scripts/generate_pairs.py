"""Generate answer pairs with CONFIG_V3b.

GA with hop-based sub-aspect coverage, continuous fitness, auto min_clusters.
Generator: GPT-5.4-mini. Judge: Opus agent (offline, semantic).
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
logger = logging.getLogger("generate-pairs-")

CONFIG_V3 = GAConfig(
    alpha=0.20, beta=0.15, gamma=0.00, delta=0.15,
    epsilon=0.50, sub_coverage_threshold=0.40,
    zeta=0.0,
    redundancy_threshold=0.75, min_clusters=-1,  # auto: one cluster per hop
    min_similarity=0.15, seed=42,
    population_size=20, elite_fraction=0.24,
    max_generations=50, early_stop_generations=15,
    two_phase=False,
)


def generate_answer_gpt(question: str, plan: EvidencePlan, chunks: list[Chunk]) -> str:
    context = "\n\n".join(
        f"[{i+1}] {chunks[idx].title}\n{chunks[idx].text}"
        for i, idx in enumerate(plan.chunk_indices)
    )
    client = openai.OpenAI()
    response = client.chat.completions.create(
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

Answer:"""
        }],
    )
    return response.choices[0].message.content


def main():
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

    questions = json.load(open("data/splits/final_questions.json"))
    logger.info(f"Loaded {len(questions)} final questions")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    judge_rng = random.Random(42)

    out_path = Path("results/pairs_for_judging.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w") as f_out:
        for q_idx, question in enumerate(questions):
            q_text = str(question) if isinstance(question, str) else question.get("question", str(question))
            logger.info(f"Q{q_idx+1}/{len(questions)}: {q_text[:80]}...")

            query_emb = model.encode(q_text)

            # Decompose into hops
            sub_aspects = decompose_query(q_text)
            sub_embs = embed_sub_aspects(sub_aspects, model)
            logger.info(f"  Hops ({len(sub_aspects)}): {sub_aspects}")

            # Top-100 candidates
            sims = np.array([
                float(np.dot(query_emb, c.embedding) /
                      (np.linalg.norm(query_emb) * np.linalg.norm(c.embedding) + 1e-8))
                for c in chunks
            ])
            top100 = np.argsort(-sims)[:100]
            cand_chunks = [copy(chunks[int(i)]) for i in top100]
            for j, c in enumerate(cand_chunks):
                c.index = j

            # Three plans
            plan_greedy = top_k_plan(query_emb, cand_chunks, budget=2000, budget_fill=True)
            plan_mmr = mmr_plan(query_emb, cand_chunks, budget=2000, lambda_param=0.5)
            plan_ga, fitness_hist = run_ga(
                cand_chunks, query_emb, CONFIG_V3, sub_embs, question=q_text,
            )

            logger.info(f"  GA: {len(plan_ga.chunk_indices)} chunks, {plan_ga.total_tokens} tok, "
                         f"fitness {fitness_hist[0]:.3f}->{fitness_hist[-1]:.3f} ({len(fitness_hist)} gen)")

            # Generate answers
            ans_greedy = generate_answer_gpt(q_text, plan_greedy, cand_chunks)
            ans_mmr = generate_answer_gpt(q_text, plan_mmr, cand_chunks)
            ans_ga = generate_answer_gpt(q_text, plan_ga, cand_chunks)

            # Blind randomization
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

            if (q_idx + 1) % 10 == 0:
                logger.info(f"  === Generated {q_idx+1}/{len(questions)} pairs ===")

    logger.info(f"\nSaved {len(questions)} pairs to {out_path}")


if __name__ == "__main__":
    main()
