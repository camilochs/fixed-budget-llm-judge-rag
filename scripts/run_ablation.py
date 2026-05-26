"""Run a GA ablation on corpus, reusing existing greedy answers.

Generates fresh GA[ablation] answers and pairs them with existing greedy
answers from results/arxiv_{area}_pairs.jsonl (greedy is deterministic
under fixed seed; no need to regenerate).

Ablations:
  random_fitness: GAConfig.random_fitness=True (fitness signal replaced by
                  uniform random; tests if evolution machinery alone helps)
  no_subaspect:   GAConfig.epsilon=0.0 (sub-aspect coverage component
                  disabled; tests if ε component is contributory)

Output: results/arxiv_{area}_ablation_{name}_pairs.jsonl
        with field 'ga_vs_greedy' = {answer_a, answer_b, mapping}
        and meta containing ablation-specific GA chunks/tokens

Usage:
    uv run python scripts/run_ablation.py csml --ablation random_fitness
    uv run python scripts/run_ablation.py matsci --ablation no_subaspect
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
log = logging.getLogger("run-ablation")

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


def make_ablation_config(ablation: str) -> GAConfig:
    if ablation == "random_fitness":
        return replace(CONFIG_V3, random_fitness=True)
    if ablation == "no_subaspect":
        return replace(CONFIG_V3, epsilon=0.0)
    raise ValueError(f"Unknown ablation: {ablation}")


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


def run(area_key: str, ablation: str):
    base = Path(__file__).parent.parent
    data = base / "data"
    results = base / "results"

    chunks_path = data / f"corpus_arxiv_{area_key}_chunks.jsonl"
    embs_path = data / f"embeddings_arxiv_{area_key}.npz"
    questions_path = data / f"questions_arxiv_{area_key}.json"
    main_pairs_path = results / f"arxiv_{area_key}_pairs.jsonl"
    out_path = results / f"arxiv_{area_key}_ablation_{ablation}_pairs.jsonl"

    for p in [chunks_path, embs_path, questions_path, main_pairs_path]:
        if not p.exists():
            log.error(f"Missing: {p}")
            return

    # Load existing main pairs to reuse greedy answers
    main_pairs_by_qidx = {}
    with open(main_pairs_path) as f:
        for line in f:
            entry = json.loads(line)
            main_pairs_by_qidx[entry["q_idx"]] = entry

    log.info(f"Reusing greedy answers from {len(main_pairs_by_qidx)} main pairs")
    log.info(f"Ablation: {ablation}")
    ga_config = make_ablation_config(ablation)

    log.info(f"Loading chunks: {chunks_path}")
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
    # Use a DIFFERENT seed for ablation A/B randomization to avoid mirroring main run
    judge_rng = random.Random(42 + hash(ablation) % 1000)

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

            sub_aspects = decompose_query(q_text)
            sub_embs = embed_sub_aspects(sub_aspects, model)

            plan_ga_abl, fitness_hist = run_ga(
                cand_chunks, query_emb, ga_config, sub_embs, question=q_text,
            )
            log.info(f"  GA[{ablation}]: {len(plan_ga_abl.chunk_indices)} chunks, "
                     f"{plan_ga_abl.total_tokens} tok, fitness "
                     f"{fitness_hist[0]:.3f}->{fitness_hist[-1]:.3f}")

            ans_ga_abl = generate_answer(q_text, plan_ga_abl, cand_chunks)

            # Reuse greedy answer from main run
            m_main = main["ga_vs_greedy"]["mapping"]
            if m_main["A"] == "greedy":
                ans_greedy = main["ga_vs_greedy"]["answer_a"]
            else:
                ans_greedy = main["ga_vs_greedy"]["answer_b"]

            # Randomize position for ablation pair
            coin = judge_rng.random() < 0.5
            if coin:
                a, b, mapping = ans_greedy, ans_ga_abl, {"A": "greedy", "B": "ga_ablation"}
            else:
                a, b, mapping = ans_ga_abl, ans_greedy, {"A": "ga_ablation", "B": "greedy"}

            entry = {
                "q_idx": q_rec["q_idx"],
                "combo_id": combo_id,
                "regime": regime,
                "ablation": ablation,
                "question": q_text,
                "sub_aspects": sub_aspects,
                "ga_vs_greedy": {"answer_a": a, "answer_b": b, "mapping": mapping},
                "meta": {
                    "ga_ablation_chunks": len(plan_ga_abl.chunk_indices),
                    "ga_ablation_tokens": plan_ga_abl.total_tokens,
                    "fitness_start": fitness_hist[0],
                    "fitness_end": fitness_hist[-1],
                    "generations": len(fitness_hist),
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
    p.add_argument("--ablation", required=True,
                   choices=["random_fitness", "no_subaspect"])
    args = p.parse_args()
    if args.area in ("csml", "both"):
        run("csml", args.ablation)
    if args.area in ("matsci", "both"):
        run("matsci", args.ablation)
