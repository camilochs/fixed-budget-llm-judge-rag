"""End-to-end comparison: GA plans vs top-k plans.

Dual validation: LLM-as-judge + human expert review.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
from copy import copy
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import numpy as np
from scipy.stats import binomtest
from sentence_transformers import SentenceTransformer

from gadmec.calibration import Chunk, EvidencePlan, estimate_tokens, decompose_query, embed_sub_aspects, precompute_bm25, _tokenize
import math
from collections import Counter
from gadmec.ga import run_ga, GAConfig

logger = logging.getLogger("gadmec")

EMBEDDINGS_CACHE = Path("data/embeddings_10k.npz")


def load_or_compute_embeddings(
    chunks: list[Chunk],
    model_name: str = "all-MiniLM-L6-v2",
) -> np.ndarray:
    """Load cached embeddings or compute and save."""
    if EMBEDDINGS_CACHE.exists():
        logger.info(f"Loading cached embeddings from {EMBEDDINGS_CACHE}")
        data = np.load(EMBEDDINGS_CACHE)
        if len(data["embeddings"]) == len(chunks):
            return data["embeddings"]
        logger.info("Cache size mismatch, recomputing...")

    logger.info("Computing embeddings...")
    model = SentenceTransformer(model_name)
    texts = [c.text for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)

    EMBEDDINGS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(EMBEDDINGS_CACHE, embeddings=embeddings)
    logger.info(f"Embeddings cached to {EMBEDDINGS_CACHE}")
    return embeddings


def top_k_plan(
    query_embedding: np.ndarray,
    chunks: list[Chunk],
    k: int = 10,
    budget: int = 2000,
    budget_fill: bool = False,
) -> EvidencePlan:
    """Top-k plan: select most similar chunks.

    Args:
        budget_fill: if True, ignore k limit and greedily fill the budget
                     by similarity (fair baseline for GA comparison).
    """
    similarities = np.array([
        np.dot(query_embedding, c.embedding) /
        (np.linalg.norm(query_embedding) * np.linalg.norm(c.embedding) + 1e-8)
        for c in chunks
    ])
    ranking = np.argsort(-similarities)

    limit = len(ranking) if budget_fill else k
    selected = []
    total_tokens = 0
    for idx in ranking[:limit]:
        chunk = chunks[int(idx)]
        if total_tokens + chunk.token_count <= budget:
            selected.append(int(idx))
            total_tokens += chunk.token_count
    return EvidencePlan(chunk_indices=selected, total_tokens=total_tokens)


def mmr_plan(
    query_embedding: np.ndarray,
    chunks: list[Chunk],
    budget: int = 2000,
    lambda_param: float = 0.5,
) -> EvidencePlan:
    """MMR (Maximal Marginal Relevance) evidence plan.

    Greedily selects chunks that balance relevance and diversity:
        score = lambda * sim(chunk, query) - (1-lambda) * max_sim(chunk, selected)

    lambda=1.0 = pure similarity (same as top-k).
    lambda=0.0 = pure diversity.
    lambda=0.5 = standard MMR balance.
    """
    query_sims = np.array([
        np.dot(query_embedding, c.embedding) /
        (np.linalg.norm(query_embedding) * np.linalg.norm(c.embedding) + 1e-8)
        for c in chunks
    ])

    selected_indices = []
    selected_embeddings = []
    total_tokens = 0
    remaining = set(range(len(chunks)))

    while remaining:
        best_idx = None
        best_score = -np.inf

        for i in remaining:
            if total_tokens + chunks[i].token_count > budget:
                continue

            rel = query_sims[i]
            if selected_embeddings:
                chunk_norm = chunks[i].embedding / (np.linalg.norm(chunks[i].embedding) + 1e-8)
                sel_arr = np.array(selected_embeddings)
                sel_norms = sel_arr / (np.linalg.norm(sel_arr, axis=1, keepdims=True) + 1e-8)
                max_red = float(np.max(sel_norms @ chunk_norm))
            else:
                max_red = 0.0

            score = lambda_param * rel - (1 - lambda_param) * max_red
            if score > best_score:
                best_score = score
                best_idx = i

        if best_idx is None:
            break

        selected_indices.append(best_idx)
        selected_embeddings.append(chunks[best_idx].embedding)
        total_tokens += chunks[best_idx].token_count
        remaining.remove(best_idx)

    return EvidencePlan(chunk_indices=selected_indices, total_tokens=total_tokens)


def bm25_plan(
    query: str,
    chunks: list[Chunk],
    budget: int = 2000,
    bm25_data: dict | None = None,
) -> EvidencePlan:
    """BM25 retrieval baseline plan.

    Ranks chunks by BM25 score against the query, then budget-fills.
    NO embedding similarity, NO GA optimization — pure lexical retrieval.

    Args:
        query: the question string
        chunks: candidate chunks (typically the top-100 retrieval pool, to
                keep parity with greedy/MMR which operate on the same pool)
        budget: token budget (default 2000, same as greedy/MMR for parity)
        bm25_data: optionally pre-computed; if None, computed from chunks

    Returns:
        EvidencePlan with chunks ranked by BM25 score until budget is filled.
    """
    if bm25_data is None:
        bm25_data = precompute_bm25(chunks)

    query_terms = _tokenize(query)
    if not query_terms:
        return EvidencePlan(chunk_indices=[], total_tokens=0)

    df = bm25_data["df"]
    dl = bm25_data["dl"]
    avgdl = bm25_data["avgdl"]
    n_docs = bm25_data["n_docs"]
    k1 = bm25_data["k1"]
    b = bm25_data["b"]
    chunk_tokens = bm25_data["chunk_tokens"]

    # Score every chunk against the query
    scores = np.zeros(len(chunks))
    for ci, tokens in enumerate(chunk_tokens):
        tf_counter = Counter(tokens)
        doc_len = dl[ci]
        for term in query_terms:
            if term not in df:
                continue
            tf = tf_counter.get(term, 0)
            if tf == 0:
                continue
            idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            tf_norm = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * doc_len / avgdl))
            scores[ci] += idf * tf_norm

    ranking = np.argsort(-scores)
    selected = []
    total_tokens = 0
    for idx in ranking:
        chunk = chunks[int(idx)]
        if total_tokens + chunk.token_count <= budget:
            selected.append(int(idx))
            total_tokens += chunk.token_count
    return EvidencePlan(chunk_indices=selected, total_tokens=total_tokens)


def random_plan(
    chunks: list[Chunk],
    budget: int = 2000,
    seed: int = 42,
) -> EvidencePlan:
    """Random budget-fill baseline. Lower bound on performance."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(chunks))
    selected = []
    total_tokens = 0
    for idx in order:
        if total_tokens + chunks[int(idx)].token_count <= budget:
            selected.append(int(idx))
            total_tokens += chunks[int(idx)].token_count
    return EvidencePlan(chunk_indices=selected, total_tokens=total_tokens)


def generate_answer(question: str, plan: EvidencePlan, chunks: list[Chunk]) -> str:
    """Generate answer using the evidence plan."""
    import openai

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


def judge_comparison(question: str, answer_a: str, answer_b: str) -> tuple[str, str]:
    """Blind comparison: which answer is better?

    Returns (verdict, reasoning) where verdict is 'A', 'B', or 'TIE'.

    NOTE: This function is NOT used for the definitive evaluation.
    The definitive results (original_semantic_with_ties_judgments.jsonl)
    were produced by Opus 4.6 agent in-conversation using holistic
    semantic evaluation. See judge_prompt.py for the documented prompt.
    """
    from gadmec.judge_prompt import GADMEC_JUDGE_PROMPT
    import anthropic

    client = anthropic.Anthropic()
    clean_a = answer_a.encode("utf-8", errors="replace").decode("utf-8")
    clean_b = answer_b.encode("utf-8", errors="replace").decode("utf-8")

    prompt = GADMEC_JUDGE_PROMPT.format(
        question=question, answer_a=clean_a, answer_b=clean_b
    )

    response = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    full_response = response.content[0].text.strip()

    # Parse verdict from last line
    lines = full_response.strip().split("\n")
    last_line = lines[-1].upper()
    if "WINNER: A" in last_line:
        verdict = "A"
    elif "WINNER: B" in last_line:
        verdict = "B"
    else:
        verdict = "TIE"

    reasoning = "\n".join(lines[:-1]).strip()
    return verdict, reasoning


def format_plan_for_review(plan: EvidencePlan, chunks: list[Chunk]) -> str:
    """Format a plan for human review."""
    lines = []
    for i, idx in enumerate(plan.chunk_indices):
        c = chunks[idx]
        lines.append(f"  [{i+1}] {c.title}")
        lines.append(f"      {c.text[:150]}...")
    return "\n".join(lines)


def run_comparison(
    corpus_path: Path = Path("data/corpus_10k.jsonl"),
    questions_path: Path | None = None,
    n_questions: int = 20,
    output_path: Path = Path("results/comparison_v2.json"),
    human_review_path: Path = Path("results/human_review.md"),
    ga_config: GAConfig | None = None,
    embeddings_path: Path | None = None,
) -> dict:
    """Run end-to-end comparison: GA vs top-k.

    Produces:
    1. JSON with full data for analysis
    2. Markdown file for human expert review
    """
    # Load corpus
    abstracts = []
    with open(corpus_path) as f:
        for line in f:
            abstracts.append(json.loads(line))
    logger.info(f"Loaded {len(abstracts)} abstracts")

    # Create chunks
    chunks = []
    for i, abstract in enumerate(abstracts):
        text = abstract.get("abstract") or abstract.get("text", "")
        chunks.append(Chunk(
            index=i, text=text, title=abstract.get("title", ""),
            token_count=estimate_tokens(text),
        ))

    # Load or compute embeddings
    if embeddings_path and embeddings_path.exists():
        logger.info(f"Loading embeddings from {embeddings_path}")
        embeddings = np.load(embeddings_path)["embeddings"]
    else:
        embeddings = load_or_compute_embeddings(chunks)
    for i, chunk in enumerate(chunks):
        chunk.embedding = embeddings[i]

    # Encode queries
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Load questions from file or use defaults
    if questions_path and questions_path.exists():
        with open(questions_path) as f:
            questions = json.load(f)
        logger.info(f"Loaded {len(questions)} questions from {questions_path}")
    else:
        questions = [
            "What methods are used for neural architecture search?",
            "How do genetic algorithms apply to optimization problems?",
            "What is transfer learning and how is it used?",
            "What benchmarks are used to evaluate language models?",
            "How does reinforcement learning work for recommendation systems?",
            "What are the main challenges in natural language processing?",
            "How is deep learning applied to computer vision?",
            "What optimization techniques are used for hyperparameter tuning?",
            "How do transformer models process sequential data?",
            "What is the role of attention mechanisms in neural networks?",
            "How are graph neural networks used for structured data?",
            "What methods exist for few-shot learning?",
            "How is data augmentation used in machine learning?",
            "What are the main approaches to anomaly detection?",
            "How do ensemble methods improve model performance?",
            "What is the difference between supervised and unsupervised learning?",
            "How are convolutional neural networks designed for image tasks?",
            "What role does regularization play in preventing overfitting?",
            "How is feature selection performed in high-dimensional data?",
            "What are the applications of clustering in data science?",
        ]
    questions = questions[:n_questions]

    # Run comparisons
    results = []
    ga_wins = 0
    topk_wins = 0
    ties = 0
    judge_rng = random.Random(42)  # Seeded for reproducibility

    # BLOCKER 1: Human review markdown
    human_review_lines = [
        "# Evo-RAG: Human Expert Review",
        "",
        "For each question, compare Plan A vs Plan B (blinded).",
        "Rate: **A** (better), **B** (better), or **TIE**.",
        "Add notes on WHY one is better.",
        "",
        "---",
        "",
    ]

    for q_idx, question in enumerate(questions):
        logger.info(f"Question {q_idx+1}/{len(questions)}: {question}")

        query_emb = model.encode(question)

        # Stage 1: Pre-filter top-100 by similarity (as per the plan)
        similarities = np.array([
            np.dot(query_emb, c.embedding) /
            (np.linalg.norm(query_emb) * np.linalg.norm(c.embedding) + 1e-8)
            for c in chunks
        ])
        top100_indices = np.argsort(-similarities)[:100]
        # Copy chunks to avoid mutating shared state
        candidate_chunks = [copy(chunks[int(i)]) for i in top100_indices]
        for j, c in enumerate(candidate_chunks):
            c.index = j

        # Plan A: greedy budget-fill baseline (fills 2000 tokens by similarity)
        plan_topk = top_k_plan(query_emb, candidate_chunks, budget=2000, budget_fill=True)
        logger.info(f"  Baseline: {len(plan_topk.chunk_indices)} chunks, {plan_topk.total_tokens} tokens")

        # Decompose query into sub-aspects if epsilon > 0
        sub_embs = None
        if ga_config is not None and ga_config.epsilon > 0:
            sub_aspects = decompose_query(question)
            sub_embs = embed_sub_aspects(sub_aspects, model)
            logger.info(f"  Sub-aspects ({len(sub_aspects)}): {sub_aspects}")

        # Pre-compute BM25 for candidate chunks if zeta > 0
        bm25_data = None
        if ga_config is not None and ga_config.zeta > 0:
            bm25_data = precompute_bm25(candidate_chunks)

        # Plan B: GA-optimized over candidates (NOT full corpus)
        plan_ga, fitness_history = run_ga(
            candidate_chunks, query_emb, ga_config, sub_embs,
            question=question, bm25_data=bm25_data,
        )
        logger.info(f"  GA: {len(plan_ga.chunk_indices)} chunks, {plan_ga.total_tokens} tokens, "
                     f"fitness {fitness_history[0]:.3f} → {fitness_history[-1]:.3f}")

        # Generate answers (BLOCKER 1: save full responses)
        answer_topk = generate_answer(question, plan_topk, candidate_chunks)
        answer_ga = generate_answer(question, plan_ga, candidate_chunks)

        # Randomize order for blind comparison (seeded)
        coin = judge_rng.random() < 0.5
        if coin:
            label_a, label_b = "topk", "ga"
            ans_a, ans_b = answer_topk, answer_ga
            plan_a, plan_b = plan_topk, plan_ga
            chunks_a, chunks_b = candidate_chunks, candidate_chunks
        else:
            label_a, label_b = "ga", "topk"
            ans_a, ans_b = answer_ga, answer_topk
            plan_a, plan_b = plan_ga, plan_topk
            chunks_a, chunks_b = candidate_chunks, candidate_chunks

        # LLM judge
        verdict_raw, judge_reasoning = judge_comparison(question, ans_a, ans_b)

        # Map verdict back to method
        if verdict_raw == "A":
            winner = label_a
        elif verdict_raw == "B":
            winner = label_b
        else:
            winner = "tie"

        if winner == "ga":
            ga_wins += 1
        elif winner == "topk":
            topk_wins += 1
        else:
            ties += 1

        # BLOCKER 1: Save everything
        result_entry = {
            "question_id": q_idx + 1,
            "question": question,
            "winner_llm": winner,
            "judge_reasoning": judge_reasoning,
            "presentation_order": f"A={label_a}, B={label_b}",
            "topk": {
                "chunks": len(plan_topk.chunk_indices),
                "tokens": plan_topk.total_tokens,
                "chunk_indices": plan_topk.chunk_indices,
                "chunk_titles": [candidate_chunks[i].title for i in plan_topk.chunk_indices],
                "answer": answer_topk,
            },
            "ga": {
                "chunks": len(plan_ga.chunk_indices),
                "tokens": plan_ga.total_tokens,
                "chunk_indices": plan_ga.chunk_indices,
                "chunk_titles": [candidate_chunks[i].title for i in plan_ga.chunk_indices],
                "answer": answer_ga,
                "fitness_start": fitness_history[0],
                "fitness_end": fitness_history[-1],
                "generations": len(fitness_history),
            },
            "winner_human": None,  # To be filled by human reviewer
            "human_notes": None,
        }
        results.append(result_entry)

        # BLOCKER 1: Human review format (blinded)
        human_review_lines.extend([
            f"## Question {q_idx+1}",
            "",
            f"**{question}**",
            "",
            f"### Answer A ({len(plan_a.chunk_indices)} chunks, {plan_a.total_tokens} tokens)",
            "",
            f"Evidence used:",
            format_plan_for_review(plan_a, candidate_chunks),
            "",
            f"**Response:**",
            f"> {ans_a}",
            "",
            f"### Answer B ({len(plan_b.chunk_indices)} chunks, {plan_b.total_tokens} tokens)",
            "",
            f"Evidence used:",
            format_plan_for_review(plan_b, candidate_chunks),
            "",
            f"**Response:**",
            f"> {ans_b}",
            "",
            f"**LLM Judge:** {verdict_raw} | Reasoning: {judge_reasoning}",
            "",
            f"**Your verdict:** [ ] A  [ ] B  [ ] TIE",
            f"**Notes:** _____________",
            "",
            "---",
            "",
        ])

        logger.info(f"  LLM Judge: {winner} | Reasoning: {judge_reasoning[:80]}...")
        logger.info(f"  Running: GA {ga_wins} — Top-k {topk_wins} — Ties {ties}")

        # Progress summary every 10 questions
        if (q_idx + 1) % 10 == 0:
            n_dec = ga_wins + topk_wins
            wr = ga_wins / n_dec if n_dec > 0 else 0
            logger.info(f"  === PROGRESS {q_idx+1}/{len(questions)}: "
                        f"GA {ga_wins} — Top-k {topk_wins} — Ties {ties} "
                        f"| Win rate: {wr:.0%} ===")

    # Statistical test
    n_decided = ga_wins + topk_wins
    if n_decided > 0:
        binom = binomtest(ga_wins, n_decided, p=0.5, alternative="greater")
        p_value = binom.pvalue
        win_rate = ga_wins / n_decided
    else:
        p_value = 1.0
        win_rate = 0.0

    # Decision
    if win_rate > 0.65 and p_value < 0.05:
        decision = "GO"
        reason = f"GA wins {ga_wins}/{n_decided} ({win_rate:.0%}), p={p_value:.4f}."
    elif win_rate > 0.50:
        decision = "CAUTIOUS_GO"
        reason = f"GA wins {ga_wins}/{n_decided} ({win_rate:.0%}), p={p_value:.4f}. Positive trend."
    else:
        decision = "NO_GO"
        reason = f"GA wins {ga_wins}/{n_decided} ({win_rate:.0%}), p={p_value:.4f}. GA does not beat top-k."

    import dataclasses
    import datetime
    config_dict = dataclasses.asdict(ga_config) if ga_config else dataclasses.asdict(GAConfig())

    summary = {
        "experiment_config": {
            "ga_config": config_dict,
            "corpus_path": str(corpus_path),
            "questions_path": str(questions_path) if questions_path else None,
            "n_questions": len(questions),
            "judge_seed": 42,
            "baseline": "budget_fill",
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        },
        "ga_wins": ga_wins,
        "topk_wins": topk_wins,
        "ties": ties,
        "total": len(questions),
        "win_rate": win_rate,
        "p_value": p_value,
        "decision": decision,
        "reason": reason,
        "results": results,
    }

    # Save JSON
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Save human review markdown
    human_review_path.parent.mkdir(parents=True, exist_ok=True)
    with open(human_review_path, "w") as f:
        f.write("\n".join(human_review_lines))

    logger.info(f"\n{'='*60}")
    logger.info(f"COMPARISON RESULT: {decision}")
    logger.info(f"GA wins: {ga_wins} | Top-k wins: {topk_wins} | Ties: {ties}")
    logger.info(f"Win rate: {win_rate:.0%} | p-value: {p_value:.4f}")
    logger.info(f"Results saved to: {output_path}")
    logger.info(f"Human review saved to: {human_review_path}")
    logger.info(f"{'='*60}")

    return summary


def load_tuned_config(tuning_path: Path = Path("results/tuning_arxiv_budgetfill.json")) -> GAConfig:
    """Load best GA config from Optuna tuning results.

    Normalizes weights (tuning stores pre-normalization values).
    Loads ALL params including decoder constraints.
    """
    with open(tuning_path) as f:
        data = json.load(f)
    p = data["best_params"]
    # Normalize base weights (alpha+beta+gamma+delta), epsilon/zeta are additive bonuses
    total = p["alpha"] + p["beta"] + p["gamma"] + p["delta"]
    if total == 0:
        total = 1.0
    return GAConfig(
        population_size=p["population_size"],
        elite_fraction=p["elite_fraction"],
        mutant_fraction=p["mutant_fraction"],
        elite_inherit_prob=p["elite_inherit_prob"],
        min_similarity=p["min_similarity"],
        alpha=p["alpha"] / total,
        beta=p["beta"] / total,
        gamma=p["gamma"] / total,
        delta=p["delta"] / total,
        epsilon=p.get("epsilon", 0.0),  # additive bonus, not normalized
        sub_coverage_threshold=p.get("sub_coverage_threshold", 0.4),
        redundancy_threshold=p.get("redundancy_threshold", 0.0),
        min_clusters=p.get("min_clusters", 0),
        zeta=p.get("zeta", 0.0),  # additive bonus, not normalized
    )


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")

    # Usage: python -m gadmec.comparison [--defaults] [questions_file] [n_questions]
    # By default uses tuned config from results/tuning.json
    use_defaults = "--defaults" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--defaults"]

    questions_file = Path(args[0]) if len(args) > 0 else Path("data/questions_200.json")
    n_q = int(args[1]) if len(args) > 1 else 200

    if use_defaults:
        config = GAConfig()
        tag = "defaults"
    else:
        config = load_tuned_config()
        tag = "tuned"

    logger.info(f"=" * 60)
    logger.info(f"EVO-RAG COMPARISON: {n_q} questions, config={tag}")
    logger.info(f"Config: α={config.alpha:.3f} β={config.beta:.3f} "
                f"γ={config.gamma:.3f} δ={config.delta:.3f} pop={config.population_size}")
    logger.info(f"Questions: {questions_file}")
    logger.info(f"=" * 60)

    result = run_comparison(
        questions_path=questions_file,
        n_questions=n_q,
        output_path=Path(f"results/comparison_200_{tag}.json"),
        human_review_path=Path(f"results/human_review_200_{tag}.md"),
        ga_config=config,
    )
    print(f"\n{'=' * 60}")
    print(f"FINAL RESULT ({tag}, {n_q} questions)")
    print(f"GA {result['ga_wins']} — Top-k {result['topk_wins']} — Ties {result['ties']}")
    print(f"Win rate: {result['win_rate']:.0%} | p-value: {result['p_value']:.4f}")
    print(f"Decision: {result['decision']}")
    print(f"{'=' * 60}")
