"""Parameter tuning with Optuna for evo-RAG.

Split B: 20 tuning / 30 test / 100 final evaluation.
Questions loaded from data/questions_150.json.
"""

from __future__ import annotations

import json
import logging
import random
from copy import copy
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import numpy as np
import optuna
from sentence_transformers import SentenceTransformer

from gadmec.calibration import Chunk, estimate_tokens
from gadmec.comparison import (
    top_k_plan, generate_answer, judge_comparison, load_or_compute_embeddings,
)
from gadmec.ga import run_ga, GAConfig

logger = logging.getLogger("gadmec")


def load_questions(path: Path = Path("data/questions_150.json")) -> list[str]:
    """Load questions from JSON file."""
    with open(path) as f:
        return json.load(f)


# Split: 50 tuning / 50 test / 100 final
TUNING_SLICE = slice(0, 50)
TEST_SLICE = slice(50, 100)
FINAL_SLICE = slice(100, 200)


def evaluate_config(
    config: GAConfig,
    questions: list[str],
    chunks: list[Chunk],
    model: SentenceTransformer,
    seed: int = 42,
) -> float:
    """Evaluate a GA config on a set of questions. Returns win rate."""
    judge_rng = random.Random(seed)
    ga_wins = 0
    topk_wins = 0

    for question in questions:
        query_emb = model.encode(question)

        # Pre-filter top-100
        similarities = np.array([
            np.dot(query_emb, c.embedding) /
            (np.linalg.norm(query_emb) * np.linalg.norm(c.embedding) + 1e-8)
            for c in chunks
        ])
        top100_indices = np.argsort(-similarities)[:100]
        # Copy chunks to avoid mutating shared state
        candidates = [copy(chunks[int(i)]) for i in top100_indices]
        for j, c in enumerate(candidates):
            c.index = j

        # Baseline: greedy budget-fill (same as evaluation)
        plan_topk = top_k_plan(query_emb, candidates, budget=2000, budget_fill=True)

        # GA plan with this config
        plan_ga, _ = run_ga(candidates, query_emb, config, question=question)

        # Generate answers
        answer_topk = generate_answer(question, plan_topk, candidates)
        answer_ga = generate_answer(question, plan_ga, candidates)

        # Judge (seeded randomized order)
        if judge_rng.random() < 0.5:
            verdict, _ = judge_comparison(question, answer_topk, answer_ga)
            winner = "topk" if verdict == "A" else ("ga" if verdict == "B" else "tie")
        else:
            verdict, _ = judge_comparison(question, answer_ga, answer_topk)
            winner = "ga" if verdict == "A" else ("topk" if verdict == "B" else "tie")

        if winner == "ga":
            ga_wins += 1
        elif winner == "topk":
            topk_wins += 1

    total_decided = ga_wins + topk_wins
    if total_decided == 0:
        return 0.5
    return ga_wins / total_decided


def objective(trial: optuna.Trial) -> float:
    """Optuna objective: maximize GA win rate on tuning set."""
    # Fitness weights
    alpha = trial.suggest_float("alpha", 0.30, 0.70)
    beta = trial.suggest_float("beta", 0.05, 0.35)
    gamma = trial.suggest_float("gamma", 0.0, 0.15)
    delta = trial.suggest_float("delta", 0.05, 0.35)

    # Normalize weights to sum to 1
    total = alpha + beta + gamma + delta
    alpha /= total
    beta /= total
    gamma /= total
    delta /= total

    config = GAConfig(
        population_size=trial.suggest_categorical("population_size", [15, 20, 30]),
        elite_fraction=trial.suggest_float("elite_fraction", 0.15, 0.35),
        mutant_fraction=trial.suggest_float("mutant_fraction", 0.05, 0.20),
        elite_inherit_prob=trial.suggest_float("elite_inherit_prob", 0.55, 0.85),
        min_similarity=trial.suggest_float("min_similarity", 0.05, 0.20),
        alpha=alpha, beta=beta, gamma=gamma, delta=delta,
        # Decoder diversity params
        redundancy_threshold=trial.suggest_float("redundancy_threshold", 0.70, 0.95),
        min_clusters=trial.suggest_int("min_clusters", 2, 5),
    )

    tuning_questions = _all_questions[TUNING_SLICE]
    win_rate = evaluate_config(config, tuning_questions, _chunks, _model)

    logger.info(
        f"Trial {trial.number}: win_rate={win_rate:.2f} "
        f"α={config.alpha:.2f} β={config.beta:.2f} γ={config.gamma:.2f} δ={config.delta:.2f} "
        f"pop={config.population_size} redund={config.redundancy_threshold:.2f} "
        f"clusters={config.min_clusters}"
    )
    return win_rate


# Module-level refs for Optuna objective
_chunks: list[Chunk] = []
_model: SentenceTransformer | None = None
_all_questions: list[str] = []


def run_tuning(
    corpus_path: Path = Path("data/corpus_arxiv_chunks.jsonl"),
    embeddings_path: Path = Path("data/embeddings_arxiv.npz"),
    questions_path: Path = Path("data/questions_multihop_200.json"),
    n_trials: int = 30,
    output_path: Path = Path("results/tuning_arxiv_budgetfill.json"),
) -> dict:
    """Run Optuna tuning: 50 tuning / 50 test / 100 final on ArXiv multi-hop."""
    global _chunks, _model, _all_questions

    # Load questions
    _all_questions = load_questions(questions_path)
    tuning_questions = _all_questions[TUNING_SLICE]
    test_questions = _all_questions[TEST_SLICE]
    logger.info(f"Questions: {len(tuning_questions)} tuning, {len(test_questions)} test, "
                f"{len(_all_questions[FINAL_SLICE])} final")

    # Load corpus
    abstracts = []
    with open(corpus_path) as f:
        for line in f:
            abstracts.append(json.loads(line))
    logger.info(f"Loaded {len(abstracts)} abstracts")

    # Create chunks + load embeddings
    _chunks = []
    for i, abstract in enumerate(abstracts):
        text = abstract.get("abstract") or abstract.get("text", "")
        _chunks.append(Chunk(
            index=i, text=text, title=abstract.get("title", ""),
            token_count=estimate_tokens(text),
        ))

    embeddings = np.load(embeddings_path)["embeddings"]
    for i, chunk in enumerate(_chunks):
        chunk.embedding = embeddings[i]

    _model = SentenceTransformer("all-MiniLM-L6-v2")

    # Run Optuna
    logger.info(f"Starting Optuna tuning: {n_trials} trials on {len(tuning_questions)} questions")
    study = optuna.create_study(direction="maximize", study_name="gadmec-tuning")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_trial
    logger.info(f"\nBest trial: {best.number}")
    logger.info(f"  Win rate (tuning): {best.value:.2f}")
    logger.info(f"  Params: {best.params}")

    # Evaluate best config on held-out test set (30 questions)
    logger.info(f"\nEvaluating best config on test set ({len(test_questions)} questions)...")
    # Reconstruct best config with normalized weights
    alpha = best.params["alpha"]
    beta = best.params["beta"]
    gamma = best.params["gamma"]
    delta = best.params["delta"]
    total = alpha + beta + gamma + delta

    best_config = GAConfig(
        population_size=best.params["population_size"],
        elite_fraction=best.params["elite_fraction"],
        mutant_fraction=best.params["mutant_fraction"],
        elite_inherit_prob=best.params["elite_inherit_prob"],
        min_similarity=best.params["min_similarity"],
        alpha=alpha/total, beta=beta/total, gamma=gamma/total, delta=delta/total,
        redundancy_threshold=best.params["redundancy_threshold"],
        min_clusters=best.params["min_clusters"],
    )

    test_win_rate = evaluate_config(best_config, test_questions, _chunks, _model)

    # Also evaluate manual config (α=0.50, β=0.20) on test set for comparison
    logger.info("\nEvaluating manual config on test set for comparison...")
    manual_config = GAConfig(
        alpha=0.50, beta=0.20, gamma=0.10, delta=0.20,
        redundancy_threshold=0.80, min_clusters=3,
        population_size=20, elite_fraction=0.24,
    )
    manual_win_rate = evaluate_config(manual_config, test_questions, _chunks, _model)

    logger.info(f"\n{'='*60}")
    logger.info(f"TUNING RESULT (Split: 50/50/100, ArXiv multi-hop)")
    logger.info(f"Best tuning win rate: {best.value:.0%}")
    logger.info(f"Test set win rate (tuned): {test_win_rate:.0%}")
    logger.info(f"Test set win rate (manual): {manual_win_rate:.0%}")
    logger.info(f"Best params: {best.params}")
    logger.info(f"{'='*60}")

    result = {
        "best_trial": best.number,
        "tuning_win_rate": best.value,
        "test_win_rate_tuned": test_win_rate,
        "test_win_rate_manual": manual_win_rate,
        "best_params": best.params,
        "n_trials": n_trials,
        "split": {"tuning": 50, "test": 50, "final": 100},
        "corpus": "arxiv_chunks",
        "questions": "multihop_200",
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    result = run_tuning(n_trials=30)
    print(f"\nTuning win rate: {result['tuning_win_rate']:.0%}")
    print(f"Test win rate (tuned): {result['test_win_rate_tuned']:.0%}")
    print(f"Test win rate (manual): {result['test_win_rate_manual']:.0%}")
