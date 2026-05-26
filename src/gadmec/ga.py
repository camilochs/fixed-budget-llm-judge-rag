"""Simple GA (BRKGA-style) for evidence plan optimization."""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from gadmec.calibration import Chunk, EvidencePlan, surrogate_fitness, concept_coverage_fitness, extract_concepts, bm25_score_plan


@dataclass
class GAConfig:
    population_size: int = 30
    elite_fraction: float = 0.20
    mutant_fraction: float = 0.15
    elite_inherit_prob: float = 0.70
    max_generations: int = 50
    early_stop_generations: int = 15
    token_budget: int = 2000
    seed: int = 42
    # Fitness weights
    alpha: float = 0.65   # coverage (embedding sim)
    beta: float = 0.10    # diversity (embedding)
    gamma: float = 0.10   # cost
    delta: float = 0.15   # coherence (embedding)
    epsilon: float = 0.0  # sub-aspect coverage (0 = disabled)
    sub_coverage_threshold: float = 0.3
    zeta: float = 0.0    # BM25 lexical score (0 = disabled)
    # Concept-based fitness (alternative to embedding-based)
    use_concept_fitness: bool = False  # if True, use concept coverage instead of embedding sim
    concept_weight: float = 0.6       # weight for concept coverage in blended fitness
    # Decoder
    min_similarity: float = 0.15
    redundancy_threshold: float = 0.0   # 0 = disabled, e.g. 0.85
    min_clusters: int = 0               # 0 = disabled, e.g. 3
    # Hybrid fitness
    hybrid_llm: bool = False            # if True, re-evaluate top elites with LLM
    hybrid_top_n: int = 3               # how many elites to re-evaluate per generation
    # Decoder mode
    two_phase: bool = False             # if True, use two-phase decoder (seeds + fill)
    # Ablation
    random_fitness: bool = False        # if True, fitness = random (tests if evolution matters)


def decode(
    keys: np.ndarray,
    chunks: list[Chunk],
    budget: int,
    query_embedding: np.ndarray | None = None,
    min_similarity: float = 0.15,
    redundancy_threshold: float = 0.0,
    cluster_labels: np.ndarray | None = None,
    min_clusters: int = 0,
    two_phase: bool = False,
) -> EvidencePlan:
    """Decode random keys into an evidence plan (BRKGA decoder).

    Args:
        redundancy_threshold: if > 0, reject chunk if max cosine sim to
            already-selected chunks exceeds this value (e.g. 0.85).
        cluster_labels: array of cluster IDs per chunk (from k-means).
        min_clusters: minimum number of distinct clusters required in the plan.
        two_phase: if True, use two-phase decoder:
            Phase 1: select best seed per cluster (diversity first).
            Phase 2: fill remaining budget from full pool (quality).
    """
    if two_phase and cluster_labels is not None and min_clusters > 0:
        return _decode_two_phase(
            keys, chunks, budget, query_embedding,
            min_similarity, redundancy_threshold,
            cluster_labels, min_clusters,
        )

    order = np.argsort(-keys)  # descending: highest key = highest priority
    selected = []
    selected_embeddings = []
    total_tokens = 0
    clusters_covered = set()

    for idx in order:
        chunk = chunks[int(idx)]
        # Reject chunks with low relevance to query
        if query_embedding is not None and chunk.embedding is not None:
            sim = float(np.dot(query_embedding, chunk.embedding) /
                        (np.linalg.norm(query_embedding) * np.linalg.norm(chunk.embedding) + 1e-8))
            if sim < min_similarity:
                continue

        # Redundancy check: skip if too similar to already-selected chunks
        if redundancy_threshold > 0 and selected_embeddings and chunk.embedding is not None:
            chunk_norm = chunk.embedding / (np.linalg.norm(chunk.embedding) + 1e-8)
            sel_arr = np.array(selected_embeddings)
            sel_norms = sel_arr / (np.linalg.norm(sel_arr, axis=1, keepdims=True) + 1e-8)
            max_sim = float(np.max(sel_norms @ chunk_norm))
            if max_sim > redundancy_threshold:
                continue

        if total_tokens + chunk.token_count <= budget:
            selected.append(int(idx))
            if chunk.embedding is not None:
                selected_embeddings.append(chunk.embedding)
            total_tokens += chunk.token_count
            if cluster_labels is not None:
                clusters_covered.add(int(cluster_labels[int(idx)]))

    # If min_clusters not met, do a second pass to fill from uncovered clusters
    if min_clusters > 0 and cluster_labels is not None and len(clusters_covered) < min_clusters:
        for idx in order:
            if int(idx) in selected:
                continue
            chunk = chunks[int(idx)]
            if cluster_labels is not None and int(cluster_labels[int(idx)]) in clusters_covered:
                continue  # skip clusters we already have
            if query_embedding is not None and chunk.embedding is not None:
                sim = float(np.dot(query_embedding, chunk.embedding) /
                            (np.linalg.norm(query_embedding) * np.linalg.norm(chunk.embedding) + 1e-8))
                if sim < min_similarity:
                    continue
            if total_tokens + chunk.token_count <= budget:
                selected.append(int(idx))
                total_tokens += chunk.token_count
                clusters_covered.add(int(cluster_labels[int(idx)]))
                if len(clusters_covered) >= min_clusters:
                    break

    return EvidencePlan(chunk_indices=selected, total_tokens=total_tokens)


def _decode_two_phase(
    keys: np.ndarray,
    chunks: list[Chunk],
    budget: int,
    query_embedding: np.ndarray | None,
    min_similarity: float,
    redundancy_threshold: float,
    cluster_labels: np.ndarray,
    min_clusters: int,
) -> EvidencePlan:
    """Two-phase decoder: seeds first, then fill.

    Phase 1: For each cluster, pick the chunk with the highest key
             that passes min_similarity. This guarantees diversity.
    Phase 2: Fill remaining budget from ALL chunks by key priority,
             with redundancy filtering. This optimizes quality.
    """
    n_clusters_available = len(set(cluster_labels))
    n_seed_clusters = min(min_clusters, n_clusters_available)

    # Phase 1: one seed per cluster, selected by highest key in that cluster
    # Group chunks by cluster
    cluster_to_indices = {}
    for idx in range(len(chunks)):
        cl = int(cluster_labels[idx])
        if cl not in cluster_to_indices:
            cluster_to_indices[cl] = []
        cluster_to_indices[cl].append(idx)

    # For each cluster, find the best candidate (highest key, passes min_sim)
    seed_candidates = []  # (cluster_id, chunk_idx, key_value)
    for cl, indices in cluster_to_indices.items():
        best_idx = None
        best_key = -1.0
        for idx in indices:
            if keys[idx] <= best_key:
                continue
            chunk = chunks[idx]
            if query_embedding is not None and chunk.embedding is not None:
                sim = float(np.dot(query_embedding, chunk.embedding) /
                            (np.linalg.norm(query_embedding) * np.linalg.norm(chunk.embedding) + 1e-8))
                if sim < min_similarity:
                    continue
            best_key = keys[idx]
            best_idx = idx
        if best_idx is not None:
            seed_candidates.append((cl, best_idx, best_key))

    # Sort seed candidates by key value (GA controls which clusters get priority)
    seed_candidates.sort(key=lambda x: -x[2])

    selected = []
    selected_embeddings = []
    total_tokens = 0
    selected_set = set()

    # Pick top-N seeds
    for cl, idx, _ in seed_candidates[:n_seed_clusters]:
        chunk = chunks[idx]
        if total_tokens + chunk.token_count <= budget:
            selected.append(idx)
            selected_set.add(idx)
            if chunk.embedding is not None:
                selected_embeddings.append(chunk.embedding)
            total_tokens += chunk.token_count

    # Phase 2: fill remaining budget by key priority, with redundancy filter
    order = np.argsort(-keys)
    for idx in order:
        if int(idx) in selected_set:
            continue
        chunk = chunks[int(idx)]

        # Min similarity filter
        if query_embedding is not None and chunk.embedding is not None:
            sim = float(np.dot(query_embedding, chunk.embedding) /
                        (np.linalg.norm(query_embedding) * np.linalg.norm(chunk.embedding) + 1e-8))
            if sim < min_similarity:
                continue

        # Redundancy check
        if redundancy_threshold > 0 and selected_embeddings and chunk.embedding is not None:
            chunk_norm = chunk.embedding / (np.linalg.norm(chunk.embedding) + 1e-8)
            sel_arr = np.array(selected_embeddings)
            sel_norms = sel_arr / (np.linalg.norm(sel_arr, axis=1, keepdims=True) + 1e-8)
            max_sim = float(np.max(sel_norms @ chunk_norm))
            if max_sim > redundancy_threshold:
                continue

        if total_tokens + chunk.token_count <= budget:
            selected.append(int(idx))
            selected_set.add(int(idx))
            if chunk.embedding is not None:
                selected_embeddings.append(chunk.embedding)
            total_tokens += chunk.token_count

    return EvidencePlan(chunk_indices=selected, total_tokens=total_tokens)


def _hybrid_reeval(
    population: np.ndarray,
    fitness: np.ndarray,
    chunks: list[Chunk],
    question: str,
    config: 'GAConfig',
    cluster_labels: np.ndarray | None,
) -> None:
    """Re-evaluate top-N elites with a cheap LLM call. Modifies fitness in-place."""
    import openai as _openai

    client = _openai.OpenAI()
    n_eval = min(config.hybrid_top_n, len(population))

    for i in range(n_eval):
        plan = decode(
            population[i], chunks, config.token_budget, None,
            config.min_similarity, config.redundancy_threshold,
            cluster_labels, config.min_clusters, config.two_phase,
        )
        if not plan.chunk_indices:
            continue

        context = "\n".join(
            f"[{j+1}] {chunks[idx].title}: {chunks[idx].text[:200]}"
            for j, idx in enumerate(plan.chunk_indices)
        )

        try:
            response = client.chat.completions.create(
                model="gpt-5.4-mini-2026-03-17",
                max_completion_tokens=20,
                temperature=0,
                seed=42,
                messages=[{
                    "role": "user",
                    "content": f"""Rate how well these evidence chunks cover this question (1-5).
Question: {question}
Evidence:
{context}
Score (1-5):"""
                }],
            )
            score = float(response.choices[0].message.content.strip().split()[0])
            score = min(max(score, 1.0), 5.0)
            # Blend: 70% surrogate + 30% LLM score (normalized to 0-1)
            llm_normalized = (score - 1.0) / 4.0
            fitness[i] = 0.7 * fitness[i] + 0.3 * llm_normalized
        except Exception:
            pass  # keep surrogate score on failure


def run_ga(
    chunks: list[Chunk],
    query_embedding: np.ndarray,
    config: GAConfig | None = None,
    sub_aspect_embeddings: np.ndarray | None = None,
    question: str | None = None,
    bm25_data: dict | None = None,
) -> tuple[EvidencePlan, list[float]]:
    """Run BRKGA to find the best evidence plan.

    Args:
        sub_aspect_embeddings: embeddings of query sub-aspects for multi-faceted coverage.
        question: original question text (required for hybrid_llm mode).
        bm25_data: pre-computed BM25 stats from precompute_bm25() (for lexical scoring).

    Returns:
        (best_plan, fitness_history) where fitness_history is best fitness per generation
    """
    if config is None:
        config = GAConfig()

    rng = np.random.default_rng(config.seed)
    n_genes = len(chunks)
    n_pop = config.population_size
    n_elite = max(1, int(n_pop * config.elite_fraction))
    n_mutant = max(1, int(n_pop * config.mutant_fraction))
    n_crossover = n_pop - n_elite - n_mutant

    # Compute similarity prior for biased initialization
    sims = np.array([
        float(np.dot(query_embedding, c.embedding) /
              (np.linalg.norm(query_embedding) * np.linalg.norm(c.embedding) + 1e-8))
        for c in chunks
    ])
    sim_prior = (sims - sims.min()) / (sims.max() - sims.min() + 1e-8)

    # Pre-compute cluster labels if min_clusters > 0
    # If min_clusters == -1, derive from number of sub-aspects (one cluster per hop)
    actual_min_clusters = config.min_clusters
    if actual_min_clusters == -1 and sub_aspect_embeddings is not None:
        actual_min_clusters = len(sub_aspect_embeddings)

    cluster_labels = None
    if actual_min_clusters > 0:
        from sklearn.cluster import KMeans
        emb_matrix = np.array([c.embedding for c in chunks if c.embedding is not None])
        n_clusters = max(actual_min_clusters + 2, min(10, len(emb_matrix)))
        km = KMeans(n_clusters=n_clusters, random_state=config.seed, n_init=5)
        cluster_labels = km.fit_predict(emb_matrix)

    # Initialize population: half biased by similarity, half random
    half = n_pop // 2
    population = np.zeros((n_pop, n_genes))
    population[:half] = np.clip(
        sim_prior[None, :] + rng.normal(0, 0.15, (half, n_genes)),
        0, 1
    )
    population[half:] = rng.random((n_pop - half, n_genes))

    # Pre-compute query concepts if using concept fitness
    query_concepts = set()
    if config.use_concept_fitness and question is not None:
        query_concepts = extract_concepts(question)

    # Evaluate initial population
    _eval_rng = np.random.default_rng(config.seed + 999)

    def evaluate(individual: np.ndarray) -> float:
        plan = decode(
            individual, chunks, config.token_budget, query_embedding,
            config.min_similarity, config.redundancy_threshold,
            cluster_labels, actual_min_clusters, config.two_phase,
        )
        # Ablation: random fitness (tests if evolution contributes)
        if config.random_fitness:
            return float(_eval_rng.random())

        # Compute BM25 plan score if enabled
        bm25_plan = None
        if bm25_data is not None and config.zeta > 0 and question is not None:
            bm25_plan = bm25_score_plan(question, plan, bm25_data)

        emb_score = surrogate_fitness(
            plan, chunks, query_embedding,
            alpha=config.alpha, beta=config.beta,
            gamma=config.gamma, delta=config.delta,
            sub_aspect_embeddings=sub_aspect_embeddings,
            epsilon=config.epsilon,
            sub_coverage_threshold=config.sub_coverage_threshold,
            bm25_plan_score=bm25_plan,
            zeta=config.zeta,
        )
        if config.use_concept_fitness:
            concept_score = concept_coverage_fitness(plan, chunks, query_concepts)
            # Blend: concept_weight for concepts, rest for embedding
            w = config.concept_weight
            return w * concept_score + (1 - w) * emb_score
        return emb_score

    fitness = np.array([evaluate(ind) for ind in population])
    best_fitness_history = []
    best_ever_fitness = -np.inf
    best_ever_individual = None
    stagnation = 0

    for gen in range(config.max_generations):
        # Sort by fitness (descending)
        ranking = np.argsort(-fitness)
        population = population[ranking]
        fitness = fitness[ranking]

        # Hybrid LLM: re-evaluate top elites with cheap LLM call
        if config.hybrid_llm and question is not None:
            _hybrid_reeval(population, fitness, chunks, question, config, cluster_labels)
            # Re-sort after hybrid re-evaluation
            ranking = np.argsort(-fitness)
            population = population[ranking]
            fitness = fitness[ranking]

        # Track best
        if fitness[0] > best_ever_fitness:
            best_ever_fitness = fitness[0]
            best_ever_individual = population[0].copy()
            stagnation = 0
        else:
            stagnation += 1

        best_fitness_history.append(float(best_ever_fitness))

        # Early stopping
        if stagnation >= config.early_stop_generations:
            break

        # Build next generation
        next_pop = np.zeros_like(population)

        # 1. Elite: copy unchanged
        next_pop[:n_elite] = population[:n_elite]

        # 2. Crossover: biased uniform from elite × non-elite
        for i in range(n_elite, n_elite + n_crossover):
            elite_parent = population[rng.integers(0, n_elite)]
            other_parent = population[rng.integers(n_elite, n_pop)]
            mask = rng.random(n_genes) < config.elite_inherit_prob
            next_pop[i] = np.where(mask, elite_parent, other_parent)

        # 3. Mutants: random immigrants
        next_pop[n_elite + n_crossover:] = rng.random((n_mutant, n_genes))

        population = next_pop
        fitness = np.array([evaluate(ind) for ind in population])

    # Return best plan (same decode as during evolution)
    best_plan = decode(
        best_ever_individual, chunks, config.token_budget, query_embedding,
        config.min_similarity, config.redundancy_threshold,
        cluster_labels, actual_min_clusters, config.two_phase,
    )
    return best_plan, best_fitness_history
