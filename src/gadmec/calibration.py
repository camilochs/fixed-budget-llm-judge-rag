"""Fase 0: Calibration — verify surrogate fitness correlates with LLM quality.

This is the go/no-go experiment. If Spearman rho < 0.3, the surrogate
fitness doesn't predict real quality and the project needs redesign.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import re as _re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("gadmec")


@dataclass
class EvidencePlan:
    chunk_indices: list[int]
    total_tokens: int


@dataclass
class Chunk:
    index: int
    text: str
    title: str
    embedding: np.ndarray | None = None
    token_count: int = 0


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token."""
    return len(text) // 4


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + lowercased tokenizer for BM25."""
    return _re.findall(r'[a-z0-9]+', text.lower())


def precompute_bm25(
    chunks: list['Chunk'],
    k1: float = 1.5,
    b: float = 0.75,
) -> dict:
    """Pre-compute BM25 document statistics from the chunk corpus.

    Returns a dict with:
    - df: Counter of document frequencies per term
    - dl: array of document lengths (in tokens)
    - avgdl: average document length
    - n_docs: number of documents
    - k1, b: BM25 parameters
    - chunk_tokens: list of tokenized chunks (for scoring)

    O(N) pre-computation, O(1) per query-chunk scoring.
    """
    chunk_tokens = [_tokenize(c.text) for c in chunks]
    dl = np.array([len(t) for t in chunk_tokens], dtype=np.float64)
    avgdl = float(dl.mean()) if len(dl) > 0 else 1.0

    # Document frequency: how many chunks contain each term
    df = Counter()
    for tokens in chunk_tokens:
        for term in set(tokens):
            df[term] += 1

    return {
        "df": df,
        "dl": dl,
        "avgdl": avgdl,
        "n_docs": len(chunks),
        "k1": k1,
        "b": b,
        "chunk_tokens": chunk_tokens,
    }


def bm25_score_plan(
    query: str,
    plan: 'EvidencePlan',
    bm25_data: dict,
) -> float:
    """Compute mean BM25 score of plan chunks against query.

    Returns normalized score in [0, 1] via sigmoid squashing.
    """
    if not plan.chunk_indices:
        return 0.0

    query_terms = _tokenize(query)
    if not query_terms:
        return 0.0

    df = bm25_data["df"]
    dl = bm25_data["dl"]
    avgdl = bm25_data["avgdl"]
    n_docs = bm25_data["n_docs"]
    k1 = bm25_data["k1"]
    b = bm25_data["b"]
    chunk_tokens = bm25_data["chunk_tokens"]

    scores = []
    for idx in plan.chunk_indices:
        # Term frequencies in this chunk
        tf_counter = Counter(chunk_tokens[idx])
        doc_len = dl[idx]

        score = 0.0
        for term in query_terms:
            if term not in df:
                continue
            tf = tf_counter.get(term, 0)
            if tf == 0:
                continue
            # IDF: log((N - df + 0.5) / (df + 0.5) + 1)
            idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            # BM25 TF component
            tf_norm = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * doc_len / avgdl))
            score += idf * tf_norm

        scores.append(score)

    # Mean BM25 across plan chunks, normalized via sigmoid to [0, 1]
    mean_score = float(np.mean(scores))
    # Sigmoid normalization: maps typical BM25 range (0-20) to (0-1)
    normalized = 1.0 / (1.0 + math.exp(-0.3 * (mean_score - 5.0)))
    return normalized


def surrogate_fitness(
    plan: EvidencePlan,
    chunks: list[Chunk],
    query_embedding: np.ndarray,
    alpha: float = 0.65,
    beta: float = 0.10,
    gamma: float = 0.10,
    delta: float = 0.15,
    sub_aspect_embeddings: np.ndarray | None = None,
    epsilon: float = 0.0,
    sub_coverage_threshold: float = 0.3,
    bm25_plan_score: float | None = None,
    zeta: float = 0.0,
) -> float:
    """Compute surrogate fitness from embeddings + optional lexical signal (0 LLM calls).

    Components:
    - coverage (alpha): mean cosine similarity between selected chunks and query
    - diversity (beta): 1 - mean pairwise cosine similarity between selected chunks
    - cost (gamma): normalized token cost (lower is better)
    - coherence (delta): cosine similarity of chunk centroid to query
    - sub_coverage (epsilon): fraction of query sub-aspects covered by at least one chunk
    - bm25 (zeta): pre-computed BM25 lexical matching score for the plan

    When bm25_plan_score is provided and zeta > 0, BM25 adds a lexical signal
    that complements embedding-based coverage (catches exact keyword matches
    that embeddings miss).
    """
    if not plan.chunk_indices:
        return 0.0

    selected_embeddings = np.array([chunks[i].embedding for i in plan.chunk_indices])
    n = len(selected_embeddings)

    # Normalized embeddings
    query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
    chunk_norms = selected_embeddings / (np.linalg.norm(selected_embeddings, axis=1, keepdims=True) + 1e-8)

    # Coverage: mean similarity to query
    coverage = float(np.mean(chunk_norms @ query_norm))

    # Diversity: 1 - mean pairwise similarity
    if n > 1:
        sim_matrix = chunk_norms @ chunk_norms.T
        mask = ~np.eye(n, dtype=bool)
        diversity = 1.0 - float(np.mean(sim_matrix[mask]))
    else:
        diversity = 1.0

    # Cost: normalized (0 = free, 1 = max budget)
    max_budget = 2000
    cost = 1.0 - min(plan.total_tokens / max_budget, 1.0)

    # Coherence: centroid similarity to query
    centroid = np.mean(selected_embeddings, axis=0)
    centroid_norm = centroid / (np.linalg.norm(centroid) + 1e-8)
    coherence = float(centroid_norm @ query_norm)

    # Sub-aspect coverage: continuous signal (mean of max similarities)
    sub_coverage = 0.0
    if sub_aspect_embeddings is not None and epsilon > 0:
        sub_norms = sub_aspect_embeddings / (
            np.linalg.norm(sub_aspect_embeddings, axis=1, keepdims=True) + 1e-8
        )
        # For each sub-aspect, find max similarity to any selected chunk
        # Shape: (n_sub_aspects, n_chunks)
        sim_to_subs = chunk_norms @ sub_norms.T
        # Continuous: mean of best-chunk similarity per sub-aspect
        # Higher = chunks better cover the sub-aspects
        max_sim_per_sub = np.max(sim_to_subs, axis=0)  # best chunk per sub-aspect
        sub_coverage = float(np.mean(max_sim_per_sub))

    base = alpha * coverage + beta * diversity + gamma * cost + delta * coherence

    # Additive bonuses (same pattern as epsilon for sub-aspects)
    bonus = epsilon * sub_coverage
    if bm25_plan_score is not None and zeta > 0:
        bonus += zeta * bm25_plan_score

    return base + bonus


def extract_concepts(text: str) -> set[str]:
    """Extract key concepts/entities from text using simple NLP.

    No LLM calls — uses keyword extraction from the text itself.
    Returns lowercased concept tokens (bigrams and trigrams of significant words).
    """
    import re as _re
    # Remove common stopwords
    stopwords = {'the','a','an','is','are','was','were','be','been','being','have','has','had',
                 'do','does','did','will','would','could','should','may','might','can','shall',
                 'of','in','to','for','with','on','at','by','from','as','into','through','during',
                 'before','after','above','below','between','under','about','against','over',
                 'and','but','or','nor','not','so','yet','both','either','neither','each','every',
                 'all','any','few','more','most','other','some','such','no','only','own','same',
                 'than','too','very','just','because','if','when','while','where','how','what',
                 'which','who','whom','this','that','these','those','it','its','we','our','they',
                 'their','them','he','she','him','her','his','i','me','my','you','your',
                 'also','however','using','used','based','proposed','show','shows','shown',
                 'method','methods','approach','approaches','results','result','paper','study',
                 'model','models','data','performance','learning','training','use','new','two',
                 'one','first','second','high','low','well','many','different','important'}

    words = _re.findall(r'[a-z]+', text.lower())
    significant = [w for w in words if w not in stopwords and len(w) > 2]

    concepts = set()
    # Unigrams (significant)
    for w in significant:
        concepts.add(w)
    # Bigrams
    for i in range(len(significant) - 1):
        concepts.add(f"{significant[i]} {significant[i+1]}")

    return concepts


def concept_coverage_fitness(
    plan: EvidencePlan,
    chunks: list[Chunk],
    query_concepts: set[str],
) -> float:
    """Measure how many unique concepts the plan covers.

    Returns a score in [0, 1] based on:
    - concept_richness: total unique concepts in selected chunks (normalized)
    - query_concept_coverage: fraction of query concepts found in chunks
    - non_redundancy: 1 - (duplicate concepts / total concepts)
    """
    if not plan.chunk_indices:
        return 0.0

    # Extract concepts from each selected chunk
    all_concepts = set()
    per_chunk_concepts = []
    for idx in plan.chunk_indices:
        chunk_concepts = extract_concepts(chunks[idx].text)
        per_chunk_concepts.append(chunk_concepts)
        all_concepts.update(chunk_concepts)

    if not all_concepts:
        return 0.0

    # Query concept coverage: what fraction of query concepts appear in chunks
    if query_concepts:
        query_covered = len(query_concepts & all_concepts) / len(query_concepts)
    else:
        query_covered = 0.0

    # Concept richness: unique concepts (log-scaled, normalized)
    import math
    richness = min(math.log(1 + len(all_concepts)) / math.log(1 + 500), 1.0)

    # Non-redundancy: penalize if chunks share too many concepts
    total_concepts_with_dupes = sum(len(c) for c in per_chunk_concepts)
    if total_concepts_with_dupes > 0:
        non_redundancy = len(all_concepts) / total_concepts_with_dupes
    else:
        non_redundancy = 1.0

    # Weighted combination
    return 0.4 * query_covered + 0.35 * richness + 0.25 * non_redundancy


_decompose_cache: dict[str, list[str]] = {}


def decompose_query(question: str) -> list[str]:
    """Decompose a query into 3-5 sub-aspects using an LLM.

    Each sub-aspect is a short phrase capturing one facet of the question.
    Cached: same question always returns same decomposition (no repeated API calls).
    """
    if question in _decompose_cache:
        return _decompose_cache[question]

    import openai

    client = openai.OpenAI()
    try:
        response = client.chat.completions.create(
            model="gpt-5.4-mini-2026-03-17",
            max_completion_tokens=300,
            temperature=0,
            seed=42,
            messages=[{
                "role": "user",
                "content": f"""This is a multi-hop research question that requires connecting information from different areas. Identify the distinct knowledge hops needed to answer it.

Question: {question}

For each hop, write a specific sub-query that targets ONE piece of evidence needed. The sub-queries should be:
- Specific enough to match distinct documents (not generic topics)
- Cover the different domains/areas the question connects
- Include the BRIDGE sub-query: what connects the domains together

Return ONLY a JSON array of 3-5 sub-queries (8-15 words each). No explanation.
Example for "How does attention in transformers relate to memory in neuroscience?":
["how attention mechanisms select relevant information in transformers", "working memory and selective attention in neuroscience", "computational parallels between neural attention and transformer attention", "biological plausibility of transformer attention models"]"""
            }],
        )
        text = response.choices[0].message.content.strip()
        match = _re.search(r'\[.*\]', text, _re.DOTALL)
        if match:
            result = json.loads(match.group())
            _decompose_cache[question] = result
            return result
    except Exception:
        pass
    fallback = [question]
    _decompose_cache[question] = fallback
    return fallback


def embed_sub_aspects(
    sub_aspects: list[str],
    model: 'SentenceTransformer',
) -> np.ndarray:
    """Encode sub-aspects into embeddings."""
    return model.encode(sub_aspects)


def llm_fitness(
    question: str,
    plan: EvidencePlan,
    chunks: list[Chunk],
) -> float:
    """Compute LLM-based fitness (calls the API).

    Uses one model to generate and a DIFFERENT model to judge.
    """
    import openai as _openai

    # Build context from plan
    context = "\n\n".join(
        f"[Chunk {i+1}] {chunks[idx].title}\n{chunks[idx].text}"
        for i, idx in enumerate(plan.chunk_indices)
    )

    # Generate answer
    client = _openai.OpenAI()
    gen_response = client.chat.completions.create(
        model="gpt-5.4-mini-2026-03-17",
        max_completion_tokens=300,
        temperature=0,
        seed=42,
        messages=[{
            "role": "user",
            "content": f"""Answer the question using ONLY the provided evidence. If the evidence is insufficient, say so.

Evidence:
{context}

Question: {question}

Answer:"""
        }],
    )
    answer = gen_response.choices[0].message.content

    # Judge with a different model — granular rubric, no ceiling effect
    judge_response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=150,
        messages=[{
            "role": "user",
            "content": f"""You are a strict evaluator. Score this answer on a scale of 1-10 using this rubric:

QUESTION: {question}
ANSWER: {answer}

EVIDENCE PROVIDED:
{context}

RUBRIC (be strict — most answers should score 4-7, not 8-10):
- 1-2: Answer is wrong, irrelevant, or hallucinated. Evidence doesn't support it.
- 3-4: Answer is vague or partially correct. Evidence is marginally relevant.
- 5-6: Answer is mostly correct but incomplete. Evidence supports some claims but not all.
- 7-8: Answer is correct and well-supported by evidence. Minor gaps.
- 9-10: Answer is precise, complete, and every claim is directly supported by the evidence provided. Reserve 10 for perfect answers only.

IMPORTANT: Do NOT default to high scores. Differentiate aggressively. A generic answer with weak evidence should score 3-5, not 7-8.

Respond with ONLY a number 1-10."""
        }],
    )
    try:
        score = float(judge_response.content[0].text.strip().split()[0])
        return min(max(score, 1.0), 10.0)
    except ValueError:
        return 5.0  # default if parsing fails


def generate_random_plans(
    n_plans: int,
    n_chunks: int,
    chunks: list[Chunk],
    budget: int = 2000,
    min_chunks: int = 3,
    max_chunks: int = 15,
) -> list[EvidencePlan]:
    """Generate random evidence plans for calibration."""
    plans = []
    for _ in range(n_plans):
        k = random.randint(min_chunks, min(max_chunks, n_chunks))
        indices = random.sample(range(n_chunks), k)

        # Enforce budget
        total = 0
        selected = []
        for idx in indices:
            tokens = chunks[idx].token_count
            if total + tokens <= budget:
                selected.append(idx)
                total += tokens

        if selected:
            plans.append(EvidencePlan(chunk_indices=selected, total_tokens=total))

    return plans


def run_calibration(
    corpus_path: Path = Path("data/corpus_sample.jsonl"),
    n_abstracts: int = 100,
    n_plans_per_question: int = 50,
    output_path: Path = Path("results/calibration_v2.json"),
) -> dict:
    """Run the full calibration experiment.

    Returns dict with Spearman rho and go/no-go decision.
    """
    # Step 1: Load or download corpus
    if not corpus_path.exists():
        from gadmec.corpus import download_abstracts
        abstracts = download_abstracts(n=n_abstracts, output_path=corpus_path)
    else:
        abstracts = []
        with open(corpus_path) as f:
            for line in f:
                abstracts.append(json.loads(line))

    logger.info(f"Loaded {len(abstracts)} abstracts")

    # Step 2: Create chunks and embeddings
    logger.info("Computing embeddings...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    chunks = []
    for i, abstract in enumerate(abstracts):
        text = abstract["abstract"]
        chunks.append(Chunk(
            index=i,
            text=text,
            title=abstract.get("title", ""),
            token_count=estimate_tokens(text),
        ))

    texts = [c.text for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)
    for i, chunk in enumerate(chunks):
        chunk.embedding = embeddings[i]

    # Step 3: Manual test questions
    questions = [
        "What methods are used for neural architecture search?",
        "How do genetic algorithms apply to optimization problems?",
        "What is transfer learning and how is it used?",
        "What benchmarks are used to evaluate language models?",
        "How does reinforcement learning work for recommendation systems?",
    ]

    # Step 4: For each question, generate plans and score with both methods
    all_surrogate_scores = []
    all_llm_scores = []

    for q_idx, question in enumerate(questions):
        logger.info(f"Question {q_idx+1}/{len(questions)}: {question}")

        # Embed query
        query_emb = model.encode(question)

        # Generate random plans
        plans = generate_random_plans(n_plans_per_question, len(chunks), chunks)
        logger.info(f"  Generated {len(plans)} random plans")

        for p_idx, plan in enumerate(plans):
            # Surrogate fitness (free)
            s_score = surrogate_fitness(plan, chunks, query_emb)
            all_surrogate_scores.append(s_score)

            # LLM fitness (costs $)
            l_score = llm_fitness(question, plan, chunks)
            all_llm_scores.append(l_score)

            if (p_idx + 1) % 10 == 0:
                logger.info(f"  Plan {p_idx+1}/{len(plans)}: surrogate={s_score:.3f}, llm={l_score:.1f}")

    # Step 5: Compute Spearman rho
    rho, p_value = spearmanr(all_surrogate_scores, all_llm_scores)

    # Decision
    if rho > 0.5:
        decision = "GO"
        reason = f"Strong correlation (rho={rho:.3f}, p={p_value:.4f}). Surrogate fitness is a valid proxy."
    elif rho > 0.3:
        decision = "CAUTIOUS_GO"
        reason = f"Moderate correlation (rho={rho:.3f}, p={p_value:.4f}). Proceed but consider refining fitness."
    else:
        decision = "NO_GO"
        reason = f"Weak correlation (rho={rho:.3f}, p={p_value:.4f}). Surrogate fitness does not predict LLM quality. Redesign needed."

    result = {
        "spearman_rho": float(rho),
        "p_value": float(p_value),
        "n_questions": len(questions),
        "n_plans_per_question": n_plans_per_question,
        "n_total_evaluations": len(all_surrogate_scores),
        "decision": decision,
        "reason": reason,
        "surrogate_scores": [float(s) for s in all_surrogate_scores],
        "llm_scores": [float(s) for s in all_llm_scores],
    }

    # Save results
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    logger.info(f"\n{'='*60}")
    logger.info(f"CALIBRATION RESULT: {decision}")
    logger.info(f"Spearman rho: {rho:.3f} (p={p_value:.4f})")
    logger.info(f"Reason: {reason}")
    logger.info(f"{'='*60}")

    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
    result = run_calibration()
    print(f"\nDecision: {result['decision']}")
    print(f"Spearman rho: {result['spearman_rho']:.3f}")
