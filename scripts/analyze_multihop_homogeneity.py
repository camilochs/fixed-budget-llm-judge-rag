"""Pre-flight check: analyze intra-article chunk homogeneity in MultiHop-RAG.

If mean intra-article cosine similarity > 0.85, GADMEC's diversity
mechanism has no purchase and we should reframe the experiment as a
boundary-condition test.

Run BEFORE any GADMEC experiments on this corpus.
"""

import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("homogeneity")

CHUNKS_PATH = Path("data/corpus_multihop_chunks.jsonl")
EMBEDDINGS_PATH = Path("data/embeddings_multihop.npz")


def main():
    logger.info("Loading chunks and embeddings...")
    chunks = []
    with open(CHUNKS_PATH) as f:
        for line in f:
            chunks.append(json.loads(line))

    embeddings = np.load(EMBEDDINGS_PATH)["embeddings"]
    assert len(chunks) == embeddings.shape[0], (
        f"Mismatch: {len(chunks)} chunks vs {embeddings.shape[0]} embeddings"
    )

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normed = embeddings / (norms + 1e-8)

    articles = defaultdict(list)
    for i, chunk in enumerate(chunks):
        if chunk.get("chunk_type") == "metadata":
            continue
        articles[chunk["paper_idx"]].append(i)

    logger.info(f"Articles with content chunks: {len(articles)}")

    intra_sims = []
    articles_high = 0
    articles_low = 0

    for art_idx, chunk_indices in articles.items():
        if len(chunk_indices) < 2:
            continue

        art_embs = normed[chunk_indices]
        sim_matrix = art_embs @ art_embs.T
        n = len(chunk_indices)
        mask = ~np.eye(n, dtype=bool)
        pairwise = sim_matrix[mask]
        mean_sim = float(np.mean(pairwise))
        intra_sims.append(mean_sim)

        if mean_sim > 0.85:
            articles_high += 1
        else:
            articles_low += 1

    if not intra_sims:
        logger.error("No multi-chunk articles found. Cannot analyze.")
        return

    overall_mean = np.mean(intra_sims)
    overall_median = np.median(intra_sims)
    overall_std = np.std(intra_sims)
    p25 = np.percentile(intra_sims, 25)
    p75 = np.percentile(intra_sims, 75)
    p95 = np.percentile(intra_sims, 95)

    inter_sample_size = min(5000, len(normed) * (len(normed) - 1) // 2)
    rng = np.random.RandomState(42)
    pairs_i = rng.randint(0, len(normed), inter_sample_size)
    pairs_j = rng.randint(0, len(normed), inter_sample_size)
    inter_sims = [float(normed[i] @ normed[j]) for i, j in zip(pairs_i, pairs_j) if i != j]
    inter_mean = np.mean(inter_sims) if inter_sims else 0.0

    print("\n" + "=" * 60)
    print("MULTIHOP-RAG CORPUS HOMOGENEITY ANALYSIS")
    print("=" * 60)
    print(f"\nTotal chunks (excl. metadata): {sum(len(v) for v in articles.values())}")
    print(f"Multi-chunk articles analyzed: {len(intra_sims)}")
    print(f"\nIntra-article cosine similarity:")
    print(f"  Mean:   {overall_mean:.4f}")
    print(f"  Median: {overall_median:.4f}")
    print(f"  Std:    {overall_std:.4f}")
    print(f"  P25:    {p25:.4f}")
    print(f"  P75:    {p75:.4f}")
    print(f"  P95:    {p95:.4f}")
    print(f"\nInter-article cosine similarity (random sample):")
    print(f"  Mean:   {inter_mean:.4f}")
    print(f"\nArticles with mean intra-sim > 0.85: {articles_high} ({100*articles_high/len(intra_sims):.1f}%)")
    print(f"Articles with mean intra-sim <= 0.85: {articles_low} ({100*articles_low/len(intra_sims):.1f}%)")

    gap = overall_mean - inter_mean
    print(f"\nIntra-inter gap: {gap:.4f}")

    print("\n" + "-" * 60)
    if overall_mean > 0.85:
        print("VERDICT: HIGH HOMOGENEITY")
        print("GADMEC diversity mechanism may be inert.")
        print("Reframe as boundary-condition test (where GADMEC = greedy).")
    elif overall_mean > 0.70:
        print("VERDICT: MODERATE HOMOGENEITY")
        print("GADMEC may show modest improvement. Proceed with caution.")
    else:
        print("VERDICT: HETEROGENEOUS CORPUS")
        print("GADMEC diversity mechanism should have purchase. Proceed.")
    print("-" * 60)

    results = {
        "intra_mean": float(overall_mean),
        "intra_median": float(overall_median),
        "intra_std": float(overall_std),
        "intra_p25": float(p25),
        "intra_p75": float(p75),
        "intra_p95": float(p95),
        "inter_mean": float(inter_mean),
        "articles_high_homogeneity": articles_high,
        "articles_low_homogeneity": articles_low,
        "total_articles_analyzed": len(intra_sims),
    }

    out = Path("results/multihop_homogeneity.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved analysis to {out}")


if __name__ == "__main__":
    main()
