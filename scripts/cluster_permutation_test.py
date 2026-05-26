"""Exact cluster sign-flip permutation test for the primary 4 tests + hybrid_vs_BM25.

Why this exists
---------------
Wild-cluster bootstrap (Cameron, Gelbach & Miller 2008) is the conventional
correction when the number of clusters is small, but it is asymptotic and the
recommended floor is n_clusters >= 20--30. Our design has 10 combinations per
area. A cluster sign-flip permutation test is exact under the null (no
asymptotic approximation), and with n_clusters=10 the full 2^10=1024 sign
assignments are enumerable — no Monte Carlo error.

Procedure
---------
For each comparison:
1. For each cluster c, compute residual_c = sum_j (y_cj - 0.5).
2. Observed test statistic T_obs = sum_c residual_c.
3. For every s in {-1, +1}^n_clusters, compute T_s = sum_c s_c * residual_c.
4. One-sided p-value = |{s : T_s >= T_obs}| / 2^n_clusters when WR > 0.5,
   or |{s : T_s <= T_obs}| / 2^n_clusters when WR < 0.5.

The test is exact under the symmetry assumption: each cluster's mean deviation
from H0 is exchangeable in sign under H0=0.5. For binary outcomes with H0=0.5,
this is the natural null distribution.

Output: results/cluster_permutation_pvalues.json — exact p-values per comparison.

Usage:
    uv run python scripts/cluster_permutation_test.py
"""

import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).parent.parent
RESULTS = BASE / "results"


def load_decisive(judg_path: Path, verdict_field: str, pos_label: str, neg_label: str) -> dict:
    by_combo = defaultdict(list)
    for line in open(judg_path):
        e = json.loads(line)
        v = e[verdict_field]
        if v == pos_label:
            by_combo[e["combo_id"]].append(1)
        elif v == neg_label:
            by_combo[e["combo_id"]].append(0)
    return dict(by_combo)


def exact_cluster_permutation(by_combo: dict, h0: float = 0.5) -> dict:
    """Exact cluster sign-flip permutation test, one-sided.

    Assumes n_clusters small enough to enumerate (2^n_clusters permutations).
    """
    combos = list(by_combo.keys())
    n_clusters = len(combos)
    cluster_sums = np.array([sum(v) - h0 * len(v) for c, v in by_combo.items()])
    total_n = sum(len(v) for v in by_combo.values())
    point = sum(sum(v) for v in by_combo.values()) / total_n
    observed = cluster_sums.sum()

    # Enumerate all 2^n_clusters sign assignments
    n_permutations = 2 ** n_clusters
    if n_permutations > 2 ** 22:  # > ~4M, too many
        raise ValueError(f"Too many permutations: 2^{n_clusters} = {n_permutations}")

    # Build all sign vectors
    signs_arr = np.array(list(itertools.product([-1, 1], repeat=n_clusters)), dtype=np.int8)
    # T_s = signs_arr @ cluster_sums
    perm_stats = signs_arr @ cluster_sums

    if point > h0:
        extreme = (perm_stats >= observed).sum()
    else:
        extreme = (perm_stats <= observed).sum()
    p_one_sided = float(extreme / n_permutations)

    return {
        "wr_point":      float(point),
        "observed_stat": float(observed),
        "p_one_sided":   p_one_sided,
        "n_clusters":    n_clusters,
        "n_decisive":    total_n,
        "n_permutations": int(n_permutations),
        "method":        "exact cluster sign-flip permutation",
    }


def main():
    out = {}
    print(f"{'Comparison':<40} {'WR%':<7} {'p_perm':<10} {'n_clust':<8}")
    print("-" * 75)

    # Primary 4
    for area in ["csml", "matsci"]:
        path = RESULTS / f"arxiv_{area}_judgments_api.jsonl"
        for baseline in ["greedy", "mmr"]:
            by_combo = load_decisive(path, f"ga_vs_{baseline}_verdict", "ga", baseline)
            r = exact_cluster_permutation(by_combo)
            key = f"{area}_ga_vs_{baseline}"
            out[key] = r
            print(f"{key:<40} {r['wr_point']*100:<7.1f} {r['p_one_sided']:<10.4f} {r['n_clusters']:<8}")

    # BM25
    for area in ["csml", "matsci"]:
        path = RESULTS / f"arxiv_{area}_bm25_judgments.jsonl"
        if not path.exists(): continue
        by_combo = load_decisive(path, "ga_vs_bm25_verdict", "ga", "bm25")
        r = exact_cluster_permutation(by_combo)
        key = f"{area}_ga_vs_bm25"
        out[key] = r
        print(f"{key:<40} {r['wr_point']*100:<7.1f} {r['p_one_sided']:<10.4f} {r['n_clusters']:<8}")

    # Hybrid vs BM25
    for area in ["csml", "matsci"]:
        path = RESULTS / f"arxiv_{area}_hybrid_judgments.jsonl"
        if not path.exists(): continue
        by_combo = load_decisive(path, "hybrid_vs_bm25_verdict", "hybrid", "bm25")
        r = exact_cluster_permutation(by_combo)
        key = f"{area}_hybrid_vs_bm25"
        out[key] = r
        print(f"{key:<40} {r['wr_point']*100:<7.1f} {r['p_one_sided']:<10.4f} {r['n_clusters']:<8}")

    # Hybrid vs Greedy + original GA
    for area in ["csml", "matsci"]:
        path = RESULTS / f"arxiv_{area}_hybrid_judgments.jsonl"
        if not path.exists(): continue
        for fld, base in [("hybrid_vs_greedy_verdict", "greedy"), ("hybrid_vs_ga_verdict", "ga")]:
            by_combo = load_decisive(path, fld, "hybrid", base)
            r = exact_cluster_permutation(by_combo)
            key = f"{area}_hybrid_vs_{base}"
            out[key] = r
            print(f"{key:<40} {r['wr_point']*100:<7.1f} {r['p_one_sided']:<10.4f} {r['n_clusters']:<8}")

    with open(RESULTS / "cluster_permutation_pvalues.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → results/cluster_permutation_pvalues.json")


if __name__ == "__main__":
    main()
