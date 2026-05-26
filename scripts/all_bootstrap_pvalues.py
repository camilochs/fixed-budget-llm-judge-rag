"""Compute vanilla cluster bootstrap and wild-cluster bootstrap CIs and one-sided
p-values for every pairwise comparison in the paper.

This is the canonical inferential analysis. Replaces the binomial test p-values
that were used in the original analyze.py (binomtest assumes independence
between pairs from the same combo, which is violated under cluster sampling).

Coverage:
- 4 primary (GA vs Greedy/MMR × CSML/MatSci) — pre-registered Bonferroni at α=0.0125
- 2 secondary (GA vs BM25 × CSML/MatSci)
- 3 ablations × 2 areas (random_fitness, random_fitness+no_constraints, no_subaspect)
- 6 hybrid (hybrid vs Greedy/BM25/orig_GA × CSML/MatSci)

Output: results/all_bootstrap_pvalues.json — single canonical file with both
inferential frameworks side by side.

Usage:
    uv run python scripts/all_bootstrap_pvalues.py
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).parent.parent
RESULTS = BASE / "results"
SEED = 42
N_BOOT = 10_000

WEBB_WEIGHTS = np.array([
    -np.sqrt(3 / 2),
    -1.0,
    -np.sqrt(1 / 2),
     np.sqrt(1 / 2),
     1.0,
     np.sqrt(3 / 2),
])


def load_decisive(judg_path: Path, verdict_field: str, positive_label: str, negative_label: str) -> dict:
    by_combo = defaultdict(list)
    for line in open(judg_path):
        e = json.loads(line)
        v = e[verdict_field]
        if v == positive_label:
            by_combo[e["combo_id"]].append(1)
        elif v == negative_label:
            by_combo[e["combo_id"]].append(0)
    return dict(by_combo)


def vanilla_cluster_bootstrap(by_combo: dict, n_boot=N_BOOT, seed=SEED, h0=0.5) -> dict:
    """Standard cluster bootstrap: resample clusters with replacement.

    Returns sample-anchored CI and one-sided p-value under H0=0.5.
    p-value = fraction of bootstrap replicates that fall on or beyond H0
    (one-sided in the direction of the alternative).
    """
    combos = list(by_combo.keys())
    n_clusters = len(combos)
    rng = np.random.default_rng(seed)
    wrs = []
    for _ in range(n_boot):
        s = rng.choice(n_clusters, size=n_clusters, replace=True)
        wins, tot = 0, 0
        for ci in s:
            vals = by_combo[combos[ci]]
            wins += sum(vals); tot += len(vals)
        if tot:
            wrs.append(wins / tot)
    wrs = np.array(wrs)
    point = sum(sum(v) for v in by_combo.values()) / sum(len(v) for v in by_combo.values())
    # One-sided p: P(boot mean ≤ H0) if point > H0; symmetric otherwise
    if point > h0:
        p = float(np.mean(wrs <= h0))
    else:
        p = float(np.mean(wrs >= h0))
    return {
        "wr_point":     float(point),
        "ci_low":       float(np.percentile(wrs, 2.5)),
        "ci_high":      float(np.percentile(wrs, 97.5)),
        "p_one_sided":  p,
        "method":       "vanilla cluster bootstrap by combo_id",
    }


def wild_cluster_bootstrap(by_combo: dict, n_boot=N_BOOT, seed=SEED, h0=0.5) -> dict:
    """Wild-cluster bootstrap with Webb 6-point weights (Cameron, Gelbach, Miller 2008).

    Pivotal: residuals centred at H0, perturbed by Webb weights per cluster.
    Returns the null distribution CI and one-sided p-value.
    """
    combos = list(by_combo.keys())
    n_clusters = len(combos)
    cluster_centred = [np.array(by_combo[c], dtype=float) - h0 for c in combos]
    total_n = sum(len(c) for c in cluster_centred)
    cluster_sums = np.array([c.sum() for c in cluster_centred])

    rng = np.random.default_rng(seed)
    wrs = []
    for _ in range(n_boot):
        w = rng.choice(WEBB_WEIGHTS, size=n_clusters, replace=True)
        wr_star = ((w * cluster_sums).sum() + h0 * total_n) / total_n
        wrs.append(wr_star)
    wrs = np.array(wrs)

    point = sum(sum(v) for v in by_combo.values()) / total_n
    if point > h0:
        p = float(np.mean(wrs >= point))
    else:
        p = float(np.mean(wrs <= point))
    return {
        "wr_point":     float(point),
        "ci_low":       float(np.percentile(wrs, 2.5)),
        "ci_high":      float(np.percentile(wrs, 97.5)),
        "p_one_sided":  p,
        "n_clusters":   n_clusters,
        "n_decisive":   total_n,
        "method":       "wild-cluster bootstrap with Webb 6-point weights (CGM 2008)",
    }


def analyze(by_combo: dict) -> dict:
    if not by_combo:
        return {"vanilla": None, "wild": None, "n_clusters": 0, "n_decisive": 0}
    return {
        "vanilla":    vanilla_cluster_bootstrap(by_combo),
        "wild":       wild_cluster_bootstrap(by_combo),
        "n_clusters": len(by_combo),
        "n_decisive": sum(len(v) for v in by_combo.values()),
    }


def main():
    all_results = {}

    # Primary 4 + Secondary 2
    for area in ["csml", "matsci"]:
        judg_path = RESULTS / f"arxiv_{area}_judgments_api.jsonl"
        for baseline in ["greedy", "mmr"]:
            field = f"ga_vs_{baseline}_verdict"
            by_combo = load_decisive(judg_path, field, "ga", baseline)
            all_results[f"{area}_ga_vs_{baseline}"] = analyze(by_combo)
        # BM25 (separate file)
        bm25_path = RESULTS / f"arxiv_{area}_bm25_judgments.jsonl"
        if bm25_path.exists():
            by_combo = load_decisive(bm25_path, "ga_vs_bm25_verdict", "ga", "bm25")
            all_results[f"{area}_ga_vs_bm25"] = analyze(by_combo)
        # Ablations
        for kind in ["random_fitness", "no_subaspect", "random_fitness_noconstraints"]:
            ab_path = RESULTS / f"arxiv_{area}_ablation_{kind}_judgments.jsonl"
            if ab_path.exists():
                by_combo = load_decisive(ab_path, "ga_vs_greedy_verdict", "ga_ablation", "greedy")
                all_results[f"{area}_ablation_{kind}_vs_greedy"] = analyze(by_combo)
        # Hybrid (zeta=0.3)
        hyb_path = RESULTS / f"arxiv_{area}_hybrid_judgments.jsonl"
        if hyb_path.exists():
            for field, base in [("hybrid_vs_greedy_verdict", "greedy"),
                                 ("hybrid_vs_bm25_verdict", "bm25"),
                                 ("hybrid_vs_ga_verdict", "ga")]:
                by_combo = load_decisive(hyb_path, field, "hybrid", base)
                all_results[f"{area}_hybrid_vs_{base}"] = analyze(by_combo)

    # Pretty print
    print(f"\n{'Comparison':<45} {'WR':<7} {'Vanilla CI':<18} {'V-p':<9} {'Wild CI (null)':<18} {'W-p':<9} {'Bonf 0.0125':<8}")
    print("-" * 120)
    for key, r in all_results.items():
        if not r["vanilla"]: continue
        v = r["vanilla"]; w = r["wild"]
        wr = v["wr_point"] * 100
        v_ci = f"[{v['ci_low']*100:.1f}, {v['ci_high']*100:.1f}]"
        w_ci = f"[{w['ci_low']*100:.1f}, {w['ci_high']*100:.1f}]"
        bonf = "✓" if w["p_one_sided"] <= 0.0125 else ("●" if w["p_one_sided"] <= 0.05 else "✗")
        print(f"{key:<45} {wr:<7.1f} {v_ci:<18} {v['p_one_sided']:<9.4f} {w_ci:<18} {w['p_one_sided']:<9.4f} {bonf}")

    out_path = RESULTS / "all_bootstrap_pvalues.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
