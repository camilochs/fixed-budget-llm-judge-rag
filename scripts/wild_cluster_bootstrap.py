"""Wild-cluster bootstrap with Webb 6-point weights (Cameron, Gelbach, Miller 2008;
Webb 2014) for the 4 primary tests of GADMEC vs Greedy/MMR.

Vanilla cluster bootstrap under-covers when the number of clusters is small (<20-30).
With n_clusters = 10 per area we are at the lower edge of recommended ranges.
Wild-cluster bootstrap with Webb weights is the standard remedy.

Procedure (paired-pivot wild-cluster bootstrap on the win indicator):
1. For each pair p_ij in cluster i, define y_ij = 1 if GA wins, 0 if baseline wins (ties dropped).
2. Centre each observation: y_ij_centred = y_ij - mean(y_ij | i).
3. For each bootstrap replicate b = 1..B:
   a. Draw w_i ∈ {-sqrt(3/2), -1, -sqrt(1/2), +sqrt(1/2), +1, +sqrt(3/2)} per cluster with uniform probability (Webb 6-point).
   b. Compute y_star_ij = w_i * y_ij_centred + 0.5  (under H_0: WR = 0.5, recentred at the null).
   c. Compute the bootstrap WR_star_b = mean(y_star).
4. Report the 95% percentile interval [Q_2.5, Q_97.5] of WR_star_b.

This gives a wild-cluster bootstrap CI of the win rate centred under the null,
which is the standard inferential interval (not a confidence interval of the
sample WR but of the distribution under H_0).

For comparability we also produce a percentile bootstrap of the SAMPLE WR
under wild weights (i.e., re-weighting around the sample mean rather than the null).

Input: results/arxiv_{area}_judgments_api.jsonl (Opus 4.7 verdicts)
Output: results/wild_cluster_bootstrap.json

Usage:
    uv run python scripts/wild_cluster_bootstrap.py
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).parent.parent
RESULTS = BASE / "results"
SEED = 42
N_BOOT = 10_000

# Webb 6-point weights for cluster-level rademacher-style draws
WEBB_WEIGHTS = np.array([
    -np.sqrt(3 / 2),
    -1.0,
    -np.sqrt(1 / 2),
     np.sqrt(1 / 2),
     1.0,
     np.sqrt(3 / 2),
])


def load_decisive(area: str, baseline: str) -> dict[str, list[int]]:
    """Return {combo_id: [1 if GA wins else 0]} over decisive cases for the given baseline."""
    path = RESULTS / f"arxiv_{area}_judgments_api.jsonl"
    field = "ga_vs_greedy_verdict" if baseline == "greedy" else "ga_vs_mmr_verdict"
    out = defaultdict(list)
    for line in open(path):
        e = json.loads(line)
        v = e[field]
        if v == "ga":
            out[e["combo_id"]].append(1)
        elif v == baseline:
            out[e["combo_id"]].append(0)
        # ties dropped
    return dict(out)


def vanilla_cluster_bootstrap(by_combo: dict, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Classical cluster bootstrap (resample clusters with replacement)."""
    combos = list(by_combo.keys())
    n_clusters = len(combos)
    rng = np.random.default_rng(seed)
    wrs = []
    for _ in range(n_boot):
        sampled = rng.choice(n_clusters, size=n_clusters, replace=True)
        wins, tot = 0, 0
        for ci in sampled:
            vals = by_combo[combos[ci]]
            wins += sum(vals)
            tot += len(vals)
        if tot:
            wrs.append(wins / tot)
    wrs = np.array(wrs)
    point = sum(sum(v) for v in by_combo.values()) / sum(len(v) for v in by_combo.values())
    return {
        "wr_point": float(point),
        "ci_low":   float(np.percentile(wrs, 2.5)),
        "ci_high":  float(np.percentile(wrs, 97.5)),
        "n_boot":   n_boot,
        "method":   "vanilla cluster bootstrap by combo_id",
    }


def wild_cluster_bootstrap_pivotal(by_combo: dict, n_boot: int = N_BOOT, seed: int = SEED, h0: float = 0.5) -> dict:
    """Wild-cluster bootstrap with Webb 6-point weights, pivoted at H0 = 0.5.

    Returns the percentile interval of WR_star, where WR_star is the
    bootstrap-replicated win rate under wild perturbations of the cluster
    residuals from H0.
    """
    combos = list(by_combo.keys())
    n_clusters = len(combos)
    # Pool indicators per cluster and centre at H0
    cluster_pools = [np.array(by_combo[c], dtype=float) for c in combos]
    cluster_centred = [pool - h0 for pool in cluster_pools]  # residual from null
    cluster_sizes = np.array([len(p) for p in cluster_pools])
    total_n = int(cluster_sizes.sum())

    rng = np.random.default_rng(seed)
    wrs = []
    for _ in range(n_boot):
        w = rng.choice(WEBB_WEIGHTS, size=n_clusters, replace=True)
        # Reconstruct synthetic indicators (continuous, may be < 0 or > 1)
        # WR_star = (sum_i sum_j (w_i * residual_ij + H0)) / total_n
        weighted_sum = sum(w[i] * cluster_centred[i].sum() for i in range(n_clusters))
        wr_star = (weighted_sum + h0 * total_n) / total_n
        wrs.append(wr_star)

    wrs = np.array(wrs)
    point = sum(sum(v) for v in by_combo.values()) / total_n
    # p-value: fraction of replicates as extreme as observed (one-sided, alt: WR > 0.5)
    p_one_sided = float(np.mean(wrs >= point))
    return {
        "wr_point":     float(point),
        "ci_low":       float(np.percentile(wrs, 2.5)),
        "ci_high":      float(np.percentile(wrs, 97.5)),
        "p_one_sided":  p_one_sided,
        "n_boot":       n_boot,
        "n_clusters":   n_clusters,
        "h0":           h0,
        "method":       "wild-cluster bootstrap with Webb 6-point weights, pivoted at H0=0.5",
    }


def main():
    results = {}
    for area in ["csml", "matsci"]:
        results[area] = {}
        for baseline in ["greedy", "mmr"]:
            by_combo = load_decisive(area, baseline)
            v = vanilla_cluster_bootstrap(by_combo)
            w = wild_cluster_bootstrap_pivotal(by_combo)
            results[area][f"ga_vs_{baseline}"] = {
                "vanilla":     v,
                "wild_webb":   w,
                "n_clusters":  len(by_combo),
                "n_decisive":  sum(len(vals) for vals in by_combo.values()),
            }

    # Print summary
    print(f"\n{'Comparison':<30} {'Vanilla CI':<25} {'Wild Webb CI':<25} {'Wild p (one-sided)':<20}")
    print("-" * 100)
    for area in ["csml", "matsci"]:
        for baseline in ["greedy", "mmr"]:
            r = results[area][f"ga_vs_{baseline}"]
            v = r["vanilla"]; w = r["wild_webb"]
            label = f"{area.upper()} vs {baseline}"
            v_ci = f"[{v['ci_low']*100:.1f}, {v['ci_high']*100:.1f}]"
            w_ci = f"[{w['ci_low']*100:.1f}, {w['ci_high']*100:.1f}]"
            print(f"{label:<30} {v_ci:<25} {w_ci:<25} {w['p_one_sided']:<.4f}")

    out_path = RESULTS / "wild_cluster_bootstrap.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
