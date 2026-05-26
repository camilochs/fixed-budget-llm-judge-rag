"""Compute Gwet's AC1 + Cohen's kappa on director's 50-pair spot-check.

Expects:
  docs/human_eval/director_verdicts_50pairs.json — director's verdicts
    {q_idx: {"verdict": "ga"|"greedy"|"tie", "notes": "..."}, ...}

  docs/human_eval/ground_truth_50pairs.json — produced by
    scripts/prepare_human_eval_50pairs.py, contains the Opus 4.7 verdicts
    for the same 50 pairs.

Outputs:
  results/agreement_ac1.json — AC1, kappa, disagreement breakdown 3x3,
  CI via bootstrap (1000 resamples).
  Plus position-symmetry audit if available.

Usage:
    uv run python scripts/compute_ac1.py
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).parent.parent
RESULTS = BASE / "results"
HE = BASE / "docs" / "human_eval"

CATEGORIES = ["ga", "tie", "greedy"]
N_BOOT = 1000
SEED = 42


def gwet_ac1(rater1, rater2, categories=CATEGORIES):
    """Gwet's AC1 for two raters, k categories.

    AC1 = (p_a - p_e) / (1 - p_e)
    where p_e = sum_k pi_k * (1 - pi_k) / (k - 1)
    and pi_k is the average proportion of category k across both raters.
    """
    n = len(rater1)
    assert n == len(rater2), "raters must have same length"
    if n == 0:
        return None
    k = len(categories)
    # Observed agreement
    p_a = sum(1 for r1, r2 in zip(rater1, rater2) if r1 == r2) / n
    # Marginal proportions, averaged across raters
    pi = []
    for cat in categories:
        pi_k = (rater1.count(cat) + rater2.count(cat)) / (2 * n)
        pi.append(pi_k)
    # Chance agreement under AC1 model
    p_e = sum(p * (1 - p) for p in pi) / (k - 1)
    if 1 - p_e == 0:
        return 1.0
    return (p_a - p_e) / (1 - p_e)


def cohen_kappa(rater1, rater2, categories=CATEGORIES):
    """Cohen's kappa: standard agreement statistic (for reference, not primary)."""
    n = len(rater1)
    if n == 0:
        return None
    p_a = sum(1 for r1, r2 in zip(rater1, rater2) if r1 == r2) / n
    # Marginals
    m1 = Counter(rater1); m2 = Counter(rater2)
    p_e = sum((m1.get(c, 0) / n) * (m2.get(c, 0) / n) for c in categories)
    if 1 - p_e == 0:
        return 1.0
    return (p_a - p_e) / (1 - p_e)


def bootstrap_ci(rater1, rater2, stat_fn, n_boot=N_BOOT, seed=SEED):
    n = len(rater1)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        r1 = [rater1[i] for i in idx]
        r2 = [rater2[i] for i in idx]
        s = stat_fn(r1, r2)
        if s is not None:
            stats.append(s)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def confusion_3x3(rater1, rater2, categories=CATEGORIES):
    """3x3 confusion matrix; rows = rater1 (judge), cols = rater2 (director)."""
    mat = [[0]*3 for _ in range(3)]
    for r1, r2 in zip(rater1, rater2):
        i = categories.index(r1)
        j = categories.index(r2)
        mat[i][j] += 1
    return mat


def main():
    dir_path = HE / "director_verdicts_50pairs.json"
    gt_path = HE / "ground_truth_50pairs.json"

    if not dir_path.exists() or not gt_path.exists():
        print(f"Missing inputs. Expected:")
        print(f"  {dir_path}")
        print(f"  {gt_path}")
        return

    director = json.load(open(dir_path))
    gt = json.load(open(gt_path))

    rater_judge = []
    rater_director = []
    by_regime = defaultdict(list)
    skipped = 0
    for q_idx_str, entry in gt.items():
        q_idx = int(q_idx_str) if q_idx_str.isdigit() else q_idx_str
        key = q_idx_str
        if key not in director:
            skipped += 1
            continue
        judge_v = entry["llm_verdict"]
        dir_v = director[key]["verdict"]
        if judge_v not in CATEGORIES or dir_v not in CATEGORIES:
            skipped += 1
            continue
        rater_judge.append(judge_v)
        rater_director.append(dir_v)
        regime = entry.get("regime", "unknown")
        by_regime[regime].append((judge_v, dir_v))

    n = len(rater_judge)
    print(f"\n=== Agreement: Opus 4.7 (judge) vs Director (n={n}, skipped={skipped}) ===")

    ac1 = gwet_ac1(rater_judge, rater_director)
    kappa = cohen_kappa(rater_judge, rater_director)
    raw = sum(1 for a, b in zip(rater_judge, rater_director) if a == b) / n
    ac1_lo, ac1_hi = bootstrap_ci(rater_judge, rater_director, gwet_ac1)
    kappa_lo, kappa_hi = bootstrap_ci(rater_judge, rater_director, cohen_kappa)

    print(f"Raw agreement: {raw*100:.1f}%")
    print(f"Gwet's AC1:    {ac1:.3f}  [95% CI {ac1_lo:.3f}, {ac1_hi:.3f}]   ← primary")
    print(f"Cohen's κ:     {kappa:.3f}  [95% CI {kappa_lo:.3f}, {kappa_hi:.3f}]   (reference)")

    print(f"\n3x3 Confusion matrix (rows = judge, cols = director):")
    mat = confusion_3x3(rater_judge, rater_director)
    print(f"            director→ ga   tie  greedy")
    for i, cat in enumerate(CATEGORIES):
        print(f"  judge: {cat:7s} {mat[i][0]:3d}   {mat[i][1]:3d}   {mat[i][2]:3d}")

    # Decisive-only AC1 (drop ties from both)
    dec_idx = [i for i in range(n) if rater_judge[i] != "tie" and rater_director[i] != "tie"]
    if dec_idx:
        rj_dec = [rater_judge[i] for i in dec_idx]
        rd_dec = [rater_director[i] for i in dec_idx]
        ac1_dec = gwet_ac1(rj_dec, rd_dec)
        print(f"\nDecisive-only AC1 (n={len(dec_idx)}): {ac1_dec:.3f}")

    out = {
        "n": n,
        "skipped": skipped,
        "raw_agreement": raw,
        "ac1": ac1,
        "ac1_ci": [ac1_lo, ac1_hi],
        "kappa": kappa,
        "kappa_ci": [kappa_lo, kappa_hi],
        "confusion_matrix": {
            "rows_judge_cols_director": mat,
            "category_order": CATEGORIES,
        },
        "by_regime": {
            regime: {
                "n": len(pairs),
                "raw": sum(1 for a, b in pairs if a == b) / len(pairs) if pairs else None,
            } for regime, pairs in by_regime.items()
        },
    }
    out_path = RESULTS / "agreement_ac1.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
