"""Per-question features that predict GA win vs Greedy.

Tests features:
 1. Question length (words)
 2. Number of sub_aspects (from question decomposition)
 3. Answer Jaccard similarity (GA vs Greedy answers — low = distinct → judge has signal)
 4. Token count difference (GA - Greedy answer)
 5. GA chunks - Greedy chunks (plan composition difference)
 6. GA fitness delta (already in F6)

For each feature: compute logistic-style win-rate by quartile, plus Spearman ρ
to win indicator. Identify strongest predictors.
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, pointbiserialr

BASE = Path("/Users/cchac/Workspace/04_Postdoc/ICN2/gadmec")
RESULTS = BASE / "results"


def tokenize(text):
    return set(re.findall(r"\b\w+\b", text.lower()))


def jaccard(a, b):
    A, B = tokenize(a), tokenize(b)
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)


def build_features(area):
    pairs = [json.loads(l) for l in open(RESULTS / f"arxiv_{area}_pairs.jsonl")]
    judg = {json.loads(l)["q_idx"]: json.loads(l)
            for l in open(RESULTS / f"arxiv_{area}_judgments_api.jsonl")}

    rows = []
    for p in pairs:
        if p["q_idx"] not in judg:
            continue
        v = judg[p["q_idx"]]["ga_vs_greedy_verdict"]
        if v == "tie":
            continue
        ga_win = 1 if v == "ga" else 0

        # Identify which answer is GA's
        m = p["ga_vs_greedy"]["mapping"]
        if m["A"] == "ga":
            ans_ga, ans_greedy = p["ga_vs_greedy"]["answer_a"], p["ga_vs_greedy"]["answer_b"]
        else:
            ans_ga, ans_greedy = p["ga_vs_greedy"]["answer_b"], p["ga_vs_greedy"]["answer_a"]

        feat = {
            "q_idx": p["q_idx"],
            "regime": p.get("regime"),
            "combo_id": p.get("combo_id"),
            "ga_win": ga_win,
            "q_words": len(p["question"].split()),
            "n_subaspects": len(p.get("sub_aspects", [])),
            "ans_jaccard": jaccard(ans_ga, ans_greedy),
            "ans_token_diff": p["meta"]["ga_tokens"] - p["meta"]["greedy_tokens"],
            "chunks_diff": p["meta"]["ga_chunks"] - p["meta"]["greedy_chunks"],
            "fitness_delta": p["meta"]["fitness_end"] - p["meta"]["fitness_start"],
            "ans_ga_chars": len(ans_ga),
            "ans_greedy_chars": len(ans_greedy),
        }
        rows.append(feat)
    return rows


def wr_by_quartile(rows, feature_key):
    """Win rate by quartile of feature."""
    vals = np.array([r[feature_key] for r in rows])
    wins = np.array([r["ga_win"] for r in rows])
    if len(set(vals)) < 4:
        return None
    q1, q2, q3 = np.quantile(vals, [0.25, 0.5, 0.75])
    bins = {
        "Q1": vals <= q1,
        "Q2": (vals > q1) & (vals <= q2),
        "Q3": (vals > q2) & (vals <= q3),
        "Q4": vals > q3,
    }
    out = {}
    for label, mask in bins.items():
        n = int(mask.sum())
        w = int(wins[mask].sum())
        wr = w / n if n else 0
        out[label] = {"n": n, "wins": w, "wr": wr}
    return out, (q1, q2, q3)


def analyze_area(area):
    rows = build_features(area)
    print(f"\n=== {area.upper()} (n_decisive={len(rows)}) ===")
    print(f"GA win rate overall: {np.mean([r['ga_win'] for r in rows])*100:.1f}%\n")

    features = [
        "q_words", "n_subaspects", "ans_jaccard", "ans_token_diff",
        "chunks_diff", "fitness_delta", "ans_ga_chars",
    ]

    print(f"{'Feature':<20} {'Spearman ρ':>11} {'p':>8}   Quartile WRs")
    for f in features:
        vals = np.array([r[f] for r in rows])
        wins = np.array([r["ga_win"] for r in rows])
        if np.unique(vals).size < 2:
            continue
        rho, p = pointbiserialr(wins, vals)
        result = wr_by_quartile(rows, f)
        if result:
            buckets, _ = result
            wrs = " → ".join(f"{buckets[q]['wr']*100:.0f}%" for q in ["Q1","Q2","Q3","Q4"])
        else:
            wrs = "n/a"
        sig = " *" if p < 0.05 else ""
        print(f"{f:<20} {rho:>11.3f} {p:>8.3f}   {wrs}{sig}")

    return rows


def main():
    for area in ["csml", "matsci"]:
        analyze_area(area)


if __name__ == "__main__":
    main()
