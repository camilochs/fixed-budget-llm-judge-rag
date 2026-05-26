"""Orchestrate agent-based judging for MultiHop-RAG experiment.

This script prepares batches for agent judging and aggregates results.
The actual judging is done by Opus agents IN CONVERSATION (not API).

Usage:
1. Run this script to prepare batches: python scripts/judge_multihop.py prepare
2. Judge each batch using Opus agent (in Claude Code conversation)
3. Run this script to aggregate: python scripts/judge_multihop.py aggregate
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

PAIRS_PATH = Path("results/multihop_pairs.jsonl")
BATCHES_DIR = Path("results/multihop_judge_batches")
JUDGMENTS_DIR = Path("results/multihop_judgments")
RESULTS_PATH = Path("results/multihop_judge_results.json")

BATCH_SIZE = 25


def prepare_batches():
    """Split pairs into batches for agent judging."""
    pairs = []
    with open(PAIRS_PATH) as f:
        for line in f:
            pairs.append(json.loads(line))

    BATCHES_DIR.mkdir(parents=True, exist_ok=True)

    n_batches = (len(pairs) + BATCH_SIZE - 1) // BATCH_SIZE
    for i in range(n_batches):
        batch = pairs[i * BATCH_SIZE : (i + 1) * BATCH_SIZE]
        batch_path = BATCHES_DIR / f"batch_{i+1}.json"
        with open(batch_path, "w") as f:
            json.dump(batch, f, ensure_ascii=False, indent=2)
        print(f"Batch {i+1}: {len(batch)} pairs -> {batch_path}")

    print(f"\nTotal: {len(pairs)} pairs in {n_batches} batches of {BATCH_SIZE}")
    print(f"\nNext: judge each batch using Opus agent in conversation.")
    print(f"Output format per judgment: {{q_idx, ga_vs_greedy_verdict, ga_vs_mmr_verdict}}")
    print(f"Verdicts: 'ga', 'greedy', 'mmr', or 'TIE'")
    print(f"Save judgments to: {JUDGMENTS_DIR}/judgments_batch_N.jsonl")


def aggregate():
    """Aggregate all judgment batches into final results."""
    JUDGMENTS_DIR.mkdir(parents=True, exist_ok=True)

    all_judgments = []
    for jf in sorted(JUDGMENTS_DIR.glob("judgments_batch_*.jsonl")):
        with open(jf) as f:
            for line in f:
                line = line.strip()
                if line:
                    all_judgments.append(json.loads(line))

    if not all_judgments:
        print("No judgment files found in", JUDGMENTS_DIR)
        return

    print(f"Loaded {len(all_judgments)} judgments")

    ga_vs_greedy = {"ga": 0, "greedy": 0, "tie": 0}
    ga_vs_mmr = {"ga": 0, "mmr": 0, "tie": 0}

    ga_vs_greedy_by_type = {}
    ga_vs_mmr_by_type = {}

    pairs = []
    with open(PAIRS_PATH) as f:
        for line in f:
            pairs.append(json.loads(line))
    q_type_map = {p["q_idx"]: p.get("question_type", "unknown") for p in pairs}

    for j in all_judgments:
        q_idx = j["q_idx"]
        q_type = q_type_map.get(q_idx, "unknown")

        v1 = j["ga_vs_greedy_verdict"].lower().strip()
        if v1 == "tie":
            ga_vs_greedy["tie"] += 1
        elif v1 == "ga":
            ga_vs_greedy["ga"] += 1
        else:
            ga_vs_greedy["greedy"] += 1

        v2 = j["ga_vs_mmr_verdict"].lower().strip()
        if v2 == "tie":
            ga_vs_mmr["tie"] += 1
        elif v2 == "ga":
            ga_vs_mmr["ga"] += 1
        else:
            ga_vs_mmr["mmr"] += 1

        if q_type not in ga_vs_greedy_by_type:
            ga_vs_greedy_by_type[q_type] = {"ga": 0, "greedy": 0, "tie": 0}
            ga_vs_mmr_by_type[q_type] = {"ga": 0, "mmr": 0, "tie": 0}

        if v1 == "tie":
            ga_vs_greedy_by_type[q_type]["tie"] += 1
        elif v1 == "ga":
            ga_vs_greedy_by_type[q_type]["ga"] += 1
        else:
            ga_vs_greedy_by_type[q_type]["greedy"] += 1

        if v2 == "tie":
            ga_vs_mmr_by_type[q_type]["tie"] += 1
        elif v2 == "ga":
            ga_vs_mmr_by_type[q_type]["ga"] += 1
        else:
            ga_vs_mmr_by_type[q_type]["mmr"] += 1

    decisive_greedy = ga_vs_greedy["ga"] + ga_vs_greedy["greedy"]
    decisive_mmr = ga_vs_mmr["ga"] + ga_vs_mmr["mmr"]

    wr_greedy = ga_vs_greedy["ga"] / decisive_greedy if decisive_greedy > 0 else 0
    wr_mmr = ga_vs_mmr["ga"] / decisive_mmr if decisive_mmr > 0 else 0

    p_greedy = binomtest(ga_vs_greedy["ga"], decisive_greedy, 0.5, alternative="two-sided").pvalue if decisive_greedy > 0 else 1.0
    p_mmr = binomtest(ga_vs_mmr["ga"], decisive_mmr, 0.5, alternative="two-sided").pvalue if decisive_mmr > 0 else 1.0

    ci_greedy = binomtest(ga_vs_greedy["ga"], decisive_greedy, 0.5).proportion_ci(confidence_level=0.95) if decisive_greedy > 0 else (0, 0)
    ci_mmr = binomtest(ga_vs_mmr["ga"], decisive_mmr, 0.5).proportion_ci(confidence_level=0.95) if decisive_mmr > 0 else (0, 0)

    total = len(all_judgments)
    tie_rate_greedy = ga_vs_greedy["tie"] / total if total > 0 else 0
    tie_rate_mmr = ga_vs_mmr["tie"] / total if total > 0 else 0

    results = {
        "ga_vs_greedy": {
            "ga_wins": ga_vs_greedy["ga"],
            "greedy_wins": ga_vs_greedy["greedy"],
            "ties": ga_vs_greedy["tie"],
            "total": total,
            "decisive_cases": decisive_greedy,
            "ga_win_rate_excluding_ties": round(wr_greedy, 4),
            "tie_rate": round(tie_rate_greedy, 4),
            "binomial_p_value": p_greedy,
            "ci_95": [round(ci_greedy.low, 4), round(ci_greedy.high, 4)],
        },
        "ga_vs_mmr": {
            "ga_wins": ga_vs_mmr["ga"],
            "mmr_wins": ga_vs_mmr["mmr"],
            "ties": ga_vs_mmr["tie"],
            "total": total,
            "decisive_cases": decisive_mmr,
            "ga_win_rate_excluding_ties": round(wr_mmr, 4),
            "tie_rate": round(tie_rate_mmr, 4),
            "binomial_p_value": p_mmr,
            "ci_95": [round(ci_mmr.low, 4), round(ci_mmr.high, 4)],
        },
        "by_query_type": {
            "ga_vs_greedy": ga_vs_greedy_by_type,
            "ga_vs_mmr": ga_vs_mmr_by_type,
        },
        "bonferroni_alpha": 0.025,
        "judge": "opus-4.6-agent-in-conversation",
        "prompt": "GADMEC_JUDGE_PROMPT (holistic)",
        "n_judgments": total,
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print("MULTIHOP-RAG JUDGE RESULTS")
    print(f"{'='*60}")
    print(f"\nGA vs Greedy:")
    print(f"  GA wins: {ga_vs_greedy['ga']}, Greedy wins: {ga_vs_greedy['greedy']}, Ties: {ga_vs_greedy['tie']}")
    print(f"  Win rate (excl ties): {wr_greedy:.1%} ({decisive_greedy} decisive)")
    print(f"  Tie rate: {tie_rate_greedy:.1%}")
    print(f"  p-value: {p_greedy:.6f} (Bonferroni alpha=0.025)")
    print(f"  95% CI: [{ci_greedy.low:.4f}, {ci_greedy.high:.4f}]")
    sig_greedy = "SIGNIFICANT" if p_greedy < 0.025 else "NOT SIGNIFICANT"
    print(f"  Verdict: {sig_greedy}")

    print(f"\nGA vs MMR:")
    print(f"  GA wins: {ga_vs_mmr['ga']}, MMR wins: {ga_vs_mmr['mmr']}, Ties: {ga_vs_mmr['tie']}")
    print(f"  Win rate (excl ties): {wr_mmr:.1%} ({decisive_mmr} decisive)")
    print(f"  Tie rate: {tie_rate_mmr:.1%}")
    print(f"  p-value: {p_mmr:.6f} (Bonferroni alpha=0.025)")
    print(f"  95% CI: [{ci_mmr.low:.4f}, {ci_mmr.high:.4f}]")
    sig_mmr = "SIGNIFICANT" if p_mmr < 0.025 else "NOT SIGNIFICANT"
    print(f"  Verdict: {sig_mmr}")

    print(f"\nBy query type (descriptive):")
    for qt in sorted(ga_vs_greedy_by_type.keys()):
        g = ga_vs_greedy_by_type[qt]
        m = ga_vs_mmr_by_type[qt]
        d_g = g["ga"] + g["greedy"]
        d_m = m["ga"] + m["mmr"]
        wr_g = g["ga"] / d_g if d_g > 0 else 0
        wr_m = m["ga"] / d_m if d_m > 0 else 0
        print(f"  {qt}: vs_greedy={wr_g:.1%} ({d_g}d), vs_mmr={wr_m:.1%} ({d_m}d)")

    print(f"\nSanity checks:")
    if tie_rate_greedy < 0.20:
        print(f"  WARNING: Tie rate vs greedy ({tie_rate_greedy:.1%}) is below 20% — possible forced-choice behavior")
    else:
        print(f"  OK: Tie rate vs greedy ({tie_rate_greedy:.1%}) is in expected range")
    if tie_rate_mmr < 0.20:
        print(f"  WARNING: Tie rate vs MMR ({tie_rate_mmr:.1%}) is below 20% — possible forced-choice behavior")
    else:
        print(f"  OK: Tie rate vs MMR ({tie_rate_mmr:.1%}) is in expected range")

    print(f"\nSaved to {RESULTS_PATH}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/judge_multihop.py [prepare|aggregate]")
        sys.exit(1)

    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare_batches()
    elif cmd == "aggregate":
        aggregate()
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)
