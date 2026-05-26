"""Position bias check: re-judge 50 pairs with answer A/B swapped.

If the API judge has no position bias, swapping A/B should produce the
mirror verdict (A→B, B→A, TIE→TIE). Flip rate measures inconsistency.

Usage: python scripts/judge_position_bias.py [--n 50] [--corpus csml]

Target: flip rate ≤10% (acceptable), ≤5% (good), >15% (reject prompt).
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import anthropic
from dotenv import load_dotenv

# Allow `import scripts.judge_v2_api`
sys.path.insert(0, str(Path(__file__).parent.parent))

from gadmec.judge_prompt import GADMEC_JUDGE_PROMPT
from scripts.judge_v2_api import judge


BASE = Path(__file__).parent.parent
RESULTS = BASE / "results"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--corpus", default="csml", choices=["csml", "matsci"])
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    load_dotenv()
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    pairs_path = RESULTS / f"arxiv_{args.corpus}_v2_pairs.jsonl"
    pairs = []
    with open(pairs_path) as f:
        for line in f:
            pairs.append(json.loads(line))

    rng = random.Random(args.seed)
    sample = rng.sample(pairs, min(args.n, len(pairs)))
    print(f"Position bias check on N={len(sample)} pairs ({args.corpus})\n")

    # Mirror map: A↔B, TIE→TIE
    mirror = {"A": "B", "B": "A", "TIE": "TIE"}

    flips = {"greedy": 0, "mmr": 0}
    consistent = {"greedy": 0, "mmr": 0}
    parse_errors = 0
    rows = []

    for i, p in enumerate(sample, 1):
        # Original judgment
        v_g_orig, _ = judge(client, p["question"], p["ga_vs_greedy"]["answer_a"], p["ga_vs_greedy"]["answer_b"])
        v_m_orig, _ = judge(client, p["question"], p["ga_vs_mmr"]["answer_a"], p["ga_vs_mmr"]["answer_b"])

        # Swapped (A and B exchanged)
        v_g_swap, _ = judge(client, p["question"], p["ga_vs_greedy"]["answer_b"], p["ga_vs_greedy"]["answer_a"])
        v_m_swap, _ = judge(client, p["question"], p["ga_vs_mmr"]["answer_b"], p["ga_vs_mmr"]["answer_a"])

        if "PARSE_ERROR" in (v_g_orig, v_m_orig, v_g_swap, v_m_swap):
            parse_errors += 1
            continue

        # Consistent if swap produces mirror verdict
        if mirror.get(v_g_orig) == v_g_swap:
            consistent["greedy"] += 1
        else:
            flips["greedy"] += 1
        if mirror.get(v_m_orig) == v_m_swap:
            consistent["mmr"] += 1
        else:
            flips["mmr"] += 1

        rows.append({
            "q_idx": p["q_idx"],
            "greedy_orig": v_g_orig, "greedy_swap": v_g_swap, "greedy_consistent": mirror.get(v_g_orig) == v_g_swap,
            "mmr_orig": v_m_orig, "mmr_swap": v_m_swap, "mmr_consistent": mirror.get(v_m_orig) == v_m_swap,
        })

        if i % 10 == 0:
            n_done = i - parse_errors
            if n_done > 0:
                fr_g = flips["greedy"] / n_done * 100
                fr_m = flips["mmr"] / n_done * 100
                print(f"  [{i}/{len(sample)}] flip rate — greedy: {fr_g:.1f}%, mmr: {fr_m:.1f}%, parse_errors: {parse_errors}", flush=True)

    n_done = len(rows)
    fr_g = flips["greedy"] / n_done * 100 if n_done else 0
    fr_m = flips["mmr"] / n_done * 100 if n_done else 0

    print(f"\n=== Position bias result (N={n_done}) ===")
    print(f"GA vs Greedy: {flips['greedy']} flips / {n_done} = {fr_g:.1f}%")
    print(f"GA vs MMR:    {flips['mmr']} flips / {n_done} = {fr_m:.1f}%")
    print(f"Parse errors: {parse_errors}")

    avg_flip = (fr_g + fr_m) / 2
    if avg_flip <= 5:
        print(f"\n✅ GOOD (avg {avg_flip:.1f}% ≤ 5%) — judge is position-stable")
    elif avg_flip <= 10:
        print(f"\n✅ ACCEPTABLE (avg {avg_flip:.1f}% ≤ 10%) — minor position effect, defensible")
    elif avg_flip <= 15:
        print(f"\n⚠️  MARGINAL (avg {avg_flip:.1f}% in [10%, 15%]) — consider two-pass swap protocol")
    else:
        print(f"\n❌ REJECT (avg {avg_flip:.1f}% > 15%) — strong position bias, prompt needs revision")

    out_path = RESULTS / f"position_bias_{args.corpus}.json"
    with open(out_path, "w") as f:
        json.dump({
            "corpus": args.corpus,
            "n": n_done,
            "flips": flips,
            "flip_rate_greedy": fr_g,
            "flip_rate_mmr": fr_m,
            "parse_errors": parse_errors,
            "rows": rows,
        }, f, indent=2)
    print(f"\nSaved log to {out_path}")


if __name__ == "__main__":
    main()
