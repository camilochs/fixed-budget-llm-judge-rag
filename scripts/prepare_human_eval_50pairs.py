"""Prepare stratified 50-pair blinded sample for director's spot-check.

Per preregistration addendum 2026-05-23:
  - 50 pairs matched to overall  GA-vs-Greedy distribution
  - Composition: 29 GA-decisive + 11 Greedy-decisive + 10 ties = 50
    (proportional to ~58/22/20 distribution; rounded to total 50)
  - Per-area stratification: 25 CSML + 25 MatSci

Outputs:
  docs/human_eval/data_50pairs.json — 50 blinded pairs (no judge verdict)
  docs/human_eval/ground_truth_50pairs.json — judge verdicts + mapping
    (NEVER shown to director until after their verdicts are recorded)

Usage:
    uv run python scripts/prepare_human_eval_50pairs.py
"""

import json
import random
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).parent.parent
RESULTS = BASE / "results"
OUT = BASE / "docs" / "human_eval"
OUT.mkdir(parents=True, exist_ok=True)

# Per-area composition.
#
#  actual distribution: GA=57.25%, Greedy=41.25%, Tie=1.5% per area (only 3 ties per area).
# Pre-reg addendum assumed ~20% ties; actual  tie rate is much lower.
# Documented as deviation entry 5 in docs/deviations.md.
#
# Revised composition: 14 GA + 8 Greedy + 3 ties per area = 25 → 50 total
# Matches actual  decisive distribution (58/42) with all 3 available ties per area.
N_GA_PER_AREA     = 14
N_GREEDY_PER_AREA = 8
N_TIES_PER_AREA   = 3
SEED              = 42


def load_pairs_and_judgments(area):
    pairs = [json.loads(l) for l in open(RESULTS / f"arxiv_{area}_pairs.jsonl")]
    judg = {json.loads(l)["q_idx"]: json.loads(l)
            for l in open(RESULTS / f"arxiv_{area}_judgments_api.jsonl")}
    return pairs, judg


def stratify(pairs, judg, n_ga, n_greedy, n_ties, seed):
    by_verdict = defaultdict(list)
    for p in pairs:
        if p["q_idx"] not in judg:
            continue
        v = judg[p["q_idx"]]["ga_vs_greedy_verdict"]
        by_verdict[v].append((p, judg[p["q_idx"]]))

    rng = random.Random(seed)
    sampled = []
    sampled += rng.sample(by_verdict.get("ga", []),     min(n_ga,     len(by_verdict.get("ga", []))))
    sampled += rng.sample(by_verdict.get("greedy", []), min(n_greedy, len(by_verdict.get("greedy", []))))
    sampled += rng.sample(by_verdict.get("tie", []),    min(n_ties,   len(by_verdict.get("tie", []))))
    rng.shuffle(sampled)
    return sampled


def main():
    blinded = []
    ground_truth = {}

    for area in ["csml", "matsci"]:
        pairs, judg = load_pairs_and_judgments(area)
        sample = stratify(pairs, judg,
                          N_GA_PER_AREA, N_GREEDY_PER_AREA, N_TIES_PER_AREA, SEED)
        n_per = {"ga": 0, "greedy": 0, "tie": 0}
        for p, j in sample:
            v = j["ga_vs_greedy_verdict"]
            n_per[v] = n_per.get(v, 0) + 1
            key = f"{area}_{p['q_idx']}"
            blinded.append({
                "key":          key,
                "area":         area,
                "q_idx":        p["q_idx"],
                "question":     p["question"],
                "sub_aspects":  p.get("sub_aspects", []),
                "answer_a":     p["ga_vs_greedy"]["answer_a"],
                "answer_b":     p["ga_vs_greedy"]["answer_b"],
            })
            ground_truth[key] = {
                "area":         area,
                "q_idx":        p["q_idx"],
                "combo_id":     p.get("combo_id"),
                "regime":       p.get("regime"),
                "mapping":      p["ga_vs_greedy"]["mapping"],
                "llm_verdict":  v,
            }
        print(f"{area}: sampled {len(sample)} (GA={n_per.get('ga',0)}, "
              f"Greedy={n_per.get('greedy',0)}, Tie={n_per.get('tie',0)})")

    # Final shuffle so areas are interleaved
    rng = random.Random(SEED + 1)
    rng.shuffle(blinded)

    out_data = OUT / "data_50pairs.json"
    out_gt   = OUT / "ground_truth_50pairs.json"
    with open(out_data, "w") as f:
        json.dump(blinded, f, indent=2, ensure_ascii=False)
    with open(out_gt, "w") as f:
        json.dump(ground_truth, f, indent=2, ensure_ascii=False)
    print(f"\n{len(blinded)} blinded pairs → {out_data}")
    print(f"Ground truth (DO NOT show director) → {out_gt}")

    # Generate stub director_verdicts file for them to fill in
    stub = {entry["key"]: {"verdict": "", "notes": ""} for entry in blinded}
    stub_path = OUT / "director_verdicts_50pairs_TEMPLATE.json"
    with open(stub_path, "w") as f:
        json.dump(stub, f, indent=2, ensure_ascii=False)
    print(f"Director template → {stub_path}")
    print("\nDirector: copy template → director_verdicts_50pairs.json, fill in verdicts (ga|greedy|tie).")


if __name__ == "__main__":
    main()
