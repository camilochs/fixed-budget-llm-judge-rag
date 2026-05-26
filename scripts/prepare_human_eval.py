"""
Prepare blinded evaluation data for human annotators using corpus.

Stratified sample: 15 TOP + 15 NICHO per area = 30 pairs/area.
Outputs (in docs/human_eval/):
  data_csml.json     — 30 blinded pairs
  data_matsci.json   — 30 blinded pairs
  ground_truth.json  — LLM verdicts + mapping + combo_id + regime (NOT shown to evaluators)

Usage:
  python scripts/prepare_human_eval.py
"""

import json
import random
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).parent.parent
RESULTS = BASE / "results"
OUT = BASE / "docs" / "human_eval"
OUT.mkdir(parents=True, exist_ok=True)

DOMAINS = {
    "csml":   RESULTS / "arxiv_csml_pairs.jsonl",
    "matsci": RESULTS / "arxiv_matsci_pairs.jsonl",
}
JUDGMENTS = {
    "csml":   RESULTS / "arxiv_csml_judgments_api.jsonl",
    "matsci": RESULTS / "arxiv_matsci_judgments_api.jsonl",
}
N_TOP = 15
N_NICHO = 15
SEED = 42


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def load_llm_verdicts(domain):
    """Build {q_idx: verdict} from the  judgments file."""
    verdict_map = {}
    path = JUDGMENTS[domain]
    if not path.exists():
        return verdict_map
    with open(path) as f:
        for line in f:
            e = json.loads(line)
            verdict_map[e["q_idx"]] = {
                "ga_vs_greedy": e.get("ga_vs_greedy_verdict", "tie"),
                "ga_vs_mmr":    e.get("ga_vs_mmr_verdict", "tie"),
            }
    return verdict_map


def stratified_sample(pairs, n_top, n_nicho, seed):
    rng = random.Random(seed)
    by_regime = defaultdict(list)
    for p in pairs:
        by_regime[p.get("regime", "unknown")].append(p)
    sampled = []
    if "top" in by_regime:
        sampled += rng.sample(by_regime["top"], min(n_top, len(by_regime["top"])))
    if "nicho" in by_regime:
        sampled += rng.sample(by_regime["nicho"], min(n_nicho, len(by_regime["nicho"])))
    # Shuffle so TOP and NICHO are interleaved for the evaluator
    rng.shuffle(sampled)
    return sampled


def main():
    ground_truth = {}

    for domain, pairs_path in DOMAINS.items():
        pairs = load_jsonl(pairs_path)
        llm_verdicts = load_llm_verdicts(domain)

        sample = stratified_sample(pairs, N_TOP, N_NICHO, SEED)

        blinded, gt = [], {}
        for p in sample:
            q = p["q_idx"]
            comp = p["ga_vs_greedy"]
            blinded.append({
                "q_idx":       q,
                "question":    p["question"],
                "sub_aspects": p.get("sub_aspects", []),
                "answer_a":    comp["answer_a"],
                "answer_b":    comp["answer_b"],
            })
            gt[q] = {
                "combo_id":    p.get("combo_id"),
                "regime":      p.get("regime"),
                "mapping":     comp["mapping"],
                "llm_verdict": llm_verdicts.get(q, {}).get("ga_vs_greedy", "unknown").lower(),
            }

        with open(OUT / f"data_{domain}.json", "w") as f:
            json.dump(blinded, f, indent=2, ensure_ascii=False)
        n_top = sum(1 for v in gt.values() if v["regime"] == "top")
        n_nicho = sum(1 for v in gt.values() if v["regime"] == "nicho")
        print(f"{domain}: {len(blinded)} pairs ({n_top} top + {n_nicho} nicho) → data_{domain}.json")

        ground_truth[domain] = gt

    with open(OUT / "ground_truth.json", "w") as f:
        json.dump(ground_truth, f, indent=2, ensure_ascii=False)
    total = sum(len(v) for v in ground_truth.values())
    print(f"\nground_truth.json written ({total} entries total)")


if __name__ == "__main__":
    main()
