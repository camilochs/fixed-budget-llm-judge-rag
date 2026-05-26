"""
Compute Cohen's kappa between human evaluator and LLM judge.

Usage:
  # From Google Sheets CSV export:
  python scripts/compute_kappa.py --results results/human_eval_csml_Camilo.csv

  # From downloaded JSON backup:
  python scripts/compute_kappa.py --results results/human_eval_csml_Camilo.json

  # Combine multiple files (e.g. two domains):
  python scripts/compute_kappa.py --results results/human_csml.json results/human_matsci.json
"""

import argparse
import json
import csv
from pathlib import Path

BASE = Path(__file__).parent.parent

try:
    from sklearn.metrics import cohen_kappa_score
except ImportError:
    print("ERROR: scikit-learn not found. Run: pip install scikit-learn")
    raise


def load_results(path: Path) -> list[dict]:
    """Load human evaluation results from JSON or CSV."""
    if path.suffix == ".json":
        with open(path) as f:
            return json.load(f)
    else:  # CSV from Google Sheets
        rows = []
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append({
                    "domain":    row["domain"],
                    "evaluator": row["evaluator"],
                    "q_idx":     int(row["q_idx"]),
                    "verdict":   row["verdict"],
                })
        return rows


def human_verdict_to_system(verdict: str, mapping: dict) -> str:
    """Convert 'A'/'B'/'tie' to 'ga'/'greedy'/'tie' using the pair mapping."""
    if verdict == "tie":
        return "tie"
    return mapping.get(verdict, "unknown")


def interpret_kappa(k: float) -> str:
    if k < 0:    return "less than chance"
    if k < 0.20: return "slight"
    if k < 0.40: return "fair"
    if k < 0.60: return "moderate"
    if k < 0.80: return "substantial"
    return "almost perfect"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", nargs="+", required=True,
                        help="Path(s) to human eval JSON or CSV file(s)")
    parser.add_argument("--ground-truth", default=None,
                        help="Path to ground_truth.json (default: docs/human_eval/ground_truth.json)")
    args = parser.parse_args()

    gt_path = Path(args.ground_truth) if args.ground_truth else BASE / "docs" / "human_eval" / "ground_truth.json"
    with open(gt_path) as f:
        ground_truth = json.load(f)

    # Merge all result files
    all_results = []
    for rpath in args.results:
        all_results.extend(load_results(Path(rpath)))

    # Group by domain
    by_domain: dict[str, list] = {}
    for r in all_results:
        by_domain.setdefault(r["domain"], []).append(r)

    print(f"\n{'Domain':<10} {'N':>4}  {'Kappa':>7}  {'Interpretation'}")
    print("-" * 50)

    for domain, rows in sorted(by_domain.items()):
        gt = ground_truth.get(domain, {})
        human_labels, llm_labels = [], []

        for r in rows:
            qid = str(r["q_idx"])
            if qid not in gt:
                continue
            entry = gt[qid]
            mapping = entry["mapping"]        # {"A": "ga", "B": "greedy"}
            llm_v   = entry["llm_verdict"]    # "ga" | "greedy" | "tie"

            human_v = human_verdict_to_system(r["verdict"], mapping)
            if human_v == "unknown" or llm_v == "unknown":
                continue

            human_labels.append(human_v)
            llm_labels.append(llm_v)

        if len(human_labels) < 2:
            print(f"{domain:<10} {'?':>4}  {'N/A':>7}  (not enough data)")
            continue

        k = cohen_kappa_score(human_labels, llm_labels)
        print(f"{domain:<10} {len(human_labels):>4}  {k:>7.3f}  {interpret_kappa(k)}")

    print()


if __name__ == "__main__":
    main()
