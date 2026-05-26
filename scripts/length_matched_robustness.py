"""Length-matched robustness analysis for GA vs Greedy on .

Outputs comprehensive analysis (NOT a simple pass/fail):
  1. Bin sensitivity: WR at multiple bin widths (≤50, ≤100, ≤150, ≤200, ≤300, ≤400, all)
  2. Direction-within-bin: WR conditional on sign of small len_diff (does the judge prefer the marginally longer answer even within bin?)
  3. Answer-content slicing: within matched bin, slice by ans_jaccard quartile (low Jaccard = distinct content → composition signal isolated from length)
  4. Cluster bootstrap CI for the ≤200-char bin (pre-registered)

Decision rules (locked in preregistration_addendum_2026-05-23.md):
  - Pre-reg bin = ≤200 chars (because n_decisive ≥ 80 in both areas)
  - WR ≥55% in pre-reg bin → "PASS"
  - WR ∈ [50,55) → "ATTENUATED"
  - WR <50% → "FAIL"

Output: results/length_matched.json + console table

Usage:
    uv run python scripts/length_matched_robustness.py
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).parent.parent
RESULTS = BASE / "results"
SEED = 42
N_BOOT = 10_000
PREREG_BIN_CHARS = 200


def tokenize(text):
    return set(re.findall(r"\b\w+\b", text.lower()))


def jaccard(a, b):
    A, B = tokenize(a), tokenize(b)
    return len(A & B) / len(A | B) if (A or B) else 0.0


def load_data(area):
    pairs = [json.loads(l) for l in open(RESULTS / f"arxiv_{area}_pairs.jsonl")]
    judg = {json.loads(l)["q_idx"]: json.loads(l)
            for l in open(RESULTS / f"arxiv_{area}_judgments_api.jsonl")}
    return pairs, judg


def get_ga_and_greedy_answers(p):
    m = p["ga_vs_greedy"]["mapping"]
    if m["A"] == "ga":
        return p["ga_vs_greedy"]["answer_a"], p["ga_vs_greedy"]["answer_b"]
    return p["ga_vs_greedy"]["answer_b"], p["ga_vs_greedy"]["answer_a"]


def build_enriched(pairs, judg):
    rows = []
    for p in pairs:
        if p["q_idx"] not in judg:
            continue
        v = judg[p["q_idx"]]["ga_vs_greedy_verdict"]
        ans_ga, ans_greedy = get_ga_and_greedy_answers(p)
        rows.append({
            "q_idx": p["q_idx"],
            "combo_id": p.get("combo_id"),
            "regime": p.get("regime"),
            "verdict": v,
            "len_ga": len(ans_ga),
            "len_greedy": len(ans_greedy),
            "len_diff_signed": len(ans_ga) - len(ans_greedy),
            "abs_diff": abs(len(ans_ga) - len(ans_greedy)),
            "ans_jaccard": jaccard(ans_ga, ans_greedy),
        })
    return rows


def cluster_bootstrap_wr(rows, seed=SEED, n_boot=N_BOOT):
    """Cluster bootstrap by combo_id. WR over decisive cases."""
    by_combo = defaultdict(list)
    for r in rows:
        by_combo[r["combo_id"]].append(r["verdict"])
    combos = list(by_combo.keys())
    if not combos:
        return None
    rng = np.random.default_rng(seed)
    wrs = []
    for _ in range(n_boot):
        sampled = rng.choice(len(combos), size=len(combos), replace=True)
        ga, base = 0, 0
        for ci in sampled:
            for v in by_combo[combos[ci]]:
                if v == "ga": ga += 1
                elif v == "greedy": base += 1
        if ga + base > 0:
            wrs.append(ga / (ga + base))
    wrs = np.array(wrs)
    n_ga = sum(1 for r in rows if r["verdict"] == "ga")
    n_gr = sum(1 for r in rows if r["verdict"] == "greedy")
    n_tie = sum(1 for r in rows if r["verdict"] == "tie")
    n_dec = n_ga + n_gr
    return {
        "wr_point": (n_ga / n_dec) if n_dec else None,
        "wr_ci_low": float(np.percentile(wrs, 2.5)) if len(wrs) else None,
        "wr_ci_high": float(np.percentile(wrs, 97.5)) if len(wrs) else None,
        "n_pairs": len(rows),
        "n_decisive": n_dec,
        "n_ga": n_ga,
        "n_greedy": n_gr,
        "n_tie": n_tie,
        "n_combos": len(combos),
    }


def simple_wr(rows):
    n_ga = sum(1 for r in rows if r["verdict"] == "ga")
    n_gr = sum(1 for r in rows if r["verdict"] == "greedy")
    n_dec = n_ga + n_gr
    return {"wr": (n_ga / n_dec * 100) if n_dec else None,
            "n_pairs": len(rows), "n_dec": n_dec, "n_ga": n_ga, "n_greedy": n_gr}


def bin_sensitivity(rows, widths=(50, 100, 150, 200, 300, 400, 9999)):
    out = []
    for w in widths:
        sub = [r for r in rows if r["abs_diff"] <= w and r["verdict"] != "tie"]
        s = simple_wr(sub)
        out.append({"bin_width": w if w < 9999 else "all", **s})
    return out


def direction_in_bin(rows, bin_width=PREREG_BIN_CHARS):
    in_bin = [r for r in rows if r["abs_diff"] <= bin_width and r["verdict"] != "tie"]
    ga_longer = [r for r in in_bin if r["len_diff_signed"] > 0]
    gr_longer = [r for r in in_bin if r["len_diff_signed"] < 0]
    equal     = [r for r in in_bin if r["len_diff_signed"] == 0]
    return {
        "bin_width": bin_width,
        "ga_longer":  simple_wr(ga_longer),
        "gr_longer":  simple_wr(gr_longer),
        "equal":      simple_wr(equal),
    }


def jaccard_slices(rows, bin_width=PREREG_BIN_CHARS):
    in_bin = [r for r in rows if r["abs_diff"] <= bin_width and r["verdict"] != "tie"]
    if not in_bin:
        return []
    in_bin.sort(key=lambda r: r["ans_jaccard"])
    n = len(in_bin)
    quartiles = [in_bin[i*n//4:(i+1)*n//4] for i in range(4)]
    out = []
    for i, q in enumerate(quartiles, 1):
        if not q:
            continue
        s = simple_wr(q)
        out.append({
            "quartile": i,
            "jacc_low": q[0]["ans_jaccard"],
            "jacc_high": q[-1]["ans_jaccard"],
            "label": "most distinct" if i == 1 else "most similar" if i == 4 else "",
            **s,
        })
    return out


def main():
    full = {}
    for area in ["csml", "matsci"]:
        pairs, judg = load_data(area)
        rows = build_enriched(pairs, judg)
        full[area] = {
            "bin_sensitivity": bin_sensitivity(rows),
            "direction_in_bin": direction_in_bin(rows, PREREG_BIN_CHARS),
            "jaccard_slices": jaccard_slices(rows, PREREG_BIN_CHARS),
            "prereg_bootstrap_in_bin": cluster_bootstrap_wr(
                [r for r in rows if r["abs_diff"] <= PREREG_BIN_CHARS]),
            "prereg_bootstrap_out_of_bin": cluster_bootstrap_wr(
                [r for r in rows if r["abs_diff"] >  PREREG_BIN_CHARS]),
            "prereg_bootstrap_all": cluster_bootstrap_wr(rows),
        }

    # Console summary
    for area in ["csml", "matsci"]:
        d = full[area]
        print(f"\n=== {area.upper()} ===")
        print("\nBin sensitivity (no bootstrap):")
        print(f"  {'width':<10} {'n':<5} {'n_dec':<6} {'GA wins':<8} {'WR':<8}")
        for b in d["bin_sensitivity"]:
            mark = " ←pre-reg" if b["bin_width"] == PREREG_BIN_CHARS else ""
            print(f"  ≤{str(b['bin_width']):<8} {b['n_pairs']:<5} {b['n_dec']:<6} {b['n_ga']:<8} {b['wr']:.1f}%{mark}")

        print(f"\nDirection within pre-reg bin (≤{PREREG_BIN_CHARS} chars):")
        d2 = d["direction_in_bin"]
        for key, lab in [("ga_longer", "GA ligeramente más larga"),
                          ("gr_longer", "Greedy ligeramente más larga"),
                          ("equal",     "Igual longitud")]:
            s = d2[key]
            if s["wr"] is not None:
                print(f"  {lab:<32} n={s['n_dec']:3d}  GA WR={s['wr']:.1f}%")

        print(f"\nWithin pre-reg bin, sliced by answer-Jaccard quartile:")
        for q in d["jaccard_slices"]:
            label = q["label"] or " "
            print(f"  Q{q['quartile']} Jacc [{q['jacc_low']:.2f}, {q['jacc_high']:.2f}] "
                  f"{label:<14} n={q['n_dec']:3d}  GA WR={q['wr']:.1f}%")

        print(f"\nCluster-bootstrap CI for pre-reg bin (≤{PREREG_BIN_CHARS}):")
        b = d["prereg_bootstrap_in_bin"]
        if b and b["wr_point"] is not None:
            print(f"  In-bin:     WR={b['wr_point']*100:.1f}% "
                  f"[{b['wr_ci_low']*100:.1f}, {b['wr_ci_high']*100:.1f}]  "
                  f"n_dec={b['n_decisive']}")
        b = d["prereg_bootstrap_out_of_bin"]
        if b and b["wr_point"] is not None:
            print(f"  Out-of-bin: WR={b['wr_point']*100:.1f}% "
                  f"[{b['wr_ci_low']*100:.1f}, {b['wr_ci_high']*100:.1f}]  "
                  f"n_dec={b['n_decisive']}")
        b = d["prereg_bootstrap_all"]
        if b and b["wr_point"] is not None:
            print(f"  All pairs:  WR={b['wr_point']*100:.1f}% "
                  f"[{b['wr_ci_low']*100:.1f}, {b['wr_ci_high']*100:.1f}]  "
                  f"n_dec={b['n_decisive']}")

    out_path = RESULTS / "length_matched.json"
    with open(out_path, "w") as f:
        json.dump(full, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
