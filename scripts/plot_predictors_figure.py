"""Plot question-level predictors of GA win (replaces previous S2).

Shows GA win rate by quartile of:
 (a) GA answer length (strong universal predictor)
 (b) Answer Jaccard similarity (strong in CSML, weak in MatSci)

Saved to docs/figures/sup_s2_predictors.{pdf,png}
"""

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from figure_style import PALETTE, set_paper_style, save_pdf_png

BASE = Path("/Users/cchac/Workspace/04_Postdoc/ICN2/gadmec")
RESULTS = BASE / "results"
FIGS = BASE / "docs" / "figures"


def tokenize(text):
    return set(re.findall(r"\b\w+\b", text.lower()))


def jaccard(a, b):
    A, B = tokenize(a), tokenize(b)
    return len(A & B) / len(A | B) if (A or B) else 0.0


def build_features(area):
    pairs = [json.loads(l) for l in open(RESULTS / f"arxiv_{area}_pairs.jsonl")]
    judg = {json.loads(l)["q_idx"]: json.loads(l)
            for l in open(RESULTS / f"arxiv_{area}_judgments_api.jsonl")}
    rows = []
    for p in pairs:
        if p["q_idx"] not in judg: continue
        v = judg[p["q_idx"]]["ga_vs_greedy_verdict"]
        if v == "tie": continue
        m = p["ga_vs_greedy"]["mapping"]
        if m["A"] == "ga":
            ans_ga, ans_greedy = p["ga_vs_greedy"]["answer_a"], p["ga_vs_greedy"]["answer_b"]
        else:
            ans_ga, ans_greedy = p["ga_vs_greedy"]["answer_b"], p["ga_vs_greedy"]["answer_a"]
        rows.append({
            "ga_win": 1 if v == "ga" else 0,
            "ans_ga_chars": len(ans_ga),
            "ans_jaccard": jaccard(ans_ga, ans_greedy),
        })
    return rows


def wr_by_quartile(rows, key):
    vals = np.array([r[key] for r in rows])
    wins = np.array([r["ga_win"] for r in rows])
    q = np.quantile(vals, [0.25, 0.5, 0.75])
    bins = [vals <= q[0], (vals > q[0]) & (vals <= q[1]),
            (vals > q[1]) & (vals <= q[2]), vals > q[2]]
    return [wins[m].sum() / m.sum() for m in bins], [m.sum() for m in bins]


def main():
    set_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    quartile_labels = ["Q1\n(shortest)", "Q2", "Q3", "Q4\n(longest)"]
    x = np.arange(4)
    width = 0.36

    rows_csml = build_features("csml")
    rows_matsci = build_features("matsci")

    # === Panel 1: GA answer length ===
    ax = axes[0]
    wrs_csml, ns_csml = wr_by_quartile(rows_csml, "ans_ga_chars")
    wrs_matsci, ns_matsci = wr_by_quartile(rows_matsci, "ans_ga_chars")

    bars1 = ax.bar(x - width/2, [w*100 for w in wrs_csml], width,
                   color=PALETTE["GA"], edgecolor=PALETTE["ink"], linewidth=0.4,
                   label="CS/ML")
    bars2 = ax.bar(x + width/2, [w*100 for w in wrs_matsci], width,
                   color=PALETTE["GA"], edgecolor=PALETTE["ink"], linewidth=0.4,
                   alpha=0.55,
                   label="Materials Science")
    for i, (wr, n) in enumerate(zip(wrs_csml, ns_csml)):
        ax.text(x[i] - width/2, wr*100 + 1, f"{wr*100:.0f}", ha="center",
                fontsize=8, color=PALETTE["ink"])
    for i, (wr, n) in enumerate(zip(wrs_matsci, ns_matsci)):
        ax.text(x[i] + width/2, wr*100 + 1, f"{wr*100:.0f}", ha="center",
                fontsize=8, color=PALETTE["ink"])
    ax.axhline(50, color=PALETTE["mute"], linestyle=":", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(quartile_labels, fontsize=8)
    ax.set_ylabel("GA win rate vs Greedy (%)")
    ax.set_ylim(20, 90)
    ax.set_title("(a) by GA answer length", fontsize=10)
    ax.legend(loc="upper left", fontsize=8, frameon=False)

    # === Panel 2: Answer Jaccard ===
    ax = axes[1]
    rev_labels = ["Q1\n(most distinct)", "Q2", "Q3", "Q4\n(most similar)"]
    wrs_csml, _ = wr_by_quartile(rows_csml, "ans_jaccard")
    wrs_matsci, _ = wr_by_quartile(rows_matsci, "ans_jaccard")

    bars1 = ax.bar(x - width/2, [w*100 for w in wrs_csml], width,
                   color=PALETTE["GA"], edgecolor=PALETTE["ink"], linewidth=0.4,
                   label="CS/ML")
    bars2 = ax.bar(x + width/2, [w*100 for w in wrs_matsci], width,
                   color=PALETTE["GA"], edgecolor=PALETTE["ink"], linewidth=0.4,
                   alpha=0.55,
                   label="Materials Science")
    for i, wr in enumerate(wrs_csml):
        ax.text(x[i] - width/2, wr*100 + 1, f"{wr*100:.0f}", ha="center",
                fontsize=8, color=PALETTE["ink"])
    for i, wr in enumerate(wrs_matsci):
        ax.text(x[i] + width/2, wr*100 + 1, f"{wr*100:.0f}", ha="center",
                fontsize=8, color=PALETTE["ink"])
    ax.axhline(50, color=PALETTE["mute"], linestyle=":", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(rev_labels, fontsize=8)
    ax.set_ylabel("GA win rate vs Greedy (%)")
    ax.set_ylim(20, 90)
    ax.set_title("(b) by answer similarity (Jaccard)", fontsize=10)
    ax.legend(loc="upper right", fontsize=8, frameon=False)

    fig.suptitle("Question-level predictors of GA win rate", fontsize=11, y=1.02)
    fig.subplots_adjust(bottom=0.18, top=0.88)
    save_pdf_png(fig, FIGS / "sup_s2_predictors")
    print(f"✓ S2 predictors saved → {FIGS / 'sup_s2_predictors.pdf'}")


if __name__ == "__main__":
    main()
