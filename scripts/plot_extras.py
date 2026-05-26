"""Plot the new figures for EMNLP draft +extras:
  F7 — Main results bars (3 blocks): primary, BM25, ablations
  F8 — Length-matched bin sensitivity sweep
  F9 — Jaccard slicing within matched bin (with cosine alt-spec)

Run after Fase 2 results exist (results/all_bootstrap.json, length_matched.json, length_matched_robustness_alt_specs.json).
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from figure_style import PALETTE, set_paper_style, save_pdf_png

BASE = Path("/Users/cchac/Workspace/04_Postdoc/ICN2/gadmec")
RESULTS = BASE / "results"
FIGS = BASE / "docs" / "figures"


def fig7_main_results():
    """Clean dotplot-style figure with CIs as error bars and two-domain markers.
    Consistent palette, no text-on-bar overlap, methodologically clear blocks.
    """
    set_paper_style()
    with open(RESULTS / "all_bootstrap.json") as f:
        boot = json.load(f)

    rows = [
        ("GADMEC vs Greedy",          "ga_vs_greedy_PRIMARY",                "Primary"),
        ("GADMEC vs MMR",             "ga_vs_mmr_PRIMARY",                   "Primary"),
        ("GADMEC vs BM25",            "ga_vs_bm25",                          "BM25 baseline"),
        ("Random fitness vs Greedy",    "ablation_random_fitness_vs_greedy",   "Ablations"),
        ("No sub-aspect vs Greedy",     "ablation_no_subaspect_vs_greedy",     "Ablations"),
        ("Hybrid vs Greedy",          "hybrid_vs_greedy",                    "Hybrid (ζ=0.3)"),
        ("Hybrid vs BM25",            "hybrid_vs_bm25",                      "Hybrid (ζ=0.3)"),
        ("Hybrid vs GADMEC (pure sem.)", "hybrid_vs_ga",                     "Hybrid (ζ=0.3)"),
    ]

    GA_SLATE   = PALETTE["GA"]
    HYBRID_C   = "#0d8b95"     # Dark Teal — distinct but harmonious with palette
    LOSS_C     = PALETTE["mute"]

    fig, ax = plt.subplots(figsize=(7.0, 6.5))
    n_rows = len(rows)
    y_main = list(range(n_rows, 0, -1))  # one row per comparison

    for i, (label, key, block) in enumerate(rows):
        y = y_main[i]
        for area, dx, mk in [("csml", -0.18, "o"), ("matsci", 0.18, "^")]:
            r = boot[area][key]
            wr = r["wr_point"] * 100
            lo = r["ci_low"] * 100
            hi = r["ci_high"] * 100
            if block == "Hybrid (ζ=0.3)":
                facecolor = HYBRID_C if wr >= 50 else LOSS_C
            else:
                facecolor = GA_SLATE if wr >= 50 else LOSS_C
            ax.errorbar(wr, y + dx, xerr=[[wr - lo], [hi - wr]], fmt="none",
                        color=PALETTE["ink"], capsize=2.5, elinewidth=0.7, alpha=0.65)
            ax.plot(wr, y + dx, mk, color=facecolor, markeredgecolor=PALETTE["ink"],
                    markersize=7, markeredgewidth=0.5)
            ax.text(hi + 1.2, y + dx, f"{wr:.1f}", va="center",
                    fontsize=7.5, color=PALETTE["ink"])

    # Block separators
    block_boundaries = []
    prev_block = None
    for i, (_, _, block) in enumerate(rows):
        if block != prev_block:
            block_boundaries.append(i)
        prev_block = block
    for b in block_boundaries[1:]:
        y_sep = (y_main[b - 1] + y_main[b]) / 2
        ax.axhline(y_sep, color=PALETTE["mute"], linewidth=0.4, linestyle=":", alpha=0.6)

    # Y axis: row labels (no overlap)
    ax.set_yticks(y_main)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)

    # Block labels on right side
    seen = set()
    block_label_y = {}
    for i, (_, _, block) in enumerate(rows):
        block_label_y.setdefault(block, []).append(y_main[i])
    for block, ys in block_label_y.items():
        y_mid = sum(ys) / len(ys)
        ax.text(103, y_mid, block, ha="left", va="center",
                fontsize=8, color=PALETTE["mute"], style="italic")

    # 50% reference line
    ax.axvline(50, color=PALETTE["ink"], linewidth=0.5, linestyle="--", alpha=0.4)

    # Two-domain legend (markers only)
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["mute"],
               markeredgecolor=PALETTE["ink"], markersize=7, label="CS/ML"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=PALETTE["mute"],
               markeredgecolor=PALETTE["ink"], markersize=7, label="Materials Science"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=GA_SLATE,
               markeredgecolor=PALETTE["ink"], markersize=7, label="GADMEC variant wins"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=HYBRID_C,
               markeredgecolor=PALETTE["ink"], markersize=7, label="Hybrid variant wins"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=LOSS_C,
               markeredgecolor=PALETTE["ink"], markersize=7, label="Focal variant loses"),
    ]
    ax.legend(handles=legend_handles, loc="lower center",
              bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=7.5, frameon=False)

    ax.set_xlim(20, 100)
    ax.set_ylim(0.4, n_rows + 0.6)
    ax.set_xlabel("Win rate over decisive cases (%) — 95\\% cluster-bootstrap CI", fontsize=9)
    ax.grid(axis="x", linestyle=":", linewidth=0.4, alpha=0.4)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", which="both", length=0)
    plt.subplots_adjust(left=0.32, right=0.78, bottom=0.12)

    save_pdf_png(fig, FIGS / "fig7_main_results")
    print(f"✓ Saved → {FIGS / 'fig7_main_results.pdf'}")


def fig8_bin_sensitivity():
    """Bin-width sensitivity sweep: CSML vs MatSci with pre-reg bin marked."""
    set_paper_style()
    with open(RESULTS / "length_matched.json") as f:
        data = json.load(f)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bin_labels = ["≤50", "≤100", "≤150", "≤200\n(pre-reg)", "≤300", "≤400", "all"]
    x = np.arange(len(bin_labels))
    width = 0.38

    csml_wrs = [b["wr"] for b in data["csml"]["bin_sensitivity"]]
    matsci_wrs = [b["wr"] for b in data["matsci"]["bin_sensitivity"]]

    bars1 = ax.bar(x - width/2, csml_wrs, width, color=PALETTE["GA"],
                   edgecolor=PALETTE["ink"], linewidth=0.5, label="CS/ML")
    bars2 = ax.bar(x + width/2, matsci_wrs, width, color=PALETTE["GA"],
                   edgecolor=PALETTE["ink"], linewidth=0.5, alpha=0.55, label="MatSci")

    for i, wr in enumerate(csml_wrs):
        ax.text(x[i] - width/2, wr + 0.7, f"{wr:.0f}", ha="center", fontsize=8, color=PALETTE["ink"])
    for i, wr in enumerate(matsci_wrs):
        ax.text(x[i] + width/2, wr + 0.7, f"{wr:.0f}", ha="center", fontsize=8, color=PALETTE["ink"])

    ax.axhline(50, color=PALETTE["mute"], linestyle=":", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels, fontsize=8.5)
    ax.set_ylabel("GA win rate vs Greedy (%)")
    ax.set_ylim(35, 70)
    ax.set_xlabel("|len(ans_GADMEC) − len(ans_Greedy)| bin (chars)")
    ax.legend(loc="upper left", fontsize=9, frameon=False)

    save_pdf_png(fig, FIGS / "fig8_bin_sensitivity")
    print(f"✓ Saved → {FIGS / 'fig8_bin_sensitivity.pdf'}")


def fig9_jaccard_slices():
    """Jaccard quartile slicing within matched bin, with cosine alt-spec on second panel."""
    set_paper_style()
    with open(RESULTS / "length_matched_robustness_alt_specs.json") as f:
        alt = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))

    # Panel A: Jaccard quartiles
    ax = axes[0]
    quartiles = ["Q1 distinct", "Q2", "Q3", "Q4 similar"]
    x = np.arange(4)
    width = 0.38

    csml_jacc = [alt["csml"]["jaccard_quartiles"][f"Q{i}_distinct" if i == 1 else f"Q{i}_similar" if i == 4 else f"Q{i}"]
                 for i in [1, 2, 3, 4]]
    matsci_jacc = [alt["matsci"]["jaccard_quartiles"][f"Q{i}_distinct" if i == 1 else f"Q{i}_similar" if i == 4 else f"Q{i}"]
                   for i in [1, 2, 3, 4]]

    ax.bar(x - width/2, csml_jacc, width, color=PALETTE["GA"], edgecolor=PALETTE["ink"], linewidth=0.5, label="CS/ML")
    ax.bar(x + width/2, matsci_jacc, width, color=PALETTE["GA"], edgecolor=PALETTE["ink"], linewidth=0.5, alpha=0.55, label="MatSci")
    for i, wr in enumerate(csml_jacc):
        ax.text(x[i] - width/2, wr + 1, f"{wr:.0f}", ha="center", fontsize=7.5, color=PALETTE["ink"])
    for i, wr in enumerate(matsci_jacc):
        ax.text(x[i] + width/2, wr + 1, f"{wr:.0f}", ha="center", fontsize=7.5, color=PALETTE["ink"])
    ax.axhline(50, color=PALETTE["mute"], linestyle=":", linewidth=0.8)
    ax.set_xticks(x); ax.set_xticklabels(quartiles, fontsize=8)
    ax.set_ylabel("GA win rate vs Greedy (%)")
    ax.set_title("(a) Slice by Jaccard (lexical) within matched bin")
    ax.set_ylim(15, 80)
    ax.legend(loc="upper right", fontsize=8, frameon=False)

    # Panel B: Cosine quartiles (alt-spec)
    ax = axes[1]
    csml_cos = [alt["csml"]["cosine_quartiles"][f"Q{i}_distinct" if i == 1 else f"Q{i}_similar" if i == 4 else f"Q{i}"]
                for i in [1, 2, 3, 4]]
    matsci_cos = [alt["matsci"]["cosine_quartiles"][f"Q{i}_distinct" if i == 1 else f"Q{i}_similar" if i == 4 else f"Q{i}"]
                  for i in [1, 2, 3, 4]]

    ax.bar(x - width/2, csml_cos, width, color=PALETTE["GA"], edgecolor=PALETTE["ink"], linewidth=0.5, label="CS/ML")
    ax.bar(x + width/2, matsci_cos, width, color=PALETTE["GA"], edgecolor=PALETTE["ink"], linewidth=0.5, alpha=0.55, label="MatSci")
    for i, wr in enumerate(csml_cos):
        ax.text(x[i] - width/2, wr + 1, f"{wr:.0f}", ha="center", fontsize=7.5, color=PALETTE["ink"])
    for i, wr in enumerate(matsci_cos):
        ax.text(x[i] + width/2, wr + 1, f"{wr:.0f}", ha="center", fontsize=7.5, color=PALETTE["ink"])
    ax.axhline(50, color=PALETTE["mute"], linestyle=":", linewidth=0.8)
    ax.set_xticks(x); ax.set_xticklabels(quartiles, fontsize=8)
    ax.set_ylabel("GA win rate vs Greedy (%)")
    ax.set_title("(b) Slice by cosine (semantic) within matched bin")
    ax.set_ylim(15, 80)
    ax.legend(loc="upper right", fontsize=8, frameon=False)

    fig.tight_layout()
    save_pdf_png(fig, FIGS / "fig9_jaccard_cosine_slices")
    print(f"✓ Saved → {FIGS / 'fig9_jaccard_cosine_slices.pdf'}")


if __name__ == "__main__":
    fig7_main_results()
    fig8_bin_sensitivity()
    fig9_jaccard_slices()
