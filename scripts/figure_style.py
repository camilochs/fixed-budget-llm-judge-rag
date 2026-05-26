"""Shared style and palette for GADMEC paper figures.

Semantic palette (locked-in): same method = same color across every figure.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


PALETTE = {
    "GA":          "#7d53de",  # Slate Blue — protagonist
    "Greedy":      "#78e3fd",  # Frosted Blue
    "MMR":         "#0d8b95",  # Dark Teal — darker for contrast vs Greedy
    "tie":         "#d1f5ff",  # Light Cyan — neutral fill
    "bg":          "#eef8ff",  # Alice Blue — background / gridlines
    "ink":         "#1a1a1a",
    "mute":        "#8b8b8b",
    "GA_dark":     "#5e3aa8",  # for emphasis on Bonferroni-significant
}

# Diverging colormap centered at 0.5 win rate
GA_DIVERGING = LinearSegmentedColormap.from_list(
    "ga_diverging",
    [PALETTE["bg"], PALETTE["tie"], PALETTE["GA"]],
    N=256,
)

# Sequential colormap from background to GA Slate Blue
GA_SEQUENTIAL = LinearSegmentedColormap.from_list(
    "ga_sequential",
    [PALETTE["bg"], PALETTE["GA"]],
    N=256,
)


def set_paper_style():
    """Apply paper-ready matplotlib rc settings."""
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": PALETTE["ink"],
        "axes.labelcolor": PALETTE["ink"],
        "axes.titlecolor": PALETTE["ink"],
        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "grid.color": PALETTE["bg"],
        "grid.linewidth": 0.5,
        "axes.grid": True,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_pdf_png(fig, base_path):
    """Save figure as both PDF (paper) and PNG (slides). base_path without extension."""
    fig.savefig(f"{base_path}.pdf")
    fig.savefig(f"{base_path}.png", dpi=200)
    plt.close(fig)
