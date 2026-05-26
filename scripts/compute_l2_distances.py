"""Compute L2 centroid distance per combo and regenerate S2 with this proxy.

Outputs:
- results/l2_centroid_distances.json — per (area, l2_pair), the cosine distance
- docs/figures/sup_s2_popularity_vs_wr.{pdf,png} — overwritten with L2-distance version
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.stats import linregress, spearmanr
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).parent))
from figure_style import PALETTE, set_paper_style, save_pdf_png

BASE = Path("/Users/cchac/Workspace/04_Postdoc/ICN2/gadmec")
RESULTS = BASE / "results"
DATA = BASE / "data"
FIGS = BASE / "docs" / "figures"

from gadmec.taxonomy import AREAS, APPROVED_COMBOS, combo_topics


def load_papers(area):
    return [json.loads(l) for l in open(DATA / f"papers_arxiv_{area}.jsonl")]


def build_paper_to_l2s(area_key):
    """Map each arxiv_id → set of L2 subareas it belongs to (via its combos)."""
    area = AREAS[area_key]
    # combo_id → (l2_x, l2_y)
    combo_to_l2 = {}
    for cid, _, _ in APPROVED_COMBOS[area_key]:
        t1, t2 = combo_topics(cid, area)
        l2_x = next(sa.canonical for sa in area.subareas if t1 in sa.topics)
        l2_y = next(sa.canonical for sa in area.subareas if t2 in sa.topics)
        combo_to_l2[cid] = (l2_x, l2_y)

    papers = load_papers(area_key)
    paper_to_l2s = {}
    for p in papers:
        l2s = set()
        for cid in p.get("combo_ids", []):
            if cid in combo_to_l2:
                l2s.update(combo_to_l2[cid])
        paper_to_l2s[p["arxiv_id"]] = l2s
    return paper_to_l2s, papers, combo_to_l2


def compute_l2_centroids(area_key, model):
    paper_to_l2s, papers, combo_to_l2 = build_paper_to_l2s(area_key)
    abstracts = [p["abstract"] for p in papers]
    ids = [p["arxiv_id"] for p in papers]
    print(f"  Embedding {len(abstracts)} abstracts ({area_key})...")
    embs = model.encode(abstracts, batch_size=64, show_progress_bar=False)

    # Group embeddings by L2 (a paper may appear in multiple L2s)
    by_l2 = defaultdict(list)
    for i, aid in enumerate(ids):
        for l2 in paper_to_l2s[aid]:
            by_l2[l2].append(embs[i])
    centroids = {l2: np.mean(np.stack(vs), axis=0) for l2, vs in by_l2.items()}
    return centroids, combo_to_l2


def cosine_distance(a, b):
    a = np.array(a); b = np.array(b)
    return float(1.0 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def compute_combo_wr_vs_greedy(area_key):
    verdicts = [json.loads(l) for l in open(RESULTS / f"arxiv_{area_key}_judgments_api.jsonl")]
    by_combo = defaultdict(list)
    for e in verdicts:
        by_combo[(e["combo_id"], e["regime"])].append(e)
    result = {}
    for (combo, regime), entries in by_combo.items():
        c = Counter(e["ga_vs_greedy_verdict"] for e in entries)
        ga = c.get("ga", 0); base = c.get("greedy", 0)
        decisive = ga + base
        if decisive:
            result[combo] = {"wr": ga / decisive, "regime": regime, "n": decisive}
    return result


def main():
    set_paper_style()
    model = SentenceTransformer("all-MiniLM-L6-v2")

    rows = []
    all_distances = {}
    for area in ["csml", "matsci"]:
        print(f"\n=== {area.upper()} ===")
        centroids, combo_to_l2 = compute_l2_centroids(area, model)
        combo_wr = compute_combo_wr_vs_greedy(area)

        for combo, (l2_x, l2_y) in combo_to_l2.items():
            if l2_x not in centroids or l2_y not in centroids:
                continue
            dist = cosine_distance(centroids[l2_x], centroids[l2_y])
            wr_info = combo_wr.get(combo)
            if wr_info is None:
                continue
            rows.append({
                "area": area, "combo": combo,
                "l2_x": l2_x, "l2_y": l2_y,
                "l2_distance": dist,
                "wr": wr_info["wr"],
                "regime": wr_info["regime"],
                "n_decisive": wr_info["n"],
            })
        all_distances[area] = {f"{a}__x__{b}": cosine_distance(centroids[a], centroids[b])
                                for a in centroids for b in centroids if a < b}

    # Save raw distances
    with open(RESULTS / "l2_centroid_distances.json", "w") as f:
        json.dump({"per_combo": rows, "all_l2_pairs": all_distances}, f, indent=2)
    print(f"\nSaved distances → {RESULTS / 'l2_centroid_distances.json'}")

    # Per-area analyses
    print("\nWithin-area Spearman(distance, WR):")
    for area in ["csml", "matsci"]:
        subset = [r for r in rows if r["area"] == area]
        if len(subset) < 3: continue
        d = [r["l2_distance"] for r in subset]
        w = [r["wr"] for r in subset]
        rho, p = spearmanr(d, w)
        slope, intercept, r_val, p_lin, _ = linregress(d, w)
        print(f"  {area}: n={len(subset)}, Spearman ρ={rho:.3f} (p={p:.3f}), "
              f"linear r={r_val:.3f} (p={p_lin:.3f}), slope={slope:.2f}")

    # Plot S2 (new version)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    marker_map = {"csml": "o", "matsci": "^"}
    color_map = {"top": PALETTE["Greedy"], "nicho": PALETTE["GA"]}

    for area in ["csml", "matsci"]:
        for regime in ["top", "nicho"]:
            subset = [r for r in rows if r["area"] == area and r["regime"] == regime]
            xs = [r["l2_distance"] for r in subset]
            ys = [r["wr"] * 100 for r in subset]
            ax.scatter(xs, ys, s=80,
                       marker=marker_map[area],
                       facecolor=color_map[regime], edgecolor=PALETTE["ink"],
                       linewidth=0.8,
                       label=f"{area.upper()}/{regime}")

    # Per-area trend lines
    line_styles = {"csml": "--", "matsci": "-"}
    line_colors = {"csml": PALETTE["mute"], "matsci": PALETTE["ink"]}
    for area in ["csml", "matsci"]:
        subset = [r for r in rows if r["area"] == area]
        if len(subset) < 3: continue
        xs = np.array([r["l2_distance"] for r in subset])
        ys = np.array([r["wr"] * 100 for r in subset])
        slope, intercept, r_val, p_val, _ = linregress(xs, ys)
        x_line = np.linspace(xs.min(), xs.max(), 50)
        y_line = slope * x_line + intercept
        ax.plot(x_line, y_line,
                color=line_colors[area], linewidth=1.2, linestyle=line_styles[area],
                label=f"{area.upper()} trend (r={r_val:.2f}, p={p_val:.3f})")

    ax.axhline(50, color=PALETTE["mute"], linewidth=0.8, linestyle=":")
    ax.set_xlabel("Cosine distance between L2 centroids (semantic dispersion)")
    ax.set_ylabel("GA win rate vs Greedy (%)")
    ax.set_title("GA advantage vs L2 semantic dispersion", fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=3, fontsize=8, frameon=False)
    fig.subplots_adjust(bottom=0.28)
    save_pdf_png(fig, FIGS / "sup_s2_popularity_vs_wr")
    print(f"\n✓ S2 updated → {FIGS / 'sup_s2_popularity_vs_wr.pdf'}")


if __name__ == "__main__":
    main()
