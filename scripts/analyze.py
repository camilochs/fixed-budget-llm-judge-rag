"""Full  statistical analysis with cluster bootstrap by combo_id.

Pre-registered (docs/preregistration.md):
  - Primary: H1.{area}.{baseline}: WR(GA vs baseline | , area) > 0.5
  - Bonferroni α = 0.0125 (4 tests: 2 areas × 2 baselines)
  - Cluster bootstrap by combo_id, 10k resamples
  - Decisive cases only

Outputs:
  - docs/results_summary.md (overwritten)
  - results/bootstrap.json (raw bootstrap distributions)
"""

import json
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from scipy.stats import binomtest

RESULTS = Path("/Users/cchac/Workspace/04_Postdoc/ICN2/gadmec/results")
DOCS = Path("/Users/cchac/Workspace/04_Postdoc/ICN2/gadmec/docs")

ALPHA_BONF = 0.0125
N_BOOTSTRAP = 10_000
SEED = 42


def cluster_bootstrap_wr(entries_by_combo: dict, baseline: str, n_iter: int = N_BOOTSTRAP, seed: int = SEED):
    """Bootstrap by resampling combos with replacement.

    Returns:
      wr_point: point estimate of WR(GA vs baseline) on decisive cases
      ci_low, ci_high: 95% CI from bootstrap distribution
      bootstrap_samples: all bootstrap WR samples
    """
    rng = np.random.default_rng(seed)
    combo_ids = list(entries_by_combo.keys())
    n_combos = len(combo_ids)

    bootstrap_wr = []
    for _ in range(n_iter):
        # Resample combos with replacement
        sampled = rng.choice(combo_ids, size=n_combos, replace=True)
        ga, base = 0, 0
        for cid in sampled:
            for e in entries_by_combo[cid]:
                v = e[f"ga_vs_{baseline}_verdict"]
                if v == "ga":
                    ga += 1
                elif v == baseline:
                    base += 1
                # ties excluded
        decisive = ga + base
        if decisive:
            bootstrap_wr.append(ga / decisive)

    bootstrap_wr = np.array(bootstrap_wr)

    # Point estimate (no resampling)
    ga, base, tie = 0, 0, 0
    for cid, items in entries_by_combo.items():
        for e in items:
            v = e[f"ga_vs_{baseline}_verdict"]
            if v == "ga":
                ga += 1
            elif v == baseline:
                base += 1
            elif v == "tie":
                tie += 1
    decisive = ga + base
    wr_point = ga / decisive if decisive else 0.5

    ci_low = float(np.percentile(bootstrap_wr, 2.5))
    ci_high = float(np.percentile(bootstrap_wr, 97.5))

    return {
        "wr_point": wr_point, "ga": ga, "base": base, "tie": tie, "decisive": decisive,
        "ci_low_95": ci_low, "ci_high_95": ci_high,
        "bootstrap_mean": float(bootstrap_wr.mean()),
        "bootstrap_std": float(bootstrap_wr.std()),
    }


def cohens_h(p1: float, p2: float = 0.5) -> float:
    phi1 = 2 * np.arcsin(np.sqrt(p1))
    phi2 = 2 * np.arcsin(np.sqrt(p2))
    return abs(phi1 - phi2)


def run_area(area_key: str):
    p = RESULTS / f"arxiv_{area_key}_judgments_api.jsonl"
    entries = [json.loads(l) for l in open(p)]

    by_combo = defaultdict(list)
    for e in entries:
        by_combo[e["combo_id"]].append(e)
    by_combo = dict(by_combo)

    results = {"area": area_key, "n_total": len(entries), "n_combos": len(by_combo)}

    # Overall (all combos)
    results["overall"] = {}
    for baseline in ["greedy", "mmr"]:
        stats = cluster_bootstrap_wr(by_combo, baseline)
        # Binomial p (sensitivity)
        p_binom = binomtest(stats["ga"], stats["decisive"], p=0.5, alternative="greater").pvalue
        stats["p_binomial_one_sided"] = float(p_binom)
        stats["bonferroni_significant"] = bool(p_binom < ALPHA_BONF)
        stats["cohens_h"] = float(cohens_h(stats["wr_point"]))
        results["overall"][baseline] = stats

    # Stratified
    for regime in ["top", "nicho"]:
        results[regime] = {}
        by_combo_regime = {
            cid: [e for e in items if e.get("regime") == regime]
            for cid, items in by_combo.items()
            if any(e.get("regime") == regime for e in items)
        }
        for baseline in ["greedy", "mmr"]:
            stats = cluster_bootstrap_wr(by_combo_regime, baseline)
            p_binom = binomtest(stats["ga"], stats["decisive"], p=0.5, alternative="greater").pvalue
            stats["p_binomial_one_sided"] = float(p_binom)
            stats["cohens_h"] = float(cohens_h(stats["wr_point"]))
            results[regime][baseline] = stats

    return results


def fmt_pct(x: float) -> str:
    return f"{x*100:.1f}%"


def fmt_ci(stats: dict) -> str:
    return f"[{stats['ci_low_95']*100:.1f}–{stats['ci_high_95']*100:.1f}%]"


def write_markdown(results_csml: dict, results_matsci: dict, out_path: Path):
    cost_log = RESULTS / "cost_judging.json"
    cost_entries = []
    if cost_log.exists():
        cost_entries = json.load(open(cost_log))
    total_usd = sum(e["cost_usd"] for e in cost_entries)
    total_eur = sum(e["cost_eur"] for e in cost_entries)

    lines = []
    lines.append("# GADMEC — Results Summary")
    lines.append("")
    lines.append("**Pre-registration**: `docs/preregistration.md`")
    lines.append(f"**Sample**: n=200 per area (10 combos × 20 questions each)")
    lines.append(f"**Judge**: Claude Opus 4.7 via API (no temperature param), randomized A/B positions")
    lines.append(f"**Bonferroni α** = {ALPHA_BONF} (4 primary tests: 2 areas × 2 baselines)")
    lines.append(f"**Inference**: cluster bootstrap by combo_id, {N_BOOTSTRAP} resamples")
    lines.append("")

    for area_key, results in [("csml", results_csml), ("matsci", results_matsci)]:
        label = "CS/ML" if area_key == "csml" else "Materials Science"
        lines.append(f"## {label} (n={results['n_total']})")
        lines.append("")
        lines.append("### Overall")
        lines.append("")
        lines.append("| Comparison | GA | Base | Tie | WR (decisive) | 95% bootstrap CI | Cohen's h | p (binomial 1-sided) | Bonferroni |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for baseline in ["greedy", "mmr"]:
            s = results["overall"][baseline]
            sig = "✓" if s["bonferroni_significant"] else "✗"
            lines.append(
                f"| GA vs {baseline.upper()} | {s['ga']} | {s['base']} | {s['tie']} | "
                f"**{fmt_pct(s['wr_point'])}** | {fmt_ci(s)} | {s['cohens_h']:.3f} | "
                f"{s['p_binomial_one_sided']:.4f} | {sig} |"
            )
        lines.append("")
        lines.append("### Stratified by regime (descriptive)")
        lines.append("")
        lines.append("| Regime | vs Greedy WR (95% CI) | vs MMR WR (95% CI) |")
        lines.append("|---|---|---|")
        for regime in ["top", "nicho"]:
            sg = results[regime]["greedy"]
            sm = results[regime]["mmr"]
            lines.append(
                f"| {regime} | {fmt_pct(sg['wr_point'])} {fmt_ci(sg)} | "
                f"{fmt_pct(sm['wr_point'])} {fmt_ci(sm)} |"
            )
        lines.append("")

    lines.append("## Cost")
    lines.append("")
    lines.append("| Area | Input tokens | Output tokens | USD | EUR |")
    lines.append("|---|---|---|---|---|")
    for e in cost_entries:
        lines.append(f"| {e['area']} | {e['input_tokens']:,} | {e['output_tokens']:,} | ${e['cost_usd']:.2f} | €{e['cost_eur']:.2f} |")
    lines.append(f"| **Total** | | | **${total_usd:.2f}** | **€{total_eur:.2f}** |")
    lines.append("")

    out_path.write_text("\n".join(lines))


def main():
    print("Analyzing ...")
    rc = run_area("csml")
    rm = run_area("matsci")

    # Save raw bootstrap json
    out_json = RESULTS / "bootstrap.json"
    with open(out_json, "w") as f:
        json.dump({"csml": rc, "matsci": rm}, f, indent=2)
    print(f"Raw bootstrap → {out_json}")

    # Write markdown
    out_md = DOCS / "results_summary.md"
    write_markdown(rc, rm, out_md)
    print(f"Summary → {out_md}")

    # Print key headlines
    print("\n=== HEADLINES ===")
    for area, r in [("CSML", rc), ("MATSCI", rm)]:
        for baseline in ["greedy", "mmr"]:
            s = r["overall"][baseline]
            sig = "✓" if s["bonferroni_significant"] else "✗"
            print(f"{area} GA vs {baseline.upper():6}: {fmt_pct(s['wr_point'])} [{fmt_pct(s['ci_low_95'])}-{fmt_pct(s['ci_high_95'])}] p={s['p_binomial_one_sided']:.4f} {sig}")


if __name__ == "__main__":
    main()
