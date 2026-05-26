"""Build GADMEC corpus: download papers by approved combo.

For each combo in taxonomy.APPROVED_COMBOS, query arxiv and download the
top-N papers (50 for top, 25 for nicho). Deduplicates across combos within
an area — same paper appearing in multiple combos gets all combo_ids
recorded in its metadata.

Writes:
  data/papers_arxiv_{area}.jsonl      — paper metadata with combo_ids
  data/manifest_arxiv_{area}.json     — reproducibility manifest

Does not touch source PDF manifests.

Usage:
    python scripts/build_corpus.py csml
    python scripts/build_corpus.py matsci
    python scripts/build_corpus.py both
"""

import argparse
import hashlib
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import arxiv

from gadmec.taxonomy import AREAS, APPROVED_COMBOS, combo_topics, build_arxiv_query


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("build-")

BASE = Path(__file__).parent.parent
DATA = BASE / "data"


def download_combo(client: arxiv.Client, query: str, n_target: int) -> list[dict]:
    """Download up to n_target paper metadata records for a single combo query."""
    search = arxiv.Search(
        query=query,
        max_results=n_target,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    papers = []
    for result in client.results(search):
        papers.append({
            "arxiv_id": result.entry_id.rsplit("/", 1)[-1],
            "title": result.title,
            "authors": [a.name for a in result.authors],
            "abstract": result.summary,
            "categories": result.categories,
            "published": result.published.isoformat() if result.published else None,
            "updated": result.updated.isoformat() if result.updated else None,
            "pdf_url": result.pdf_url,
        })
    return papers


def build_for_area(area_key: str):
    area = AREAS[area_key]
    combos = APPROVED_COMBOS[area_key]
    log.info(f"\n=== Building corpus for {area.label} ({len(combos)} combos) ===")

    out_jsonl = DATA / f"papers_arxiv_{area_key}.jsonl"
    out_manifest = DATA / f"manifest_arxiv_{area_key}.json"

    # Resume support: load any already-downloaded papers
    existing = {}
    if out_jsonl.exists():
        with open(out_jsonl) as f:
            for line in f:
                p = json.loads(line)
                existing[p["arxiv_id"]] = p
        log.info(f"Resuming with {len(existing)} papers already cached")

    client = arxiv.Client(page_size=100, delay_seconds=3, num_retries=5)

    combo_summary = []
    for combo_id, n_target, regime in combos:
        log.info(f"\n--- {combo_id} ({regime}, target n={n_target}) ---")
        t1, t2 = combo_topics(combo_id, area)
        query = build_arxiv_query(t1, t2, area)
        log.info(f"query: {query[:160]}...")

        try:
            papers = download_combo(client, query, n_target)
        except Exception as e:
            log.error(f"download failed for {combo_id}: {e}")
            combo_summary.append({"combo_id": combo_id, "regime": regime, "n_downloaded": 0, "error": str(e)})
            continue

        log.info(f"got {len(papers)} papers")
        for p in papers:
            aid = p["arxiv_id"]
            if aid in existing:
                # Already have this paper — append combo_id if not present
                if combo_id not in existing[aid]["combo_ids"]:
                    existing[aid]["combo_ids"].append(combo_id)
            else:
                p["combo_ids"] = [combo_id]
                p["area"] = area_key
                existing[aid] = p

        combo_summary.append({
            "combo_id": combo_id, "regime": regime,
            "n_target": n_target, "n_downloaded": len(papers),
            "query": query,
        })

    # Write papers (deduplicated, sorted by arxiv_id for determinism)
    all_papers = sorted(existing.values(), key=lambda p: p["arxiv_id"])
    with open(out_jsonl, "w") as f:
        for p in all_papers:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    log.info(f"\nWrote {len(all_papers)} unique papers → {out_jsonl}")

    # Multi-combo papers (a paper that appears in 2+ combos is a real cross-topic signal)
    multi = [p for p in all_papers if len(p["combo_ids"]) > 1]
    log.info(f"{len(multi)} papers appear in ≥2 combos (cross-combo overlap)")

    # Write manifest
    paper_ids = [p["arxiv_id"] for p in all_papers]
    checksum = hashlib.sha256("\n".join(sorted(paper_ids)).encode()).hexdigest()[:16]
    manifest = {
        "area": area_key,
        "area_label": area.label,
        "arxiv_categories": area.arxiv_categories,
        "date_range": ["2024-01-01", "2026-05-31"],
        "n_combos": len(combos),
        "n_papers_unique": len(all_papers),
        "n_papers_multi_combo": len(multi),
        "combos": combo_summary,
        "paper_ids": paper_ids,
        "checksum": checksum,
        "built_at": datetime.utcnow().isoformat() + "Z",
    }
    with open(out_manifest, "w") as f:
        json.dump(manifest, f, indent=2)
    log.info(f"Manifest → {out_manifest}")

    # Per-combo summary
    print()
    print(f"| Combo | Regime | Target | Downloaded |")
    print(f"|---|---|---|---|")
    for c in combo_summary:
        err = f' ({c["error"]})' if "error" in c else ""
        print(f'| {c["combo_id"]} | {c["regime"]} | {c.get("n_target","?")} | {c["n_downloaded"]}{err} |')


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("area", choices=["csml", "matsci", "both"])
    args = p.parse_args()
    if args.area in ("csml", "both"):
        build_for_area("csml")
    if args.area in ("matsci", "both"):
        build_for_area("matsci")
