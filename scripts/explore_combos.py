"""Query arxiv API for each cross-L2 combo and record total_results.

For each combo (t1, t2) in an area, queries arxiv with a 1-result page
and reads <opensearch:totalResults> from the XML response. Saves
data/combos_{area}_counts.json with full ranking.

Usage:
    python scripts/explore_combos.py csml
    python scripts/explore_combos.py matsci
    python scripts/explore_combos.py both
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests

from gadmec.taxonomy import AREAS, cross_l2_combinations, combo_id, build_arxiv_query


BASE = Path(__file__).parent.parent
RESULTS = BASE / "data"

ARXIV_API = "http://export.arxiv.org/api/query"
RATE_LIMIT_SECONDS = 6.0   # conservative: arxiv throttles aggressively on long sweeps
MAX_RETRIES = 5
RETRY_BACKOFF_SECONDS = 20  # base backoff; multiplied by attempt number


def fetch_total_results(query: str) -> tuple[int, str]:
    """Return (total_results, status). status is 'ok', 'http_429', 'parse_error', etc."""
    params = {"search_query": query, "start": 0, "max_results": 1}
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.get(ARXIV_API, params=params, timeout=60)
            if r.status_code != 200:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
                    continue
                return -1, f"http_{r.status_code}"
            m = re.search(r"<opensearch:totalResults[^>]*>(\d+)</opensearch:totalResults>", r.text)
            if not m:
                return -1, "parse_error"
            return int(m.group(1)), "ok"
        except requests.RequestException as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
                continue
            return -1, f"exception_{type(e).__name__}"
    return -1, "max_retries"


def run(area_key: str):
    area = AREAS[area_key]
    combos = cross_l2_combinations(area)
    print(f"\n=== {area.label}: {len(combos)} cross-L2 combos ===")

    out_path = RESULTS / f"combos_{area_key}_counts.json"
    # Resume support: skip combos already in output file, but retry errored ones
    done = {}
    if out_path.exists():
        with open(out_path) as f:
            existing = json.load(f)
        # Only keep OK entries; force retry on errors
        done = {row["combo_id"]: row for row in existing if row.get("status") == "ok"}
        n_retry = len(existing) - len(done)
        print(f"Resuming: {len(done)} OK combos cached, {n_retry} errored combos will be retried")

    results = list(done.values())
    t_start = time.time()

    for i, ((sa1, t1), (sa2, t2)) in enumerate(combos, 1):
        cid = combo_id(t1, t2)
        if cid in done:
            continue

        query = build_arxiv_query(t1, t2, area)
        n, status = fetch_total_results(query)
        row = {
            "combo_id": cid,
            "l2_x": sa1.canonical, "l2_x_label": sa1.label,
            "l2_y": sa2.canonical, "l2_y_label": sa2.label,
            "l3_x": t1.canonical, "l3_x_label": t1.label,
            "l3_y": t2.canonical, "l3_y_label": t2.label,
            "arxiv_count": n,
            "status": status,
            "query": query,
        }
        results.append(row)

        if i % 10 == 0 or status != "ok":
            elapsed = time.time() - t_start
            rate = (i - len(done)) / elapsed * 60 if elapsed > 0 else 0
            eta_min = (len(combos) - i) / rate if rate > 0 else 0
            print(f"[{i}/{len(combos)}] {cid}: {n} papers ({status}) — rate {rate:.0f}/min, ETA {eta_min:.0f}min")

        # Persist incrementally
        with open(out_path, "w") as f:
            json.dump(sorted(results, key=lambda r: -r["arxiv_count"] if r["arxiv_count"] >= 0 else 1), f, indent=2)

        time.sleep(RATE_LIMIT_SECONDS)

    print(f"\nSaved → {out_path}")
    ok = [r for r in results if r["status"] == "ok"]
    if ok:
        ok_sorted = sorted(ok, key=lambda r: -r["arxiv_count"])
        print(f"\nTop 5 most exploited:")
        for r in ok_sorted[:5]:
            print(f"  {r['arxiv_count']:>6}  {r['combo_id']}  ({r['l2_x']}/{r['l2_y']})")
        print(f"\nBottom 5 (with ≥10 papers):")
        nichos = [r for r in ok_sorted if r["arxiv_count"] >= 10]
        for r in nichos[-5:]:
            print(f"  {r['arxiv_count']:>6}  {r['combo_id']}  ({r['l2_x']}/{r['l2_y']})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("area", choices=["csml", "matsci", "both"])
    args = p.parse_args()
    if args.area in ("csml", "both"):
        run("csml")
    if args.area in ("matsci", "both"):
        run("matsci")
