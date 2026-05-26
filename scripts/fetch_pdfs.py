"""Download arXiv PDFs listed in data/papers_*.jsonl.

PDFs are excluded from the repository. This script reconstructs the local
PDF set used by the corpus builder. Per arXiv's robots policy it sleeps 3s
between requests.

Usage:
    uv run scripts/fetch_pdfs.py --manifest data/papers_arxiv_csml.jsonl --out data/pdfs
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

ARXIV_PDF = "https://arxiv.org/pdf/{arxiv_id}"


def iter_records(manifest: Path):
    with manifest.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def fetch(arxiv_id: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return False
    url = ARXIV_PDF.format(arxiv_id=arxiv_id)
    req = Request(url, headers={"User-Agent": "gadmec-replication/1.0"})
    with urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())
    return True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sleep", type=float, default=3.0)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    records = list(iter_records(args.manifest))
    print(f"{len(records)} papers in {args.manifest.name}")

    fetched = skipped = failed = 0
    for i, rec in enumerate(records, 1):
        arxiv_id = rec["arxiv_id"]
        dest = args.out / f"{arxiv_id}.pdf"
        try:
            if fetch(arxiv_id, dest):
                fetched += 1
                print(f"[{i}/{len(records)}] {arxiv_id}")
                time.sleep(args.sleep)
            else:
                skipped += 1
        except Exception as e:
            failed += 1
            print(f"[{i}/{len(records)}] {arxiv_id} FAILED: {e}")

    print(f"\nFetched {fetched}, skipped {skipped}, failed {failed}")


if __name__ == "__main__":
    main()
