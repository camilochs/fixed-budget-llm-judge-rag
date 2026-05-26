"""Download and clean abstracts from OpenAlex API."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import httpx

logger = logging.getLogger("gadmec")

OPENALEX_API = "https://api.openalex.org/works"


def reconstruct_abstract(inverted_index: dict[str, list[int]]) -> str:
    """Reconstruct abstract text from OpenAlex abstract_inverted_index."""
    if not inverted_index:
        return ""
    positions: list[tuple[int, str]] = []
    for word, indices in inverted_index.items():
        for idx in indices:
            positions.append((idx, word))
    positions.sort()
    return " ".join(word for _, word in positions)


def download_abstracts(
    query: str = "machine learning artificial intelligence data science",
    n: int = 100,
    output_path: Path | None = None,
) -> list[dict]:
    """Download abstracts from OpenAlex.

    Args:
        query: concept search query
        n: number of abstracts to download
        output_path: if provided, save as JSONL

    Returns:
        list of dicts with id, title, abstract, year, venue, authors
    """
    results = []
    per_page = 200
    cursor = "*"

    with httpx.Client(timeout=30) as client:
        while len(results) < n:
            params = {
                "search": query,
                "filter": "has_abstract:true,language:en",
                "per_page": min(per_page, n - len(results)),
                "cursor": cursor,
                "select": "id,title,abstract_inverted_index,publication_year,primary_location,authorships",
            }

            resp = client.get(OPENALEX_API, params=params)
            resp.raise_for_status()
            data = resp.json()

            for work in data.get("results", []):
                abstract = reconstruct_abstract(work.get("abstract_inverted_index", {}))
                if not abstract or len(abstract) < 50:
                    continue

                # Extract venue
                venue = ""
                loc = work.get("primary_location", {})
                if loc and loc.get("source"):
                    venue = loc["source"].get("display_name", "")

                # Extract authors
                authors = [
                    a.get("author", {}).get("display_name", "")
                    for a in work.get("authorships", [])[:5]
                ]

                results.append({
                    "id": work.get("id", ""),
                    "title": work.get("title", ""),
                    "abstract": abstract,
                    "year": work.get("publication_year"),
                    "venue": venue,
                    "authors": authors,
                })

            cursor = data.get("meta", {}).get("next_cursor")
            if not cursor:
                break

            logger.info(f"Downloaded {len(results)}/{n} abstracts")

    # Deduplicate by title
    seen_titles = set()
    unique = []
    for r in results:
        title_lower = r["title"].lower().strip()
        if title_lower not in seen_titles:
            seen_titles.add(title_lower)
            unique.append(r)
    results = unique[:n]

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        logger.info(f"Saved {len(results)} abstracts to {output_path}")

    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    abstracts = download_abstracts(n=100, output_path=Path("data/corpus_sample.jsonl"))
    print(f"Downloaded {len(abstracts)} abstracts")
    print(f"Example: {abstracts[0]['title']}")
