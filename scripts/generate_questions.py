"""Generate multi-hop questions per approved combo (corpus).

For each combo in taxonomy.APPROVED_COMBOS, sample 3 papers from the
combo's papers in the corpus and request N thematic questions using
gpt-5.4-mini with the thematic prompt.

Output: data/questions_arxiv_{area}.json — list of dicts
  {q_idx, combo_id, regime, source_arxiv_ids, question}

Usage:
    python scripts/generate_questions.py csml
    python scripts/generate_questions.py matsci
    python scripts/generate_questions.py both
"""

import argparse
import json
import logging
import os
import random
import re
import time
from pathlib import Path

import openai
from dotenv import load_dotenv

from gadmec.taxonomy import APPROVED_COMBOS


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("genq-")

BASE = Path(__file__).parent.parent
DATA = BASE / "data"

# V3 contrastive: forces TRUE multi-hop by requiring contrast between ≥2 paper-specific positions
V3_CONTRASTIVE_TEMPLATE = """You are generating CONTRASTIVE multi-hop research questions for a retrieval benchmark. A valid question MUST require information from AT LEAST TWO of the provided papers that contribute distinct, non-redundant facts.

Here are {n_papers} related papers:

{context}

Generate exactly {n_questions} contrastive research questions. EVERY question MUST satisfy ALL of these:

HARD CONSTRAINT — MULTI-PAPER NECESSITY (most important):
- The question MUST be UNANSWERABLE from a single paper alone.
- It must require contrasting at least TWO distinct positions, approaches, conditions, mechanisms, or findings, EACH of which is reported in a DIFFERENT paper.
- Use comparison/contrast phrasing: "How do X and Y differ in...", "Under what conditions does one approach favor X while another favors Y", "What distinguishes the role of A from the role of B in...", "Compare the assumptions behind X with the empirical claim of Y".

HARD CONSTRAINT — NO PROPER NOUNS:
- DO NOT name any specific method, system, model, framework, dataset, or technique from the abstracts (no acronyms, no proper nouns of methods, no model names like "Transformer", "LoRA", "DFT", etc., when they refer to a specific work).
- Reference the two contrasted positions through GENERIC categorical descriptors: "structural approach", "empirical strategy", "constraint-based method", "data-driven model", "perturbative regime", "non-perturbative regime", etc.

HARD CONSTRAINT — NO HEDGE WORDS:
- DO NOT use "might", "could", "may", "informs", "inform", "common idea", "could be combined".
- DO NOT use pronominal references: no "these studies/works/papers/authors", "across these", "this paper", "the literature", etc.

WHAT MAKES A QUESTION TRULY MULTI-HOP:
- The answer requires combining ≥2 facts, each available ONLY in a different paper.
- Greedy retrieval over a single paper's chunks CANNOT produce the full answer.
- A reader who only saw paper 1 OR paper 2 (but not both) would give an incomplete answer.

GOOD EXAMPLES (contrastive, multi-hop):
- "How do approaches that enforce diversity through explicit constraints differ from approaches that rely on stochastic exploration in achieving robust coverage under limited compute?"
- "Under what conditions does a perturbative treatment of interactions remain valid versus when must a non-perturbative framework be used, and what observable signatures distinguish them?"
- "What contrasts emerge between methods that optimize at the parameter level and methods that adapt only the input representation when both target the same downstream task?"

BAD EXAMPLES (DO NOT DO THIS):
- "What strategies emerge for managing memory?" (single-paper-answerable)
- "How does LoRA compare with adapter tuning?" (names methods)
- "How might X inform Y?" (uses "might/inform")

LENGTH: 20-35 words per question.
ANSWERABILITY: a reader with access to all {n_papers} abstracts can answer in 3-5 sentences. A reader with access to only ONE abstract CANNOT.

Return ONLY a JSON array of strings. No explanation."""

# Keep the old template for reference / backward compat
V2_PROMPT_TEMPLATE = V3_CONTRASTIVE_TEMPLATE  # default-now uses the contrastive prompt


def load_papers_for_combo(area_key: str, combo_id: str) -> list[dict]:
    """Load all  papers whose combo_ids include `combo_id`."""
    path = DATA / f"papers_arxiv_{area_key}.jsonl"
    papers = []
    with open(path) as f:
        for line in f:
            p = json.loads(line)
            if combo_id in p.get("combo_ids", []):
                papers.append(p)
    return papers


def build_context(papers: list[dict], abstract_max_len: int = 1500) -> str:
    out = ""
    for p in papers:
        out += f"Paper: {p['title']}\n"
        ab = p.get("abstract", "")
        if len(ab) > abstract_max_len:
            ab = ab[:abstract_max_len] + "..."
        out += f"Abstract: {ab}\n\n"
    return out


def parse_questions(text: str) -> list[str]:
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        return []
    try:
        qs = json.loads(m.group())
        return [str(q) for q in qs if len(str(q)) > 20]
    except json.JSONDecodeError:
        return []


def generate_for_combo(
    client,
    papers: list[dict],
    n_iterations: int,
    n_per_call: int,
    rng: random.Random,
) -> list[dict]:
    """Generate questions via n_iterations LLM calls, each with a different random
    triplet sampled from papers. Reduces intra-combo correlation by exposing the
    generator to different paper subsets.

    Returns list of dicts: {question, source_arxiv_ids}
    """
    if len(papers) < 3:
        return []

    results = []
    used_triplets = set()  # avoid exact-duplicate triplets across iterations
    for it in range(n_iterations):
        # Sample 3 papers without replacement; retry up to 5x to avoid duplicate triplet
        for _ in range(5):
            sample = rng.sample(papers, min(3, len(papers)))
            key = tuple(sorted(p["arxiv_id"] for p in sample))
            if key not in used_triplets or len(papers) <= 3:
                used_triplets.add(key)
                break
        context = build_context(sample)
        prompt = V2_PROMPT_TEMPLATE.format(
            n_papers=len(sample), context=context, n_questions=n_per_call,
        )
        resp = client.chat.completions.create(
            model="gpt-5.4-mini-2026-03-17",
            max_completion_tokens=1500,
            temperature=0.7,
            messages=[{"role": "user", "content": prompt}],
        )
        text = (resp.choices[0].message.content or "").strip()
        questions = parse_questions(text)
        source_ids = [p["arxiv_id"] for p in sample]
        for q in questions:
            results.append({"question": q, "source_arxiv_ids": source_ids})
    return results


def run(area_key: str, n_iterations: int = 2, n_per_call: int = 5, seed: int = 42, append: bool = False):
    load_dotenv()
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    out_path = DATA / f"questions_arxiv_{area_key}.json"
    rng = random.Random(seed)

    all_questions = []
    if append and out_path.exists():
        with open(out_path) as f:
            all_questions = json.load(f)
        log.info(f"Append mode: starting with {len(all_questions)} existing questions")
    q_idx = max((q["q_idx"] for q in all_questions), default=0)
    log.info(f"\n=== {area_key}: generating ({n_iterations} iters × {n_per_call} questions) per combo ===")
    for combo_id, _, regime in APPROVED_COMBOS[area_key]:
        papers = load_papers_for_combo(area_key, combo_id)
        if not papers:
            log.warning(f"{combo_id}: no papers, skipping")
            continue
        log.info(f"{combo_id} ({regime}, {len(papers)} papers available)")
        # Per-combo rng derived from global seed + combo_id hash for reproducibility
        combo_rng = random.Random(seed + hash(combo_id) % 100000)
        combo_results = generate_for_combo(client, papers, n_iterations, n_per_call, combo_rng)
        for r in combo_results:
            q_idx += 1
            all_questions.append({
                "q_idx": q_idx,
                "combo_id": combo_id,
                "regime": regime,
                "source_arxiv_ids": r["source_arxiv_ids"],
                "question": r["question"],
            })
        log.info(f"  → {len(combo_results)} questions")

    with open(out_path, "w") as f:
        json.dump(all_questions, f, indent=2, ensure_ascii=False)
    log.info(f"\nWrote {len(all_questions)} questions → {out_path}")

    # Per-combo summary
    print()
    print(f"| Combo | Regime | Questions |")
    print(f"|---|---|---|")
    from collections import Counter
    c = Counter((q["combo_id"], q["regime"]) for q in all_questions)
    for combo_id, _, regime in APPROVED_COMBOS[area_key]:
        n = c.get((combo_id, regime), 0)
        print(f"| {combo_id} | {regime} | {n} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("area", choices=["csml", "matsci", "both"])
    p.add_argument("--n-iterations", type=int, default=2,
                   help="LLM calls per combo, each with a different random triplet")
    p.add_argument("--n-per-call", type=int, default=5,
                   help="Questions requested per LLM call")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--append", action="store_true", help="Append to existing JSON instead of overwrite")
    args = p.parse_args()
    if args.area in ("csml", "both"):
        run("csml", args.n_iterations, args.n_per_call, args.seed, args.append)
    if args.area in ("matsci", "both"):
        run("matsci", args.n_iterations, args.n_per_call, args.seed, args.append)
