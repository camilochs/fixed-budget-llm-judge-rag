"""Judge hybrid pairs: hybrid_vs_greedy, hybrid_vs_bm25, hybrid_vs_ga.

Reads results/arxiv_{area}_hybrid_pairs.jsonl and judges all three
comparisons per question with Opus 4.7.

Usage:
    uv run python scripts/judge_hybrid.py csml
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from gadmec.judge_prompt import GADMEC_JUDGE_PROMPT


BASE = Path(__file__).parent.parent
RESULTS = BASE / "results"
JUDGE_MODEL = "claude-opus-4-7"


def parse_verdict(text):
    m = re.search(r"\*{0,2}WINNER\*{0,2}\s*:\s*\*{0,2}(A|B|TIE)\*{0,2}\b", text, re.IGNORECASE)
    return m.group(1).upper() if m else "PARSE_ERROR"


def map_letter(letter, mapping):
    if letter == "TIE": return "tie"
    if letter in ("A", "B"): return mapping.get(letter, "unknown").lower()
    return "parse_error"


def judge(client, question, ans_a, ans_b, max_retries=8):
    prompt = GADMEC_JUDGE_PROMPT.format(question=question, answer_a=ans_a, answer_b=ans_b)
    for attempt in range(max_retries):
        try:
            resp = client.messages.create(model=JUDGE_MODEL, max_tokens=600,
                                          messages=[{"role": "user", "content": prompt}])
            text = "".join(b.text for b in resp.content if hasattr(b, "text"))
            return parse_verdict(text), resp.usage.input_tokens, resp.usage.output_tokens
        except (anthropic.APIConnectionError, anthropic.APITimeoutError,
                anthropic.RateLimitError, anthropic.InternalServerError,
                anthropic.APIStatusError) as e:
            if attempt < max_retries - 1:
                wait = min(300, 15 * (2 ** attempt))
                print(f"  retry {attempt+1}/{max_retries} after {wait}s ({type(e).__name__})", file=sys.stderr, flush=True)
                time.sleep(wait)
            else:
                raise


def run(area, tag=""):
    pairs_path = RESULTS / f"arxiv_{area}_hybrid{tag}_pairs.jsonl"
    out_path = RESULTS / f"arxiv_{area}_hybrid{tag}_judgments.jsonl"
    if not pairs_path.exists():
        print(f"Missing: {pairs_path}")
        return

    pairs = [json.loads(l) for l in open(pairs_path)]
    done = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                done.add(json.loads(line)["q_idx"])
        print(f"resuming, {len(done)} done")

    load_dotenv()
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    total_in = total_out = 0
    counts = {"vs_greedy": {}, "vs_bm25": {}, "vs_ga": {}}
    t0 = time.time()

    with open(out_path, "a") as f_out:
        for i, p in enumerate(pairs, 1):
            if p["q_idx"] in done: continue
            results = {}
            for key, label in [("hybrid_vs_greedy", "vs_greedy"),
                                ("hybrid_vs_bm25", "vs_bm25"),
                                ("hybrid_vs_ga", "vs_ga")]:
                letter, in_tok, out_tok = judge(client, p["question"],
                                                 p[key]["answer_a"], p[key]["answer_b"])
                total_in += in_tok; total_out += out_tok
                if letter == "PARSE_ERROR":
                    print(f"[skip] q_idx={p['q_idx']} {label} parse_error", flush=True)
                    results = None; break
                verdict = map_letter(letter, p[key]["mapping"])
                results[f"{key}_verdict"] = verdict
                counts[label][verdict] = counts[label].get(verdict, 0) + 1
            if results is None: continue
            entry = {"q_idx": p["q_idx"], "combo_id": p.get("combo_id"),
                     "regime": p.get("regime"), **results}
            f_out.write(json.dumps(entry) + "\n")
            f_out.flush()
            if i % 10 == 0:
                rate = i / (time.time() - t0) * 60
                cost = total_in / 1e6 * 15 + total_out / 1e6 * 75
                print(f"[hybrid {area}] {i}/{len(pairs)} — {rate:.1f}/min — ${cost:.2f}", flush=True)

    print(f"\n=== HYBRID {area.upper()} ===")
    for label, c in counts.items():
        print(f"  {label}: {dict(c)}")
    cost = total_in / 1e6 * 15 + total_out / 1e6 * 75
    print(f"💰 Cost: ${cost:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("area", choices=["csml", "matsci", "both"])
    p.add_argument("--tag", type=str, default="", help="suffix for input/output filename (e.g., '_z50')")
    args = p.parse_args()
    if args.area in ("csml", "both"):
        run("csml", args.tag)
    if args.area in ("matsci", "both"):
        run("matsci", args.tag)
