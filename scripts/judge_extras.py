"""Judge ablation or BM25 pairs with Opus 4.7 API.

Reads results/arxiv_{area}_{kind}_pairs.jsonl where kind is one of:
  ablation_random_fitness, ablation_no_subaspect, bm25

For ablation pairs: judges 'ga_vs_greedy' (GA[ablation] vs Greedy)
For bm25 pairs:     judges 'ga_vs_bm25' (BM25 vs GA)

Writes results/arxiv_{area}_{kind}_judgments.jsonl with the verdict
mapped to the system names.

Usage:
    uv run python scripts/judge_extras.py csml --kind ablation_random_fitness
    uv run python scripts/judge_extras.py matsci --kind ablation_no_subaspect
    uv run python scripts/judge_extras.py csml --kind bm25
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
PRICE_IN_PER_MTOK_USD = 15.0
PRICE_OUT_PER_MTOK_USD = 75.0
USD_TO_EUR = 0.92

_TOTAL_IN_TOK = 0
_TOTAL_OUT_TOK = 0


def cost_usd(in_tok: int, out_tok: int) -> float:
    return (in_tok / 1_000_000) * PRICE_IN_PER_MTOK_USD + (out_tok / 1_000_000) * PRICE_OUT_PER_MTOK_USD


def parse_verdict(text: str) -> str:
    m = re.search(r"\*{0,2}WINNER\*{0,2}\s*:\s*\*{0,2}(A|B|TIE)\*{0,2}\b", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return "PARSE_ERROR"


def map_to_system(letter: str, mapping: dict) -> str:
    if letter == "TIE":
        return "tie"
    if letter in ("A", "B"):
        return mapping.get(letter, "unknown").lower()
    return "parse_error"


_MODEL_LOGGED = False


def judge(client, question, answer_a, answer_b, max_retries=8):
    global _MODEL_LOGGED, _TOTAL_IN_TOK, _TOTAL_OUT_TOK
    prompt = GADMEC_JUDGE_PROMPT.format(question=question, answer_a=answer_a, answer_b=answer_b)
    for attempt in range(max_retries):
        try:
            resp = client.messages.create(
                model=JUDGE_MODEL,
                max_tokens=600,
                messages=[{"role": "user", "content": prompt}],
            )
            if not _MODEL_LOGGED:
                print(f"[judge] resolved model: {resp.model}, stop_reason: {resp.stop_reason}",
                      file=sys.stderr, flush=True)
                _MODEL_LOGGED = True
            _TOTAL_IN_TOK += resp.usage.input_tokens
            _TOTAL_OUT_TOK += resp.usage.output_tokens
            text = "".join(b.text for b in resp.content if hasattr(b, "text"))
            verdict = parse_verdict(text)
            if verdict == "PARSE_ERROR":
                print(f"[judge] PARSE_ERROR — raw response (stop_reason={resp.stop_reason}):\n{text[:500]}",
                      file=sys.stderr, flush=True)
            return verdict, resp.stop_reason
        except (anthropic.APIConnectionError, anthropic.APITimeoutError,
                anthropic.RateLimitError, anthropic.InternalServerError,
                anthropic.APIStatusError) as e:
            if attempt < max_retries - 1:
                wait = min(300, 15 * (2 ** attempt))
                print(f"  retry {attempt+1}/{max_retries} after {wait}s ({type(e).__name__})",
                      file=sys.stderr, flush=True)
                time.sleep(wait)
            else:
                raise


def run(area_key: str, kind: str):
    pairs_path = RESULTS / f"arxiv_{area_key}_{kind}_pairs.jsonl"
    out_path = RESULTS / f"arxiv_{area_key}_{kind}_judgments.jsonl"

    if not pairs_path.exists():
        print(f"Missing pairs file: {pairs_path}", file=sys.stderr)
        return

    pair_key = "ga_vs_bm25" if kind == "bm25" else "ga_vs_greedy"
    verdict_field = f"{pair_key}_verdict"

    pairs = [json.loads(l) for l in open(pairs_path)]
    print(f"[{kind} {area_key}] {len(pairs)} pairs to judge")

    already_done = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                already_done.add(json.loads(line)["q_idx"])
        print(f"  resuming, {len(already_done)} already done")

    load_dotenv()
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    counts = {}
    parse_errors = 0
    t0 = time.time()

    with open(out_path, "a") as f_out:
        for i, p in enumerate(pairs, 1):
            if p["q_idx"] in already_done:
                continue
            letter, _ = judge(client, p["question"],
                              p[pair_key]["answer_a"], p[pair_key]["answer_b"])
            if letter == "PARSE_ERROR":
                parse_errors += 1
                print(f"[skip] q_idx={p['q_idx']} parse_error", flush=True)
                continue
            verdict = map_to_system(letter, p[pair_key]["mapping"])
            counts[verdict] = counts.get(verdict, 0) + 1

            entry = {
                "q_idx": p["q_idx"],
                "combo_id": p.get("combo_id"),
                "regime": p.get("regime"),
                verdict_field: verdict,
            }
            f_out.write(json.dumps(entry) + "\n")
            f_out.flush()

            if i % 10 == 0:
                elapsed = time.time() - t0
                rate = i / elapsed * 60 if elapsed > 0 else 0
                eta_min = (len(pairs) - i) / rate if rate > 0 else 0
                usd = cost_usd(_TOTAL_IN_TOK, _TOTAL_OUT_TOK)
                print(f"[{kind} {area_key}] {i}/{len(pairs)} — {rate:.1f} pairs/min, "
                      f"ETA {eta_min:.1f} min — ${usd:.2f}", flush=True)

    print(f"\n=== {kind.upper()} {area_key.upper()} ===")
    print(f"Counts: {counts}")
    if parse_errors:
        print(f"PARSE_ERRORs: {parse_errors}")
    usd = cost_usd(_TOTAL_IN_TOK, _TOTAL_OUT_TOK)
    print(f"💰 Cost: ${usd:.2f} ({_TOTAL_IN_TOK} in / {_TOTAL_OUT_TOK} out)")

    cost_log_path = RESULTS / "cost_extras_judging.json"
    log_entries = []
    if cost_log_path.exists():
        with open(cost_log_path) as f:
            log_entries = json.load(f)
    log_entries.append({
        "area": area_key, "kind": kind,
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input_tokens": _TOTAL_IN_TOK,
        "output_tokens": _TOTAL_OUT_TOK,
        "cost_usd": round(usd, 4),
        "model": JUDGE_MODEL,
    })
    with open(cost_log_path, "w") as f:
        json.dump(log_entries, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("area", choices=["csml", "matsci", "both"])
    p.add_argument("--kind", required=True,
                   choices=["ablation_random_fitness", "ablation_no_subaspect",
                            "ablation_random_fitness_noconstraints", "bm25"])
    args = p.parse_args()
    if args.area in ("csml", "both"):
        run("csml", args.kind)
    if args.area in ("matsci", "both"):
        run("matsci", args.kind)
