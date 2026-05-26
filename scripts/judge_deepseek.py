"""Second-judge: DeepSeek V4 Pro (thinking mode) for inter-judge agreement.

Methodologically matched to Opus 4.7 (both reasoning-class models, different provider).
Judges the SAME pairs already judged by Opus 4.7, to compute inter-judge agreement.

Coverage (6 critical comparisons):
  primary       : ga_vs_greedy_verdict + ga_vs_mmr_verdict for csml + matsci (4 comparisons, n=200 each = 800 calls)
  hybrid vs BM25: hybrid_vs_bm25_verdict for csml + matsci (2 comparisons, n=200 each = 400 calls)

Total: ~1200 DeepSeek calls.

Output: results/deepseek_judgments_{kind}_{area}.jsonl

Usage:
  uv run python scripts/judge_deepseek.py primary csml
  uv run python scripts/judge_deepseek.py primary matsci
  uv run python scripts/judge_deepseek.py hybrid_bm25 csml
  uv run python scripts/judge_deepseek.py hybrid_bm25 matsci
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
import openai  # DeepSeek API is OpenAI-compatible

from gadmec.judge_prompt import GADMEC_JUDGE_PROMPT


BASE = Path(__file__).parent.parent
RESULTS = BASE / "results"

DEEPSEEK_MODEL = "deepseek-v4-pro"  # frontier-class, thinking mode enabled for match with Opus 4.7
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
# Pricing (May 2026): $0.435/M input, $0.870/M output (or 75% discounted launch)
PRICE_IN_PER_MTOK_USD = 0.435
PRICE_OUT_PER_MTOK_USD = 0.870

_TOTAL_IN_TOK = 0
_TOTAL_OUT_TOK = 0
_MODEL_LOGGED = False


def cost_usd(in_tok: int, out_tok: int) -> float:
    return in_tok / 1_000_000 * PRICE_IN_PER_MTOK_USD + out_tok / 1_000_000 * PRICE_OUT_PER_MTOK_USD


def parse_verdict(text: str) -> str:
    m = re.search(r"\*{0,2}WINNER\*{0,2}\s*:\s*\*{0,2}(A|B|TIE)\*{0,2}\b", text, re.IGNORECASE)
    return m.group(1).upper() if m else "PARSE_ERROR"


def map_to_system(letter: str, mapping: dict) -> str:
    if letter == "TIE":
        return "tie"
    if letter in ("A", "B"):
        return mapping.get(letter, "unknown").lower()
    return "parse_error"


def judge(client, question, answer_a, answer_b, max_retries=6):
    global _MODEL_LOGGED, _TOTAL_IN_TOK, _TOTAL_OUT_TOK
    prompt = GADMEC_JUDGE_PROMPT.format(question=question, answer_a=answer_a, answer_b=answer_b)
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                max_tokens=6000,  # thinking mode reasoning typically ~3000 tok; leave room for final answer
                messages=[{"role": "user", "content": prompt}],
                extra_body={"thinking": {"type": "enabled"}},
            )
            if not _MODEL_LOGGED:
                print(f"[ds-judge] resolved model: {resp.model}", file=sys.stderr, flush=True)
                _MODEL_LOGGED = True
            _TOTAL_IN_TOK += resp.usage.prompt_tokens
            _TOTAL_OUT_TOK += resp.usage.completion_tokens
            text = resp.choices[0].message.content or ""
            rc = getattr(resp.choices[0].message, "reasoning_content", "") or ""
            # Try content first (final answer)
            verdict = parse_verdict(text)
            if verdict == "PARSE_ERROR":
                # Try last 1500 chars of reasoning (most reasoning models converge on answer at the end)
                verdict = parse_verdict(rc[-1500:] + "\n" + text)
                if verdict == "PARSE_ERROR":
                    finish = resp.choices[0].finish_reason
                    print(f"[ds-judge] PARSE_ERROR finish={finish} ct_tok={resp.usage.completion_tokens} content={text[:200]!r}",
                          file=sys.stderr, flush=True)
            return verdict
        except Exception as e:
            if attempt < max_retries - 1:
                wait = min(120, 10 * (2 ** attempt))
                print(f"  retry {attempt+1}/{max_retries} after {wait}s ({type(e).__name__}: {str(e)[:100]})",
                      file=sys.stderr, flush=True)
                time.sleep(wait)
            else:
                raise


def run(kind: str, area: str):
    """kind: 'primary' or 'hybrid_bm25'"""
    if kind == "primary":
        pairs_path = RESULTS / f"arxiv_{area}_pairs.jsonl"
        pair_keys_verdicts = [
            ("ga_vs_greedy", "ga_vs_greedy_verdict"),
            ("ga_vs_mmr",    "ga_vs_mmr_verdict"),
        ]
    elif kind == "hybrid_bm25":
        pairs_path = RESULTS / f"arxiv_{area}_hybrid_pairs.jsonl"
        pair_keys_verdicts = [
            ("hybrid_vs_bm25", "hybrid_vs_bm25_verdict"),
        ]
    else:
        raise ValueError(f"Unknown kind: {kind}")

    out_path = RESULTS / f"deepseek_judgments_{kind}_{area}.jsonl"

    pairs = [json.loads(l) for l in open(pairs_path)]
    done = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                done.add(json.loads(line)["q_idx"])
        print(f"[ds-judge {kind} {area}] resuming, {len(done)} done")

    load_dotenv()
    client = openai.OpenAI(
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url=DEEPSEEK_BASE_URL,
    )

    t0 = time.time()
    counts = {pk: {} for pk, _ in pair_keys_verdicts}
    parse_errors = 0

    with open(out_path, "a") as f_out:
        for i, p in enumerate(pairs, 1):
            if p["q_idx"] in done:
                continue
            entry = {
                "q_idx": p["q_idx"],
                "combo_id": p.get("combo_id"),
                "regime": p.get("regime"),
            }
            skip = False
            for pair_key, vfield in pair_keys_verdicts:
                if pair_key not in p:
                    skip = True
                    break
                letter = judge(client, p["question"], p[pair_key]["answer_a"], p[pair_key]["answer_b"])
                if letter == "PARSE_ERROR":
                    parse_errors += 1
                    print(f"[skip] q_idx={p['q_idx']} {pair_key} parse_error", flush=True)
                    skip = True
                    break
                verdict = map_to_system(letter, p[pair_key]["mapping"])
                entry[vfield] = verdict
                counts[pair_key][verdict] = counts[pair_key].get(verdict, 0) + 1
            if skip:
                continue
            f_out.write(json.dumps(entry) + "\n")
            f_out.flush()

            if i % 10 == 0:
                elapsed = time.time() - t0
                rate = i / elapsed * 60 if elapsed > 0 else 0
                eta = (len(pairs) - i) / rate if rate > 0 else 0
                usd = cost_usd(_TOTAL_IN_TOK, _TOTAL_OUT_TOK)
                print(f"[ds-judge {kind} {area}] {i}/{len(pairs)} — {rate:.1f}/min ETA {eta:.1f} min — ${usd:.4f}",
                      flush=True)

    print(f"\n=== DEEPSEEK {kind.upper()} {area.upper()} ===")
    for pk, c in counts.items():
        print(f"  {pk}: {dict(c)}")
    if parse_errors:
        print(f"PARSE_ERRORs: {parse_errors}")
    usd = cost_usd(_TOTAL_IN_TOK, _TOTAL_OUT_TOK)
    print(f"💰 Cost: ${usd:.4f} ({_TOTAL_IN_TOK} in / {_TOTAL_OUT_TOK} out)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["primary", "hybrid_bm25"])
    p.add_argument("area", choices=["csml", "matsci"])
    args = p.parse_args()
    run(args.kind, args.area)
