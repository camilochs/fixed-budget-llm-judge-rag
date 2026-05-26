"""Judge  pairs with Opus 4.6 via API at T=0 (single-pass).

Differences vs judge_v2_api.py:
  - Reads results/arxiv_{area}_pairs.jsonl (with combo_id + regime preserved).
  - Writes results/arxiv_{area}_judgments_api.jsonl with combo_id + regime.

Notes for downstream analysis:
  - Single pass — positions A/B already randomized in run_arxiv.py.
  - For per-regime (top/nicho) stratification, use the combo_id/regime in each entry.

Usage:
    python scripts/judge_api.py csml
    python scripts/judge_api.py matsci
    python scripts/judge_api.py both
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

# Claude Opus 4.7 pricing (USD per million tokens), 2026
JUDGE_MODEL = "claude-opus-4-7"
PRICE_IN_PER_MTOK_USD = 15.0
PRICE_OUT_PER_MTOK_USD = 75.0
USD_TO_EUR = 0.92  # approximate exchange rate

# Module-level running totals (per process)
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
            # Catch APIStatusError as a broad net for 5xx including 529 Overloaded
            if attempt < max_retries - 1:
                # Backoff schedule: 15s, 30s, 60s, 120s, 240s, 300s, 300s, 300s
                wait = min(300, 15 * (2 ** attempt))
                print(f"  retry {attempt+1}/{max_retries} after {wait}s ({type(e).__name__})",
                      file=sys.stderr, flush=True)
                time.sleep(wait)
            else:
                raise


def run(area_key: str):
    pairs_path = RESULTS / f"arxiv_{area_key}_pairs.jsonl"
    out_path = RESULTS / f"arxiv_{area_key}_judgments_api.jsonl"

    pairs = []
    with open(pairs_path) as f:
        for line in f:
            pairs.append(json.loads(line))

    already_done = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                already_done.add(json.loads(line)["q_idx"])
        print(f"[{area_key}] resuming, {len(already_done)} already done", flush=True)

    load_dotenv()
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    counts = {
        "ga_vs_greedy": {"ga": 0, "greedy": 0, "tie": 0, "parse_error": 0},
        "ga_vs_mmr":    {"ga": 0, "mmr": 0, "tie": 0, "parse_error": 0},
    }
    counts_by_regime = {"top": {"greedy": {}, "mmr": {}}, "nicho": {"greedy": {}, "mmr": {}}}
    parse_errors = 0
    t0 = time.time()

    with open(out_path, "a") as f_out:
        for i, p in enumerate(pairs, 1):
            if p["q_idx"] in already_done:
                continue

            letter_g, _ = judge(client, p["question"], p["ga_vs_greedy"]["answer_a"], p["ga_vs_greedy"]["answer_b"])
            letter_m, _ = judge(client, p["question"], p["ga_vs_mmr"]["answer_a"], p["ga_vs_mmr"]["answer_b"])

            if letter_g == "PARSE_ERROR" or letter_m == "PARSE_ERROR":
                parse_errors += 1
                print(f"[skip] q_idx={p['q_idx']} parse_error (greedy={letter_g}, mmr={letter_m}) — will retry on resume", flush=True)
                continue

            verdict_g = map_to_system(letter_g, p["ga_vs_greedy"]["mapping"])
            verdict_m = map_to_system(letter_m, p["ga_vs_mmr"]["mapping"])
            regime = p.get("regime", "unknown")

            counts["ga_vs_greedy"][verdict_g] = counts["ga_vs_greedy"].get(verdict_g, 0) + 1
            counts["ga_vs_mmr"][verdict_m] = counts["ga_vs_mmr"].get(verdict_m, 0) + 1
            if regime in counts_by_regime:
                counts_by_regime[regime]["greedy"][verdict_g] = counts_by_regime[regime]["greedy"].get(verdict_g, 0) + 1
                counts_by_regime[regime]["mmr"][verdict_m] = counts_by_regime[regime]["mmr"].get(verdict_m, 0) + 1

            entry = {
                "q_idx": p["q_idx"],
                "combo_id": p.get("combo_id"),
                "regime": regime,
                "ga_vs_greedy_verdict": verdict_g,
                "ga_vs_mmr_verdict": verdict_m,
            }
            f_out.write(json.dumps(entry) + "\n")
            f_out.flush()

            if i % 10 == 0:
                elapsed = time.time() - t0
                rate = i / elapsed * 60 if elapsed > 0 else 0
                eta_min = (len(pairs) - i) / rate if rate > 0 else 0
                usd = cost_usd(_TOTAL_IN_TOK, _TOTAL_OUT_TOK)
                eur = usd * USD_TO_EUR
                print(f"[{area_key}] {i}/{len(pairs)} done — {rate:.1f} pairs/min, ETA {eta_min:.1f} min — running cost ${usd:.2f} / €{eur:.2f} ({_TOTAL_IN_TOK} in / {_TOTAL_OUT_TOK} out tokens)", flush=True)

    print(f"\n=== {area_key.upper()}  (API T=0) ===")
    for cmp_name, d in counts.items():
        ga = d.get("ga", 0)
        base = d.get("greedy" if cmp_name == "ga_vs_greedy" else "mmr", 0)
        tie = d.get("tie", 0)
        decisive = ga + base
        wr = ga / decisive * 100 if decisive else 0
        total = ga + base + tie
        tie_rate = tie / total * 100 if total else 0
        print(f"{cmp_name}: GA={ga}, Base={base}, Tie={tie} → WR decisive: {wr:.1f}%, tie rate: {tie_rate:.1f}%")

    print(f"\n--- Stratified by regime ---")
    for regime in ["top", "nicho"]:
        for baseline in ["greedy", "mmr"]:
            d = counts_by_regime[regime][baseline]
            ga = d.get("ga", 0)
            base = d.get(baseline, 0)
            tie = d.get("tie", 0)
            decisive = ga + base
            wr = ga / decisive * 100 if decisive else 0
            print(f"  {regime} vs {baseline}: GA={ga}, Base={base}, Tie={tie} → WR decisive: {wr:.1f}%")

    if parse_errors:
        print(f"PARSE_ERROR pairs (skipped, will retry on next run): {parse_errors}")

    # Final cost summary for this area, append to cumulative log
    usd = cost_usd(_TOTAL_IN_TOK, _TOTAL_OUT_TOK)
    eur = usd * USD_TO_EUR
    print(f"\n💰 Cumulative cost (this process): ${usd:.2f} USD / €{eur:.2f} EUR — {_TOTAL_IN_TOK} in / {_TOTAL_OUT_TOK} out tokens")

    cost_log_path = RESULTS / "cost_judging.json"
    log_entries = []
    if cost_log_path.exists():
        with open(cost_log_path) as f:
            log_entries = json.load(f)
    log_entries.append({
        "area": area_key,
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input_tokens": _TOTAL_IN_TOK,
        "output_tokens": _TOTAL_OUT_TOK,
        "cost_usd": round(usd, 4),
        "cost_eur": round(eur, 4),
        "pricing_usd_per_mtok": {"input": PRICE_IN_PER_MTOK_USD, "output": PRICE_OUT_PER_MTOK_USD},
        "model": JUDGE_MODEL,
    })
    with open(cost_log_path, "w") as f:
        json.dump(log_entries, f, indent=2)
    print(f"Cost log → {cost_log_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("area", choices=["csml", "matsci", "both"])
    args = p.parse_args()
    if args.area in ("csml", "both"):
        run("csml")
    if args.area in ("matsci", "both"):
        run("matsci")
