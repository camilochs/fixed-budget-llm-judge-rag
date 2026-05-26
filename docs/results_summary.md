# GADMEC — Results Summary

**Pre-registration**: `docs/preregistration.md`
**Sample**: n=200 per area (10 combos × 20 questions each)
**Judge**: Claude Opus 4.7 via API (no temperature param), randomized A/B positions
**Bonferroni α** = 0.0125 (4 primary tests: 2 areas × 2 baselines)
**Inference**: cluster bootstrap by combo_id, 10000 resamples

## CS/ML (n=200)

### Overall

| Comparison | GA | Base | Tie | WR (decisive) | 95% bootstrap CI | Cohen's h | p (binomial 1-sided) | Bonferroni |
|---|---|---|---|---|---|---|---|---|
| GA vs GREEDY | 113 | 84 | 3 | **57.4%** | [50.0–64.8%] | 0.148 | 0.0229 | ✗ |
| GA vs MMR | 119 | 79 | 2 | **60.1%** | [54.5–66.5%] | 0.203 | 0.0027 | ✓ |

### Stratified by regime (descriptive)

| Regime | vs Greedy WR (95% CI) | vs MMR WR (95% CI) |
|---|---|---|
| top | 58.6% [47.5–68.7%] | 56.6% [51.0–62.2%] |
| nicho | 56.1% [45.9–66.7%] | 63.6% [54.0–73.5%] |

## Materials Science (n=200)

### Overall

| Comparison | GA | Base | Tie | WR (decisive) | 95% bootstrap CI | Cohen's h | p (binomial 1-sided) | Bonferroni |
|---|---|---|---|---|---|---|---|---|
| GA vs GREEDY | 116 | 81 | 3 | **58.9%** | [50.5–66.8%] | 0.179 | 0.0076 | ✓ |
| GA vs MMR | 121 | 75 | 4 | **61.7%** | [53.3–71.1%] | 0.237 | 0.0006 | ✓ |

### Stratified by regime (descriptive)

| Regime | vs Greedy WR (95% CI) | vs MMR WR (95% CI) |
|---|---|---|
| top | 55.1% [44.0–66.7%] | 60.4% [50.5–70.2%] |
| nicho | 62.6% [50.5–71.7%] | 63.0% [50.0–79.0%] |

## Cost

| Area | Input tokens | Output tokens | USD | EUR |
|---|---|---|---|---|
| csml | 16,304 | 2,731 | $0.45 | €0.41 |
| matsci | 221,211 | 31,988 | $5.72 | €5.26 |
| csml | 204,083 | 28,559 | $5.20 | €4.79 |
| matsci | 404,687 | 59,031 | $10.50 | €9.66 |
| **Total** | | | **$21.87** | **€20.12** |
