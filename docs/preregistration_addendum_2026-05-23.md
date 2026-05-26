# GADMEC — Pre-registration Addendum

**Date**: 2026-05-23T23:46Z (UTC, locked before any new experiment runs)
**Author**: Camilo Chacón Sartori
**Supersedes**: nothing; extends `preregistration.md` (dated 2026-05-19)
**Status**: Locked before launching ablations, BM25 baseline, and 50-pair spot-check. Any deviation documented as post-hoc.

This addendum is written **before** executing:
- 2 ablation conditions on corpus (`random_fitness`, `no_subaspect`) × 2 areas
- BM25 retrieval baseline (4th retrieval method, standalone) × 2 areas
- 50-pair Gwet's AC1 spot-check by director
- Length-matched robustness analysis on existing pairs

It locks hypotheses, predictions, analysis plan, and decision rules for these analyses so that none can be re-cast as post-hoc after seeing results.

---

## 1. Bonferroni structure (locked)

The primary family remains the **4 tests from preregistration.md** (GA vs Greedy + GA vs MMR × 2 areas), Bonferroni-protected at α=0.0125 per test.

**Ablations and BM25 are secondary and descriptive**:
- Reported as win rate point estimates + 95% bootstrap CIs (no p-values for inference, no Bonferroni protection)
- Purpose: mechanism characterization, not significance testing
- Effect sizes (Cohen's h) reported alongside

Justification: extending Bonferroni to all 8+ tests inflates β catastrophically; descriptive-only secondaries are the honest framing for mechanism evidence.

## 2. Hypotheses (locked, with directional predictions)

### S1. Ablation `random_fitness`

GA's surrogate fitness is replaced with uniform random scoring during selection; all other machinery (BRKGA decoder, redundancy filter, cluster constraint, sub-aspect coverage) retained.

**Prediction**: WR(GA[random_fitness] vs Greedy) ∈ [48%, 52%] (i.e., indistinguishable from random selection under the fixed-budget constraint).

**Interpretation rules**:
- If observed WR ∈ [45%, 55%]: prediction confirmed — fitness signal is necessary for GA's advantage
- If observed WR > 55%: GA topology + operators contribute beyond fitness signal; this is a NEW finding to report honestly (mechanism narrative complicates, paper claims must adapt)
- If observed WR < 45%: anomaly; random selection should not lose to greedy systematically. Investigate flag implementation; do NOT report until verified.

### S2. Ablation `no_subaspect`

GA's surrogate fitness component ε (sub-aspect coverage) is set to 0; other weights (α coverage, β diversity, δ coherence) unchanged.

**Prediction**: WR(GA[no_subaspect] vs Greedy) ∈ [50%, 56%] (degraded but not collapsed — sub-aspect coverage contributes but is not the sole driver).

**Interpretation rules**:
- If observed WR ≈ full GA (57-59% range): sub-aspect component is inert; the "ε is mis-specified" defeater is confirmed. Report honestly; the surrogate has 3 effective components, not 4.
- If observed WR drops to ≤50%: sub-aspect coverage is the dominant component. Composition story refines to "diverse aspect coverage matters most".
- If observed WR ∈ [50%, 56%]: partial degradation; sub-aspect is contributory but not dominant.

### S3. BM25 retrieval baseline (standalone)

BM25 (`precompute_bm25` + `bm25_score_plan` from `calibration.py`) used as a 4th retrieval method, selecting chunks by BM25 score until 2000-token budget is filled. **NOT** integrated into GA fitness (ζ=0 retained in GA config).

**Prediction**: BM25 competes most strongly in MatSci (terminology-dense, lexical signal favored). GA expected to outperform BM25 in CS/ML (semantic, methodological language); GA may tie or underperform BM25 in MatSci nicho combos.

**Honest framing if BM25 wins MatSci**:
> "GA outperforms semantic baselines (Greedy, MMR) across domains; on terminology-dense MatSci, lexical BM25 retrieval is competitive, suggesting GA's advantage is largest where semantic diversity matters."

This is reported in the abstract if it occurs, not hidden.

### S4. Length-matched robustness

**Hypothesis**: GA's advantage persists when restricted to pairs where |len(ans_GA) − len(ans_Greedy)| ≤ 200 chars (~50 tokens, ≈ matched-output bin).

**Empirical sample size** (verified BEFORE locking this analysis, see `results/length_diff_distribution.json`):
- CSML decisive pairs in bin: n = 96
- MatSci decisive pairs in bin: n = 107

Both ≥ 80, so **bin-based win-rate with cluster bootstrap CI is the primary method**.

**Decision rule**:
- If WR within bin ≥ 55% in both areas: length-bias defeater fully neutralized
- If WR within bin ∈ [50%, 55%]: defeater attenuated but not killed; report and discuss
- If WR within bin < 50% in any area: length-bias defeater confirmed; primary claims must be reframed in Discussion + Limitations

**Optional supplementary**: logistic regression `P(GA wins) ~ length_diff + length_diff² + area` reported as Appendix sensitivity.

## 3. AC1 sample composition (locked)

50-pair stratified sample, composition **matched to overall GA-vs-Greedy distribution** across both areas pooled:
- GA-decisive wins: 29 pairs
- Greedy-decisive wins: 11 pairs
- Ties: 11 pairs

(Counts proportional to ~58% / ~22% / ~20% distribution, rounded to total 51 → drop 1 from largest stratum if exact 50 needed.)

Justification: AC1 must reflect the distribution the judge sees in production; oversampling ties artificially inflates AC1, oversampling decisives biases it.

**Per-area stratification**: 25 pairs from CSML + 25 from MatSci, with the 29/11/11 split applied proportionally to each (so ~14-15 GA + ~5-6 Greedy + ~5-6 ties per area).

**Secondary statistic**: AC1 conditional on decisive-only pairs (n=40) reported as robustness check.

**Reporting**:
- Primary: AC1 with 95% bootstrap CI (1000 resamples)
- Disagreement breakdown: 3×3 matrix (judge: GA/tie/Greedy × director: GA/tie/Greedy)
- Position-symmetry audit: subset where A-position was GA vs A-position was baseline, report WR within each
- Cohen's κ reported as conventional reference; **not used as primary** (CI too wide on n=50)

## 4. FATAL defeater criterion (locked)

A defeater identified during any phase-gate review is classified as **FATAL** if AND ONLY IF it meets at least one of:

(a) **Directional reversal**: the defeater identifies a confound that, if controlled, would reverse the directional conclusion of a primary test (e.g., GA win → GA loss).

(b) **Data integrity**: the defeater identifies a data integrity issue — wrong file used, leakage between train/test, judge contamination (judge model has seen the questions during training), or systematic bug in pipeline.

(c) **Statistical assumption violation**: the defeater identifies a violation of an assumption of the statistical test used (e.g., non-independence violating bootstrap clustering, miscoded outcomes).

**Decision authority**: a defeater is FATAL only if BOTH the Scientist and Skeptic agents classify it as FATAL in their gate review. A single-agent FATAL classification triggers **director adjudication** — Camilo decides binarily (FATAL or not) with one paragraph of reasoning, no agent vote required for the director's call.

Non-FATAL defeaters: noted in paper Limitations, but do not block phase advancement.

## 5. BM25 implementation parity (locked)

Before running BM25 baseline, the implementation must satisfy:
- Same chunk corpus (the candidates loaded by `run_arxiv.py`)
- Same top-100 cosine retrieval as initial candidate pool (the retrieval narrows; BM25 ranks within this pool, same as greedy/MMR)
- Same query preprocessing (whitespace + lowercase tokenizer via `_tokenize` in `calibration.py:46`)
- Same 2000-token budget with `budget_fill=True` semantics
- IDF computed from same chunk corpus

Any deviation from these parities is documented and the BM25 result is downgraded to "exploratory comparison" rather than "baseline".

## 6. Pre-existing evidence (verified pre-launch)

The following empirical facts about are locked at addendum time:
- 200 questions per area, 400 total pairs
- Win rates GA: CSML vs Greedy 57.4% (p=0.023, marginal); CSML vs MMR 60.1% (p=0.003 ✓); MatSci vs Greedy 58.9% (p=0.008 ✓); MatSci vs MMR 61.7% (p=0.0006 ✓). 3/4 Bonferroni-significant.
- Cluster bootstrap by combo_id, 10k resamples
- Token budget verified fixed: GA=1979 tok median, Greedy=1986, MMR=1984 (CSML); 1973/1979/1982 (MatSci). All methods fill ~99% of 2000-tok budget
- Output cap: max_completion_tokens=300 across methods
- Output char distribution: GA median CSML=904 vs Greedy=840 (Wilcoxon p=0.008); MatSci 934 vs 821 (p=0.0004)
- Length-diff distribution: |diff| ≤ 200 char in 96/200 CSML decisive pairs, 107/200 MatSci decisive pairs

## 7. Order of execution (locked)

1. Length-distribution check ✓ DONE before this addendum (verified n above)
2. Pre-reg addendum committed ✓ THIS document
3. Fase 1 scripts implemented + tested
4. Operator-diff sanity check n=10 on each ablation config
5. Launch 6 experiments paralelo
6. Director spot-check
7. Length-matched + AC1 analysis
8. Paper writing (no claim from secondary analyses written before Phase 2.5 gate passes)

## 8. Deviation policy

Any deviation from this addendum is recorded as a dated entry in a `deviations.md` file with: what was changed, when, why, and how the paper section handles it explicitly. Silent deviation = methodological failure.

---

**End of addendum. Locked.**
