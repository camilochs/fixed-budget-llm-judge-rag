# Deviations from Pre-Registration

Per `preregistration_addendum_2026-05-23.md` Section 8: any deviation is recorded here with what/when/why/handling.

---

## Entry 1 — Bin-width sensitivity sweep (post-hoc → reported as exploratory)

**Date**: 2026-05-23 (same day as addendum)
**What**: The pre-registration locked ≤200 chars as the primary bin width for length-matched analysis. After observing the pre-registered result (CSML in-bin WR=50.0%, MatSci 56.1%), we additionally computed WR at bin widths {≤50, ≤100, ≤150, ≤300, ≤400}.
**Why**: The pre-reg result was inside the "ATTENUATED" zone for CSML. To distinguish "length-bias drives all of GA's advantage" from "length-bias drives only certain pairs", we examined the full distribution of bin widths. Without this sensitivity check, the single ≤200 result could be coincidental (one cutoff among many).
**Handling**: The pre-registered ≤200 result is reported FIRST in the paper (Results section). The bin sensitivity sweep is reported SECOND, explicitly labeled as exploratory analysis. The paper acknowledges that the sensitivity sweep was not pre-registered.
**Effect on conclusions**: Modifies the framing from "Composition Not Coverage" to "Domain-Dependent Mechanisms". This is a more conservative conclusion than the original (per-domain claims rather than universal claim), not a stronger one. Therefore not classified as post-hoc rescue.

---

## Entry 2 — Answer-Jaccard slicing within matched-bin (post-hoc → reported as exploratory)

**Date**: 2026-05-23
**What**: Within the pre-registered ≤200 matched-bin, we sliced pairs by quartile of lexical-Jaccard between GA and Greedy answers. Pre-registration did NOT include this analysis.
**Why**: To probe whether the matched-bin null result in CSML reflects (a) length being the sole driver, or (b) selection bias toward pairs where GA and Greedy converge on similar content (where neither method's composition can manifest). The Jaccard slice operationalizes this.
**Handling**: Reported as exploratory in the paper. Robustness check appended: 4 alternative specifications tested (Jaccard tertiles, Jaccard median-binary, cosine-quartiles, cosine-tertiles) and reported in supplementary.
**Effect on conclusions**:
- In MatSci, the "most distinct" bucket shows WR 60-66% robustly across 5 specifications → robust composition signal within matched-bin.
- In CSML, the lexical Jaccard slicing shows 62.5% in "most distinct" bucket but cosine slicing shows 45.8% (specification-dependent). Honest framing: composition signal is present under lexical distance but not under semantic distance in CSML; this is consistent with CSML answers occupying a narrower embedding-space region.

---

## Entry 3 — Bonferroni structure under new domain-dependent framing (discussion point, not deviation)

**Date**: 2026-05-23 (during gate review)
**What**: Under the original framing ("Composition Not Coverage"), the family of 4 primary tests (GA vs Greedy + GA vs MMR × CSML + MatSci) was Bonferroni-corrected at α=0.0125 per test.
**Why considered**: Under "Domain-Dependent Mechanisms" framing, an alternative inferential structure is "2 tests per domain at α=0.025" (Bonferroni for family of 2 within each domain).
**Handling**: We REPORT BOTH analyses. The pre-registered 4-test Bonferroni structure remains the primary inferential frame. The per-domain analysis is reported as secondary commentary. We do NOT change the primary inference threshold from α=0.0125 to α=0.025; that would be the kind of structure-shopping that defeats Bonferroni's purpose.
**Effect on conclusions**: Under pre-registered α=0.0125, 3 of 4 tests pass (CSML vs Greedy p=0.023 is marginal). Under per-domain α=0.025, all 4 tests pass. We report 3/4 pre-registered passes as the headline, with the per-domain 4/4 in commentary.

---

## Entry 4 — Robustness check on Jaccard slicing (saved 2026-05-23)

**Date**: 2026-05-23
**What**: Following Skeptic agent's defeater that the Jaccard slicing is post-hoc and may suffer from garden-of-forking-paths (e.g., why quartiles? why Jaccard?), we ran 4 alternative specifications.
**Why**: To test whether the Jaccard-Q1 result is an artifact of one specific choice.
**Handling**: Saved in `results/length_matched_robustness_alt_specs.json`. Reported in paper supplementary.
**Outcome**: MatSci's composition signal is robust to specification (60-66% in "most distinct" bucket across 5 specs); CSML's is fragile (62.5% in Jaccard but 45.8% in cosine). The paper reports both.

---

---

## Entry 5 — Spot-check stratification adjusted to actual distribution

**Date**: 2026-05-23
**What**: The pre-registration addendum assumed ~20% tie rate, calling for 11 ties (~5 per area) in the 50-pair stratified spot-check. Actual tie rate is 1.5% — only 3 ties per area available.
**Why**: Pre-reg estimate of tie rate was based on prior runs at higher LLM judge sensitivity. actual judge (Opus 4.7 API) is much more decisive.
**Handling**: Stratification revised to 14 GA + 8 Greedy + 3 ties per area = 25 per area = 50 total. This matches the actual decisive distribution (58/42 GA/Greedy) while using all available ties.
**Effect on conclusions**: None for primary inference. AC1 will be computed over 50 pairs as specified; the slight under-representation of ties (3 instead of 5 per area) reflects the empirical scarcity, not a methodological choice.

---

---

## Entry 6 — Additional ablation (random_fitness + no_constraints) added post-experiments

**Date**: 2026-05-23 (post Phase 2 completion)
**What**: Pre-registered ablations: `random_fitness` (predicted WR ∈ [48,52]%) and `no_subaspect` (predicted [50,56]%). Observed: random_fitness WR 37-43% (below predicted interval, below the [45%] anomaly threshold). To test the hypothesis that GA constraints (k≥3 cluster minimum, redundancy_threshold=0.80) push selection away from greedy when fitness signal is removed, we ran a 7th ablation: random_fitness + no_constraints (k=0, redundancy_threshold=0).
**Why**: Pre-reg locked "investigate if <45%". This is the investigation. If WR returns toward 50%, constraint-push hypothesis is supported; if stays <45%, mechanism is different.
**Handling**: Reported as mechanism check in paper, labeled as post-hoc (timestamped here).
**Effect on conclusions**: Will inform random_fitness narrative — either confirms "GA constraints + no signal = sub-greedy" mechanism, or opens new investigation.

---

---

## Entry 7 — Hybrid GA (ζ=0.3) experiment (post-hoc, motivated by BM25 finding)

**Date**: 2026-05-23 (post Phase 2.5 gate)
**What**: After observing BM25 outperforms pure semantic GA (~60% in both domains), we ran an 8th experiment: GA with the BM25-lexical component of the surrogate fitness activated (ζ=0.3, all other CONFIG_V3 weights unchanged). Generates new GA-hybrid answers; judges against three baselines (Greedy, BM25, original GA) per question.
**Why**: The BM25 finding suggested lexical signal is orthogonal to semantic composition. The ζ component of the fitness was pre-existing in the codebase but disabled (ζ=0) in CONFIG_V3. Activating it tests whether GA can integrate both signals.
**Predictions (locked BEFORE judging starts)**:
- Hybrid vs BM25: WR ∈ [45%, 60%]. >55% would be a clear win (hybrid surpasses pure lexical).
- Hybrid vs Greedy: WR ∈ [55%, 65%] (should maintain or improve over original GA's 57-59%).
- Hybrid vs original GA (ζ=0): WR ∈ [50%, 60%] (incremental improvement expected from added signal).
**Handling**: Reported in paper as post-hoc finding addressing BM25 result. Labeled exploratory because not in original pre-registration. The hybrid is a natural extension of the architecture, not a fishing expedition.
**Effect on conclusions**: If hybrid beats BM25, paper narrative becomes "Pure semantic GA loses to BM25; hybrid GA integrating both signals wins". If hybrid loses to BM25, paper framing remains "BM25 lexical is orthogonal to semantic composition; integration is non-trivial future work".

---

---

## Entry 8 — Hybrid ζ-sweep on MatSci (ζ=0.5)

**Date**: 2026-05-23 (post hybrid ζ=0.3 results)
**What**: Hybrid GA with ζ=0.3 closed the gap vs BM25 in CSML (40% → 57%, beats BM25) but only partially in MatSci (39% → 44%, still loses to BM25). Hypothesis: ζ=0.3 is sub-optimal for MatSci, which has denser technical terminology (material names, formulas) that benefits from higher lexical weight. Running ζ=0.5 on MatSci only.
**Why**: Test whether ζ requires domain-specific tuning. If ζ=0.5 brings MatSci hybrid vs BM25 to ≥50%, confirms H1 (ζ=0.3 too low). If it stays ≤50%, suggests other mechanisms (e.g., embedding-space limitation in MatSci) and reframing needed.
**Predictions (locked BEFORE judging)**:
- Hybrid (ζ=0.5) vs BM25 MatSci: WR ∈ [45%, 60%]. >50% would confirm domain-specific ζ tuning matters.
- Hybrid (ζ=0.5) vs Greedy MatSci: WR ∈ [60%, 70%] (similar to ζ=0.3 hybrid 65.7%).
- Hybrid (ζ=0.5) vs original GA MatSci: WR ∈ [55%, 70%].
**Handling**: Reported as exploratory in paper. If positive, paper notes "domain-specific ζ recommended"; if null, paper notes "MatSci's lexical signal requires more than simple ζ tuning".

---

---

## Entry 9 — Judge model swap (4.6 → 4.7)

**Date**: 2026-05-19 (at judging time, not previously logged here)
**What**: Primary pre-registration (`preregistration.md` line 23) specifies "Claude Opus 4.6 via API". Actual judging used Claude Opus 4.7 (the latest available model at execution time, May 2026).
**Why**: Opus 4.7 became available shortly after pre-reg was written. We chose to use the newer model for stronger judging baseline; not switching would have left a known-weaker judge.
**Handling**: Disclosed here and in paper §3.4. Pre-reg sentence stating "4.6" is superseded by the model actually used. All judging logs in `results/cost_*.json` confirm `claude-opus-4-7`.
**Effect on conclusions**: None claimed — both models are Anthropic Opus class.

---

## Entry 10 — Sample size doubled (100 → 200 questions per area)

**Date**: 2026-05-19 (between primary pre-reg and execution)
**What**: Primary pre-registration (`preregistration.md` line 17) specifies "100 multi-hop thematic questions, 10 per combo". Actual evaluation used 200 questions per area (10 questions per combo × 20 combos? or 20 per combo × 10 combos?). The corpus has 10 combos × 20 questions/combo = 200 per area.
**Why**: To increase statistical power and produce 10 questions per "paper triplet" (2 triplets per combo). Doubling does not change Bonferroni structure (still 4 primary tests).
**Handling**: Disclosed here. Paper §3.4 and §4.1 use the 200 number.
**Effect on conclusions**: Larger n tightens CIs but does not change directional conclusions.

---

---

## Entry 11 — Pre-registered test statistic correction (binomial → cluster bootstrap)

**Date**: 2026-05-23 (post-experiments, before submission)
**What**: Pre-registration (`preregistration.md` line 36) locked "One-sided cluster-bootstrap test (10,000 resamples by combo_id), Bonferroni-corrected α=0.0125". However, `analyze.py:106-108` computed and stored `scipy.stats.binomtest` one-sided p-values and used those for Bonferroni decisions. The cluster-bootstrap CIs were computed but the bootstrap p-value was never extracted. The four p-values reported in the original Block 1 table (0.023, 0.008, 0.003, 0.0006) are binomial, not cluster-bootstrap.
**Why**: Likely a coding oversight in `analyze.py`: cluster bootstrap was implemented for CIs but the p-value extraction reused the (independently computed) binomial test. Not detected until post-experiment audit during paper revision.
**Handling**: Paper Block 1 now reports two p-values per test — vanilla cluster bootstrap ($p^{\mathrm{V}}$, one-sided, 10k resamples) and wild-cluster bootstrap with Webb 6-point weights ($p^{\mathrm{W}}$). The binomial p-values are deprecated. Code: `scripts/all_bootstrap_pvalues.py` is the canonical computation; output in `results/all_bootstrap_pvalues.json`.
**Effect on conclusions**: Under wild-cluster $p^{\mathrm{W}}$, one of four primary tests passes Bonferroni at α=0.0125 (GADMEC vs MMR in CS/ML, $p^{\mathrm{W}}=0.0043$); two more pass at α=0.05 (MatSci vs MMR $p^{\mathrm{W}}=0.0201$; MatSci vs Greedy $p^{\mathrm{W}}=0.0394$); one fails both (CSML vs Greedy $p^{\mathrm{W}}=0.0515$). Hybrid GADMEC ($\zeta=0.3$): 5/6 comparisons pass Bonferroni at α=0.0125 under wild-cluster. BM25 dominance: MatSci passes Bonferroni ($p^{\mathrm{W}}=0.0007$), CSML at α=0.05 ($p^{\mathrm{W}}=0.0188$). Random-fitness ablation: passes Bonferroni in MatSci ($p^{\mathrm{W}}=0.0016$), at α=0.05 in CS/ML ($p^{\mathrm{W}}=0.0350$).

---

## Entry 12 — Wild-cluster bootstrap added as primary inference

**Date**: 2026-05-23
**What**: Wild-cluster bootstrap with Webb 6-point weights \cite{cameron2008boostrap}, implemented in `scripts/wild_cluster_bootstrap.py` and unified in `scripts/all_bootstrap_pvalues.py`. Applied to all comparisons: 4 primary, 2 BM25, 3 ablations × 2 areas, 6 hybrid (including hybrid_vs_BM25 / Greedy / pure-semantic GADMEC).
**Why**: $n_{\mathrm{clusters}}=10$ per area is at the lower edge of recommended validity for vanilla cluster bootstrap; wild-cluster with Webb weights is the standard correction (CGM 2008). Per-cluster heterogeneity ($\sigma \approx 12$\,pp across combinations) confirms the correction is non-trivial in our setting.
**Handling**: Both $p^{\mathrm{V}}$ (vanilla) and $p^{\mathrm{W}}$ (wild) are reported in Block 1 of the paper; Block 2 and Block 4 use $p^{\mathrm{W}}$ only because the secondary/exploratory framing does not require dual reporting. Discussion paragraph "Inference under cluster heterogeneity" (§6) frames the dual reporting as part of the methodological contribution, not a defect.
**Effect on conclusions**: see Entry 11 for the test-by-test outcome under $p^{\mathrm{W}}$.

---

---

## Entry 13 — ζ=0.5 MatSci hybrid follow-up withdrawn from main paper

**Date**: 2026-05-23 (paper revision)
**What**: Entry 8 pre-registered a MatSci-only ζ=0.5 hybrid follow-up (locked predictions vs BM25 [45, 60], vs Greedy [60, 70], vs original GA [55, 70]). The experiment was run and produced WR=49.5% vs BM25 (CI [43.5, 56.5] under non-cluster bootstrap), 65.3% vs Greedy, 63.5% vs original GA. After director feedback identifying domain-specific ζ tuning as "rescue framing," the follow-up was removed from the main paper.
**Why**: Reporting a per-domain ζ optimisation as a successful step toward closing the BM25 gap reads as post-hoc rescue, even when locked predictions are met. The hybrid ζ=0.3 contribution is the genuine integration finding; the ζ=0.5 follow-up is an exploratory tuning result that does not change the qualitative MatSci picture (hybrid still loses to BM25).
**Handling**: ζ=0.5 MatSci result remains in the released code archive and in `results/arxiv_matsci_hybrid_z50_judgments.jsonl` but is not cited or discussed in the main paper or appendix. Director decision documented here.

---

---

## Entry 14 — Second judge added (DeepSeek V4 Pro) for inter-judge agreement

**Date**: 2026-05-23 (post primary judging, after wild-cluster analysis)
**What**: Re-judged the four pre-registered primary tests (GA vs Greedy/MMR × CSML/MatSci) and the two hybrid-vs-BM25 comparisons with DeepSeek V4 Pro in thinking mode (different provider: Anthropic vs DeepSeek). Same prompt template (`GADMEC_JUDGE_PROMPT`), same A/B randomisation, same decisive-case rule. 200 pairs per comparison, n_common with Opus = 199-200 per cell.
**Why**: Single-judge protocol is the most-cited concern in LLM-as-judge evaluation. Pre-reg did not lock multi-judge replication, but the addition is an improvement, not a deviation — it strengthens inferential robustness without changing any primary outcome.
**Handling**: Reported as §5.6 "Inter-judge agreement" in the paper (new subsection in Results) and referenced in Limitations §7 "Judge robustness" (was "Single judge"). One sentence in the abstract. The DeepSeek judgments are released in `results/deepseek_judgments_*.jsonl`; inter-judge agreement statistics in `results/inter_judge_agreement.json`.
**Effect on conclusions**: STRONG positive evidence for judge robustness. All six comparisons show substantial inter-judge agreement (Cohen's κ 0.535-0.745, Gwet's AC1 0.663-0.826, raw 77-87%, WR Δ ≤5pp). Directional verdict matches in all six comparisons. Pre-registered effect sizes are preserved across judges. No primary inferential conclusion changes.
**Cost**: ~$0.65 USD DeepSeek V4 Pro API (75% launch discount valid through 2026-05-31).

---

---

## Entry 15 — Exact cluster sign-flip permutation test added

**Date**: 2026-05-24 (final pre-submission revision)
**What**: Implemented `scripts/cluster_permutation_test.py`: exact one-sided p-values via cluster sign-flip permutation, enumerating all $2^{10} = 1024$ sign assignments per area. Computed for all 4 primary tests, 2 BM25 secondary, and 6 hybrid comparisons. Output in `results/cluster_permutation_pvalues.json`.
**Why**: Reviewer-anticipation: wild-cluster bootstrap (Cameron 2008) is asymptotic and recommended for $n_{\mathrm{clusters}} \geq 20$--30. With $n=10$, our wild-cluster numbers could be challenged as small-sample artefacts. Cluster sign-flip permutation is exact under H0=0.5 (symmetry of cluster mean deviation), enumerable, and unaffected by cluster count. Including it pre-empts the "your own admission says your test is at the lower edge" objection.
**Handling**: Reported as 3rd p-value column ($p^{\mathrm{P}}$) in Block 1 alongside $p^{\mathrm{V}}$ and $p^{\mathrm{W}}$. Limitations §Cluster count rewritten to point to the permutation agreement (within 0.005 across primary tests) as evidence that wild-cluster results are not an artefact of small clusters.
**Effect on conclusions**: NONE — permutation p-values agree with wild-cluster within 0.005 on every primary test, 0.005 on hybrid_vs_BM25, and 0.01 across all tests. Same 1/4 primary passes Bonferroni 0.0125; same 5/6 hybrid passes Bonferroni-6. Permutation strengthens the inferential claim by removing the small-sample-asymptotics caveat.

---

(Future deviations to be appended here with the same template.)
