# Fixed-Budget, Cluster-Aware LLM-as-a-Judge Standard for RAG

Code, prompts, and experimental artifacts for the multi-hop RAG study
*"A Fixed-Budget, Cluster-Aware Standard for LLM-as-a-Judge Evaluation:
A Multi-Hop RAG Stress Test"*.

The repository stress-tests an LLM-as-a-judge measurement standard with
**GADMEC** (Genetic Algorithm Decoder for Multi-hop Evidence Composition),
a BRKGA-style evidence selector evaluated against `greedy`, `MMR`, `BM25`,
and a lexical–semantic hybrid baseline on 400 multi-hop questions across
two arXiv subcorpora (CS/ML, Materials Science).

The repository ships the algorithm, the judge prompt and pipeline, the
pre-registration, all raw judge outputs, and the statistical analyses.
Paper sources (`.tex`, compiled PDFs, figure sources) are intentionally
**not** included.

## Layout

```
src/gadmec/      GA / BRKGA decoder, calibration, judge prompt, corpus builders
scripts/         Experiment drivers: run_*, judge_*, generate_*, analyze_*
data/            Questions, manifests, splits, chunks, embeddings (LFS)
results/         Judge pairs, raw judgments, bootstrap, calibration, costs
docs/            Pre-registration, deviations, methodology notes, human eval
pyproject.toml   Python deps (uv)
```

Key entry points:

- `src/gadmec/ga.py` — BRKGA decoder (population, elites, mutants, evidence-plan fitness).
- `src/gadmec/judge_prompt.py` — LLM-as-a-judge prompt with ties enabled.
- `src/gadmec/calibration.py` — surrogate fitness (coverage, diversity, cost, coherence, sub-aspect, BM25).
- `scripts/run_arxiv.py` — main GADMEC run on the arXiv corpora.
- `scripts/judge_api.py` — Opus judge pipeline (semantic, with ties).
- `scripts/analyze.py` + `scripts/cluster_permutation_test.py` + `scripts/wild_cluster_bootstrap.py` — statistical inference (cluster-aware).
- `docs/preregistration.md` — pre-registered hypotheses and design.

## Large files (Git LFS)

The chunked corpora and sentence-transformer embeddings are tracked with
[Git LFS](https://git-lfs.github.com/) (~250 MB total):

```
data/corpus_*_chunks.jsonl
data/embeddings_*.npz
```

Install LFS once before cloning:

```bash
brew install git-lfs   # or apt/yum equivalent
git lfs install
git clone git@github.com:camilochs/fixed-budget-llm-judge-rag.git
```

## PDFs are not redistributed

The ~9 GB of source PDFs are not in the repo. Reconstruct them from the
arXiv IDs stored in `data/papers_*.jsonl`:

```bash
uv run scripts/fetch_pdfs.py \
    --manifest data/papers_arxiv_csml.jsonl \
    --out data/pdfs
uv run scripts/fetch_pdfs.py \
    --manifest data/papers_arxiv_matsci.jsonl \
    --out data/pdfs
```

The fetcher honors a 3 s delay between requests.

## Reproducing the paper results

```bash
uv sync --extra llm --extra tuning
export ANTHROPIC_API_KEY=...
export OPENAI_API_KEY=...                 # only for deepseek/secondary judge

# 1. (Optional) Rebuild PDFs and chunks
uv run scripts/fetch_pdfs.py --manifest data/papers_arxiv_csml.jsonl --out data/pdfs
uv run scripts/build_corpus.py
uv run scripts/build_chunks.py

# 2. Run GADMEC and baselines (semantic, BM25, hybrid, ablations)
uv run scripts/run_arxiv.py
uv run scripts/run_bm25.py
uv run scripts/run_hybrid.py
uv run scripts/run_ablation.py

# 3. Judge pairs with Opus (ties enabled, randomized position)
uv run scripts/judge_api.py

# 4. Statistical analysis
uv run scripts/analyze.py
uv run scripts/cluster_permutation_test.py
uv run scripts/wild_cluster_bootstrap.py
uv run scripts/all_bootstrap_pvalues.py
```

Raw judgments and pair files are already provided in `results/`, so step 4
can be run without re-running the (paid) judge calls.

## Headline numbers (n=200 per area)

Semantic GADMEC vs. baselines, cluster-aware bootstrap by `combo_id`,
Bonferroni α=0.0125 across 4 primary tests:

| Area | vs Greedy WR | vs MMR WR | Bonferroni |
|---|---|---|---|
| CS/ML | 57.4% | 60.1% | MMR only |
| MatSci | 58.9% | 61.7% | both |

Full tables (including stratified regimes, BM25 comparisons, ablations,
length-matched robustness, inter-judge agreement, and cost) are in
`docs/results_summary.md` and the JSONs under `results/`.

## License

MIT. See `LICENSE`.
