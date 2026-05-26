# GADMEC Benchmark Construction Methodology

## Algorithm 1: Corpus Construction

```
Input: ArXiv category query Q, date range [d_start, d_end], target size N
Output: Corpus C = {c_1, ..., c_M} of section-level chunks

1. QUERY ArXiv API with Q, sorted by submittedDate (descending)
2. DOWNLOAD first N papers with valid PDFs
   - Retry failed downloads up to 3 times with exponential backoff
   - Skip papers without extractable text
   - ASSERT |papers| = N (fail if insufficient)

3. FOR each paper p_i:
   a. PARSE PDF using font-size heuristic to detect section headers
      - Match headers against known patterns (Introduction, Methods, 
        Results, Experiments, Discussion, Conclusion, etc.)
      - Fallback to IEEE all-caps detection if < 2 sections found
      - Fallback to page-level chunking if section detection fails
   b. DISCARD sections: References, Acknowledgments, Appendix
   c. CHUNK remaining sections:
      - Target: 1600 chars per chunk, max 2400 chars
      - Overlap: 200 chars between consecutive chunks
      - Break at sentence boundaries (nearest period)
   d. EMIT chunks with metadata: {text, title, section_name, paper_id, arxiv_id}

4. COMPUTE embeddings: all-MiniLM-L6-v2, batch size 256
5. SAVE manifest: {query, date_range, paper_ids, checksum, section_distribution}

Reproducibility guarantee: Fixed query + date range + sort order + 
saved ArXiv IDs → identical corpus reconstruction.
```

## Algorithm 2: Multi-Hop Question Generation

```
Input: Papers P = {p_1, ..., p_N} with abstracts, target K questions
Output: Questions Q = {q_1, ..., q_K}

1. EMBED abstracts using all-MiniLM-L6-v2
2. CLUSTER papers into G groups using k-means (G = 60, seed = 42)
   - Discard clusters with < 3 papers
   - Shuffle cluster order (deterministic seed)

3. questions_per_cluster ← ceil(K / |valid_clusters|)

4. FOR each cluster g_j:
   a. SELECT up to 5 papers from g_j
   b. CONSTRUCT context: title + abstract (truncated to 500 chars) per paper
   c. PROMPT LLM (GPT-5.4-mini, T=0.7):
      "Generate {questions_per_cluster} research questions that:
       - Require synthesizing information across ≥ 2 papers
       - Ask about relationships, comparisons, or connections
       - Are specific (15-30 words)
       - Cover: methodology, results, theory, implications"
   d. PARSE JSON array from response
   e. APPEND to Q

5. TRUNCATE Q to exactly K questions
6. ASSERT |Q| = K

Design choices:
- LLM sees only titles + abstracts → questions target cross-paper 
  synthesis, not single-paragraph lookup
- Cluster-based generation → questions span related but distinct papers
- Temperature 0.7 → diversity without hallucination
```

## Algorithm 3: GADMEC Evaluation Pipeline

```
Input: Corpus C, embeddings E, questions Q, config θ
Output: Pairwise judgments J

1. FOR each question q_i:
   a. ENCODE q_i with all-MiniLM-L6-v2
   b. COMPUTE cosine similarity to all chunks
   c. SELECT top-100 candidates by similarity
   
   d. DECOMPOSE q_i into 3-5 sub-aspects using LLM (cached)
   e. EMBED sub-aspects
   
   f. GENERATE three evidence plans:
      - plan_greedy ← top-k budget-fill (2000 token budget)
      - plan_mmr ← Maximal Marginal Relevance (λ = 0.5, 2000 tokens)
      - plan_ga ← BRKGA evolution (Algorithm 4)
   
   g. GENERATE answers: same LLM (GPT-5.4-mini, T=0, seed=42) 
      for all three plans
   
   h. BLIND RANDOMIZE: randomly assign answers to positions A/B
      (deterministic seed per question)
   
   i. SAVE pair: {question, answer_a, answer_b, mapping, metadata}

2. JUDGE pairs using Opus 4.6 agent IN CONVERSATION (not API):
   - Holistic evaluation: correctness, completeness, evidence, clarity
   - Three verdicts: WINNER A, WINNER B, or TIE
   - Ties always allowed (never forced choice)
   - Map A/B back to system names using saved mapping

3. AGGREGATE:
   - Win rate = GA_wins / (GA_wins + baseline_wins) [excluding ties]
   - Two-sided binomial test, Bonferroni α = 0.025 for 2 comparisons
   - Report: wins, losses, ties, win rate, p-value, 95% CI
```

## Algorithm 4: BRKGA Evidence Selection (existing, for reference)

```
Input: Candidates X = {x_1, ..., x_100}, query embedding e_q, 
       sub-aspect embeddings S, config θ
Output: Evidence plan P* = {selected chunk indices}

1. INITIALIZE population of 20 individuals:
   - 50% biased by query similarity
   - 50% random
   - Each individual: vector of 100 random keys ∈ [0,1]

2. FOR generation t = 1 to 50:
   a. DECODE each individual into evidence plan:
      - Sort chunks by random key priority
      - Phase 1 (redundancy filter): add chunks if cosine similarity 
        to all selected chunks < threshold (0.80)
      - Phase 2 (cluster fill): if < min_clusters (3) represented,
        add chunks from underrepresented k-means clusters
      - Stop when token budget (2000) is reached
   
   b. EVALUATE fitness:
      f(P) = α·coverage + β·diversity + γ·cost + δ·coherence 
             + ε·sub_aspect_coverage + ζ·BM25
      where:
        coverage = mean cosine_sim(selected, query)
        diversity = 1 - mean pairwise_sim(selected)
        cost = 1 - tokens_used/budget
        coherence = cosine_sim(centroid(selected), query)
        sub_aspect_coverage = mean of max_sim per sub-aspect
        BM25 = sigmoid-normalized lexical score
   
   c. SELECT: 20% elite, 15% random mutants, 65% crossover
      - Crossover: biased toward elite parent (85% inheritance)
   
   d. EARLY STOP if no improvement for 15 generations

3. RETURN best individual's decoded evidence plan P*
```

## Experimental Parameters

| Parameter | Value | Justification |
|-----------|-------|---------------|
| Papers per corpus | 500 | Sufficient for diverse retrieval pool |
| ArXiv date range | 2023-01 to 2024-06 | Recent, reproducible |
| Sort order | submittedDate desc | Deterministic (not relevance) |
| Chunk size | 1600 chars target | ~400 tokens, fits 5 chunks in budget |
| Chunk overlap | 200 chars | Preserves context across boundaries |
| Questions per corpus | 250 | Matches prior work, sufficient power |
| Embedding model | all-MiniLM-L6-v2 | Standard, reproducible, fast |
| Top-k candidates | 100 | Sufficient search space for GA |
| Token budget | 2000 | Standard RAG context window |
| GA population | 20 | Balances exploration vs cost |
| GA generations | 50 max | Early stop at 15 stagnant |
| Redundancy threshold | 0.80 | Rejects near-duplicate chunks |
| Min clusters | 3 | Forces evidence diversity |
| Generator LLM | GPT-5.4-mini (T=0, seed=42) | Deterministic, same for all methods |
| Judge | Opus 4.6 agent in conversation | Ties allowed, holistic evaluation |
| Statistical test | Two-sided binomial, Bonferroni α=0.025 | Conservative, two comparisons |
