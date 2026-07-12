# Defense outline (up to 15 minutes)

1. **Problem and value (1.5 min):** users remember meaning, mood, or genre rather than exact titles.
2. **Dataset (1.5 min):** MovieLens 25M, 60k stratified movie sample, variance and limitations.
3. **Architecture (2 min):** embedding model, vector storage, indexing, query path.
4. **Iteration 1 (2 min):** MiniLM + exact cosine search as a quality reference.
5. **Vector analysis (1.5 min):** dimensionality, PCA explained variance, memory implications.
6. **Iterations 2–3 (2 min):** aggressive then moderate PCA + HNSW; explain the trade-offs.
7. **Evaluation (2 min):** recall@10, genre precision@10, p50/p95 latency, index size, hardware.
8. **Demo and conclusion (2.5 min):** real query, comparison table, chosen approach, next steps.

Mandatory conclusion: the exact baseline is appropriate for offline ground truth and small catalogs;
the optimized index is preferred for interactive inference only if measured recall meets the target.
Insert actual benchmark numbers from `experiments/results.csv` before presenting.
