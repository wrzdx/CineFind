# Experimental protocol and log

## Question

Can PCA plus HNSW reduce latency and index size on a 60,000-object catalog while retaining at least
0.90 recall@10 relative to exact search?

## Controlled protocol

- Same deterministically sampled catalog and MiniLM model in both iterations.
- 500 query movies sampled with seed 42; each movie's embedding acts as a reproducible query.
- The query movie itself is removed from results.
- Exact cosine neighbours provide reference relevance for ANN recall.
- Genre overlap provides a second, weak semantic relevance measure.
- Report median and p95 single-query latency; warm up the process before a final defense run.
- Run at least three repetitions on the presentation machine and report mean and variation.

## Iterations

| Iteration | Representation | Index | Purpose |
|---|---|---|---|
| 1 | MiniLM, 384-d float32 | Flat inner product | Quality reference |
| 2 | PCA, 128-d float32 | HNSW, M=32, efSearch=64 | Aggressive compression trial |
| 3 | PCA, 256-d float32 | HNSW, M=32, efSearch=128 | Recover recall while retaining speed |
| 4 | Full 384-d float32 | HNSW, M=32, efSearch=128 | Preserve quality; optimize latency only |
| 5 | Full 384-d float32 | HNSW, M=32, efSearch=512 | Final quality/latency tuning |

## Acceptance criteria

- Catalog contains at least 50,000 objects.
- HNSW recall@10 is at least 0.90.
- Optimized p50 latency or index size improves over baseline.
- Both quality and hardware costs are reported, including negative results.

## Threats to validity

Movie genres are incomplete and broad, self-queries are easier than free-form user questions, and
title/genre text is much sparser than production metadata. A manually curated query/relevance set
should therefore accompany automated benchmarking. Never invent benchmark values: populate the
results table only by running the evaluator on the actual defense hardware.

## Recorded findings on the development machine

The 128-d run achieved recall@10 0.675, p50 0.257 ms, and a 44.87 MB HNSW index versus 8.177 ms
and 87.89 MB for exact search. The 256-d run improved recall to 0.7802 with p50 0.732 ms and a
74.17 MB index. The full-dimensional final run reached recall 0.7844 and p50 2.889 ms; its graph
was 103.47 MB, larger than the exact index. Genre precision stayed close to the exact baseline.

The 0.90 recall target was not met. Therefore the evidence supports exact search for this 60k
catalog when neighbour identity is important; HNSW is suitable only when lower latency matters
more and weak genre relevance is acceptable. Identical or near-tied sparse title/genre records may
also depress identity-based recall, so a human relevance set is the next evaluation priority.
