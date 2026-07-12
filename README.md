# CineFind — semantic search for movies

CineFind searches movies by meaning rather than exact keywords. A query such as
`space adventure with robots` can retrieve science-fiction titles even when the query words are
not present in a title. The project is intentionally reproducible: it downloads an open dataset,
builds two indexes, measures quality/latency/memory, and serves the selected index in a small UI.

## Value proposition

Streaming catalog users often remember a plot, mood, era, or genre but not a title. CineFind is a
prototype for catalog discovery, customer-support search, and cold-start recommendations. The
current dataset contains title and genre metadata; plot descriptions can be plugged into the same
pipeline later without changing the indexing layer.

## Architecture

`MovieLens 25M -> cleaning -> text representation -> MiniLM embeddings -> FAISS index -> search UI`

Two iterations are evaluated:

1. **Exact baseline:** 384-dimensional float32 embeddings and `IndexFlatIP`. It provides the
   reference nearest neighbours and perfect ANN recall, but scans every vector.
2. **Optimized:** PCA-compressed normalized embeddings and `IndexHNSWFlat`. It reduces vector
   memory and latency while trading a small amount of recall for speed.

## Quick start

Install Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/), then run:

```powershell
uv sync --extra dev
uv run cinefind download
uv run cinefind build --limit 60000
uv run cinefind evaluate --queries 500
uv run streamlit run app.py
```

The first build downloads the embedding model and can take time on CPU. For a quick smoke test use
`--limit 2000`; the final report must be produced with at least 50,000 objects.

## Reproducibility

All generated files go to `data/` and `artifacts/` and are excluded from Git. Run parameters and
hardware information are written to `artifacts/manifest.json`; benchmark rows are appended to
`experiments/results.csv`. Random sampling uses a fixed seed. Dataset provenance is recorded in
`DATASET.md`.

## Evaluation

The final optimized build keeps all 384 dimensions after the 128- and 256-dimensional experiments
proved too aggressive. Those runs remain in the experiment log as negative results. The evaluator reports:

- `recall@10` of HNSW against exact nearest neighbours;
- genre `precision@10` using held-out movie genres as weak relevance labels;
- p50 and p95 query latency;
- index size on disk and resident memory change;
- embedding and index build time.

The exact index is the reference for ANN recall. Genre precision is not a substitute for human
judgements, so `data/validation_queries.csv` is provided for a small manually curated validation
set. See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for the experimental protocol and limitations.

## Repository layout

- `src/cinefind/` — data, embedding, indexing, search, and evaluation code;
- `app.py` — Streamlit interface;
- `tests/` — unit tests that do not download models or data;
- `docs/` — architecture, experiment log, and defense outline;
- `experiments/results.csv` — append-only benchmark table.

## Team workflow

Use feature branches and pull requests. Each contributor should configure their own Git name and
email and commit only work they actually performed. Suggested ownership: data/model, indexes and
evaluation, UI/documentation. Do not rewrite timestamps or attribution.
