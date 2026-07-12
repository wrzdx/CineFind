import csv
import json
import platform
import statistics
import time
from datetime import datetime, timezone

import faiss
import numpy as np
import pandas as pd
import psutil

from .config import PATHS, SEED
from .indexing import normalize, transform_pca


def recall_at_k(reference: np.ndarray, candidate: np.ndarray, k: int) -> float:
    return float(np.mean([len(set(a[:k]) & set(b[:k])) / k for a, b in zip(reference, candidate)]))


def genre_precision(movies: pd.DataFrame, query_ids: np.ndarray, result_ids: np.ndarray) -> float:
    scores = []
    genres = movies.genres.str.split("|").apply(set).tolist()
    for query_id, results in zip(query_ids, result_ids):
        relevant = genres[int(query_id)]
        scores.append(np.mean([bool(relevant & genres[int(i)]) for i in results]))
    return float(np.mean(scores))


def timed_search(index: faiss.Index, queries: np.ndarray, k: int) -> tuple[np.ndarray, list[float]]:
    ids, latencies = [], []
    for query in queries:
        started = time.perf_counter_ns()
        _, found = index.search(query[None, :], k)
        latencies.append((time.perf_counter_ns() - started) / 1_000_000)
        ids.append(found[0])
    return np.asarray(ids), latencies


def evaluate(n_queries: int = 500, k: int = 10) -> dict:
    movies = pd.read_parquet(PATHS.processed / "movies.parquet")
    vectors = np.load(PATHS.artifacts / "embeddings.npy", mmap_mode="r")
    rng = np.random.default_rng(SEED)
    query_ids = rng.choice(len(vectors), min(n_queries, len(vectors)), replace=False)
    queries = normalize(np.asarray(vectors[query_ids]))
    compressed = transform_pca(queries, PATHS.artifacts / "pca.npz")
    exact = faiss.read_index(str(PATHS.artifacts / "exact.faiss"))
    hnsw = faiss.read_index(str(PATHS.artifacts / "hnsw.faiss"))
    hnsw.hnsw.efSearch = 512
    exact_ids, exact_ms = timed_search(exact, queries, k + 1)
    hnsw_ids, hnsw_ms = timed_search(hnsw, compressed, k + 1)
    # Remove the query movie itself before scoring.
    exact_ids = np.asarray([[x for x in row if x != q][:k] for row, q in zip(exact_ids, query_ids)])
    hnsw_ids = np.asarray([[x for x in row if x != q][:k] for row, q in zip(hnsw_ids, query_ids)])
    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "objects": len(movies),
        "queries": len(query_ids),
        "k": k,
        "hnsw_recall_at_k": recall_at_k(exact_ids, hnsw_ids, k),
        "exact_genre_precision_at_k": genre_precision(movies, query_ids, exact_ids),
        "hnsw_genre_precision_at_k": genre_precision(movies, query_ids, hnsw_ids),
        "exact_p50_ms": statistics.median(exact_ms),
        "exact_p95_ms": float(np.percentile(exact_ms, 95)),
        "hnsw_p50_ms": statistics.median(hnsw_ms),
        "hnsw_p95_ms": float(np.percentile(hnsw_ms, 95)),
        "exact_index_mb": (PATHS.artifacts / "exact.faiss").stat().st_size / 2**20,
        "hnsw_index_mb": (PATHS.artifacts / "hnsw.faiss").stat().st_size / 2**20,
        "cpu": platform.processor(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 2),
        "python": platform.python_version(),
    }
    output = PATHS.experiments / "results.csv"
    write_header = not output.exists() or output.stat().st_size == 0
    with output.open("a", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=result.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(result)
    (PATHS.artifacts / "latest_evaluation.json").write_text(json.dumps(result, indent=2))
    return result
