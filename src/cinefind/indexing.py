import json
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA

from .config import MODEL_NAME, PATHS, SEED


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32).copy()
    faiss.normalize_L2(vectors)
    return vectors


def embed(texts: list[str], model_name: str = MODEL_NAME, batch_size: int = 128) -> np.ndarray:
    model = SentenceTransformer(model_name)
    values = model.encode(texts, batch_size=batch_size, show_progress_bar=True)
    return normalize(values)


def exact_index(vectors: np.ndarray) -> faiss.Index:
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(normalize(vectors))
    return index


def hnsw_index(vectors: np.ndarray, m: int = 32, ef_construction: int = 200) -> faiss.Index:
    values = normalize(vectors)
    index = faiss.IndexHNSWFlat(values.shape[1], m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.hnsw.efSearch = 512
    index.add(values)
    return index


def build_all(texts: list[str], pca_dim: int = 384) -> dict:
    PATHS.create()
    started = time.perf_counter()
    cached = PATHS.artifacts / "embeddings.npy"
    if cached.exists():
        existing = np.load(cached)
        vectors = existing if len(existing) == len(texts) else embed(texts)
    else:
        vectors = embed(texts)
    embedding_seconds = time.perf_counter() - started

    started = time.perf_counter()
    baseline = exact_index(vectors)
    exact_seconds = time.perf_counter() - started

    started = time.perf_counter()
    pca = PCA(n_components=min(pca_dim, vectors.shape[1]), random_state=SEED)
    compressed = normalize(pca.fit_transform(vectors))
    optimized = hnsw_index(compressed)
    optimized_seconds = time.perf_counter() - started

    np.save(PATHS.artifacts / "embeddings.npy", vectors)
    np.savez(PATHS.artifacts / "pca.npz", components=pca.components_, mean=pca.mean_)
    faiss.write_index(baseline, str(PATHS.artifacts / "exact.faiss"))
    faiss.write_index(optimized, str(PATHS.artifacts / "hnsw.faiss"))
    metrics = {
        "objects": len(texts),
        "original_dim": vectors.shape[1],
        "compressed_dim": compressed.shape[1],
        "embedding_seconds": embedding_seconds,
        "exact_build_seconds": exact_seconds,
        "optimized_build_seconds": optimized_seconds,
    }
    (PATHS.artifacts / "build_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def transform_pca(vectors: np.ndarray, pca_file: Path) -> np.ndarray:
    state = np.load(pca_file)
    return normalize((vectors - state["mean"]) @ state["components"].T)
