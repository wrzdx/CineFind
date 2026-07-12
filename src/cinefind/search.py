from functools import lru_cache

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from .config import MODEL_NAME, PATHS
from .indexing import normalize, transform_pca


@lru_cache(maxsize=1)
def load_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


class MovieSearch:
    def __init__(self, kind: str = "hnsw") -> None:
        if kind not in {"exact", "hnsw"}:
            raise ValueError("kind must be 'exact' or 'hnsw'")
        self.kind = kind
        self.movies = pd.read_parquet(PATHS.processed / "movies.parquet")
        self.index = faiss.read_index(str(PATHS.artifacts / f"{kind}.faiss"))
        if kind == "hnsw":
            self.index.hnsw.efSearch = 512

    def encode_query(self, query: str) -> np.ndarray:
        vector = normalize(load_model().encode([query]))
        if self.kind == "hnsw":
            vector = transform_pca(vector, PATHS.artifacts / "pca.npz")
        return vector

    def search(self, query: str, k: int = 10) -> pd.DataFrame:
        if not query.strip():
            return self.movies.head(0).assign(score=np.array([], dtype=float))
        scores, positions = self.index.search(self.encode_query(query), k)
        result = self.movies.iloc[positions[0]].copy()
        result.insert(0, "score", scores[0])
        return result.reset_index(drop=True)
