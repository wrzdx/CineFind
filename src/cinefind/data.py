import hashlib
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_URL, PATHS, SEED


def download_dataset(url: str = DATA_URL) -> Path:
    PATHS.create()
    archive = PATHS.raw / "ml-25m.zip"
    movies = PATHS.raw / "ml-25m" / "movies.csv"
    if movies.exists():
        return movies
    if not archive.exists():
        urllib.request.urlretrieve(url, archive)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(PATHS.raw)
    return movies


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_movies(source: Path, limit: int = 60_000, seed: int = SEED) -> pd.DataFrame:
    frame = pd.read_csv(source).drop_duplicates("movieId").dropna(subset=["title"])
    frame["genres"] = frame["genres"].fillna("(no genres listed)")
    frame["primary_genre"] = frame["genres"].str.split("|").str[0]
    if limit < len(frame):
        rng = np.random.default_rng(seed)
        # Proportional stratification with a deterministic fill for rounding differences.
        sampled = []
        for _, group in frame.groupby("primary_genre", sort=True):
            n = max(1, round(limit * len(group) / len(frame)))
            sampled.append(group.iloc[rng.choice(len(group), min(n, len(group)), replace=False)])
        frame = pd.concat(sampled).drop_duplicates("movieId")
        if len(frame) > limit:
            frame = frame.sample(limit, random_state=seed)
        elif len(frame) < limit:
            remaining = pd.read_csv(source)
            remaining = remaining[~remaining.movieId.isin(frame.movieId)]
            frame = pd.concat([frame, remaining.sample(limit - len(frame), random_state=seed)])
    frame = frame.sort_values("movieId").reset_index(drop=True)
    frame["text"] = frame.apply(
        lambda row: f"{row.title}. Genres: {row.genres.replace('|', ', ')}", axis=1
    )
    PATHS.create()
    frame.to_parquet(PATHS.processed / "movies.parquet", index=False)
    return frame

