from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    raw: Path = ROOT / "data" / "raw"
    processed: Path = ROOT / "data" / "processed"
    artifacts: Path = ROOT / "artifacts"
    experiments: Path = ROOT / "experiments"

    def create(self) -> None:
        for path in (self.raw, self.processed, self.artifacts, self.experiments):
            path.mkdir(parents=True, exist_ok=True)


PATHS = Paths()
DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 42

