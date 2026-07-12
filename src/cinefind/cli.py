import argparse
import json

from .config import PATHS
from .data import download_dataset, file_sha256, prepare_movies
from .evaluation import evaluate
from .indexing import build_all


def main() -> None:
    parser = argparse.ArgumentParser(description="CineFind data and experiment pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download")
    build = commands.add_parser("build")
    build.add_argument("--limit", type=int, default=60_000)
    build.add_argument("--pca-dim", type=int, default=384)
    benchmark = commands.add_parser("evaluate")
    benchmark.add_argument("--queries", type=int, default=500)
    benchmark.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    PATHS.create()
    if args.command == "download":
        path = download_dataset()
        print(json.dumps({"path": str(path), "sha256": file_sha256(path)}, indent=2))
    elif args.command == "build":
        movies = prepare_movies(download_dataset(), limit=args.limit)
        print(json.dumps(build_all(movies.text.tolist(), pca_dim=args.pca_dim), indent=2))
    else:
        print(json.dumps(evaluate(args.queries, args.k), indent=2))


if __name__ == "__main__":
    main()
