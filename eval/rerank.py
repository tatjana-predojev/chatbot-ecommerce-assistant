"""Score the graded products of each query with one method and print the ranking metrics.

Run with `uv run eval/rerank.py --method bm25_title --split dev`. An existing run is read, not scored again.
"""

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from eval import hybrid, metrics
from search import bm25, embeddings, rerankers

# These wait for the final numbers of Phase 2 before they score test.
DEV_ONLY = (*embeddings.MODELS, hybrid.METHOD, *rerankers.RERANKERS)
# Takes the judgments and returns a run.
Scorer = Callable[[pl.DataFrame], pl.DataFrame]


def score_random(judgments: pl.DataFrame) -> pl.DataFrame:
    rows = judgments.select("query_id", "product_id").sort("query_id", "product_id")
    return rows.with_columns(score=pl.Series(np.random.default_rng(metrics.SEED).random(rows.height)))


def score_with_index(judgments: pl.DataFrame, index: bm25.BM25Index) -> pl.DataFrame:
    parts = []
    for _, group in judgments.group_by("query_id", maintain_order=True):
        scores = index.score(group["query"][0], group["product_id"].to_list())
        parts.append(group.select("query_id", "product_id", score=pl.Series(scores, dtype=pl.Float64)))
    return pl.concat(parts)


def score_with_vectors(judgments: pl.DataFrame, folder: Path, query_folder: str = "queries") -> pl.DataFrame:
    """The cosine similarity of each query and product, from the vectors stored in a model's folder."""
    rows = judgments.select("query_id", "product_id")
    scores = np.empty(rows.height, dtype=np.float32)
    query_ids = rows["query_id"].cast(pl.String).to_list()
    product_ids = rows["product_id"].to_list()
    block = 50_000  # keeps memory small
    for start in range(0, rows.height, block):
        part = slice(start, start + block)
        # Normalised again, because rounding to float16 changes the length a little.
        queries = embeddings.normalise(embeddings.load(folder / query_folder, query_ids[part]))
        products = embeddings.normalise(embeddings.load(folder / "products", product_ids[part]))
        scores[part] = (queries * products).sum(axis=1)
    return rows.with_columns(score=pl.Series(scores))


def get_scorer(
    method: str, split: str, data_dir: Path, runs_dir: Path, query_folder: str = "queries"
) -> Scorer:
    if method == "random":
        return score_random
    if method == hybrid.METHOD:
        return lambda _: hybrid.rerank_run(split, runs_dir)
    if method in embeddings.MODELS:
        return lambda judgments: score_with_vectors(judgments, data_dir / "vectors" / method, query_folder)
    if method in rerankers.RERANKERS:
        return lambda judgments: rerankers.load(judgments, rerankers.folder(method, runs_dir))
    return lambda judgments: score_with_index(
        judgments, bm25.load_index(method, data_dir / "esci" / "products.parquet", data_dir / "index")
    )


def get_run(judgments: pl.DataFrame, scorer: Scorer, path: Path) -> pl.DataFrame:
    """Read the run, or score and save it if it does not exist."""
    if path.exists():
        print(f"using the existing run {path}")
    else:
        metrics.write_run(scorer(judgments), path)
        print(f"wrote {path}")
    return metrics.read_run(path)


def filter_segment(result: pl.DataFrame, segments: pl.DataFrame, segment: str) -> pl.DataFrame:
    """Keep the per-query results of one segment."""
    if missing := result.join(segments, on="query_id", how="anti").height:
        raise ValueError(f"{missing:,} queries have no segment")
    kept = result.join(segments.filter(pl.col("segment") == segment), on="query_id", how="semi")
    if kept.is_empty():
        raise ValueError(f"no query is in the segment {segment}")
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=["random", *bm25.INPUTS, *DEV_ONLY])
    parser.add_argument("--split", required=True, choices=["train", "dev", "test"])
    parser.add_argument("--segment", choices=["home_kitchen", "other", "unknown"], help="report only these queries")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if args.method in DEV_ONLY and args.split != "dev":
        parser.error("this method is scored on dev only: test waits for the final numbers")

    judgments = pl.read_parquet(args.data_dir / "esci" / "judgments.parquet").filter(pl.col("split") == args.split)
    path = metrics.rerank_run_path(args.method, args.split, args.runs_dir)
    result = metrics.rerank_metrics(get_run(judgments, get_scorer(args.method, args.split, args.data_dir, args.runs_dir), path), judgments)

    if args.segment:
        segments = pl.read_parquet(args.data_dir / "esci" / "query_segment.parquet")
        result = filter_segment(result, segments, args.segment)

    name = f"{args.split} ({args.segment})" if args.segment else args.split
    print(f"{args.method} on {name}: {result.height:,} queries, mean and 95% interval")
    for metric in ("ndcg", "ndcg@10", "mrr"):
        mean, low, high = metrics.bootstrap(result[metric])
        print(f"{metric:8} {mean:.4f}  [{low:.4f}, {high:.4f}]")


if __name__ == "__main__":
    main()
