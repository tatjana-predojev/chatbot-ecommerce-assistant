"""Merge the saved runs of BM25 and the chosen embedding model into a hybrid run."""

from itertools import product
from pathlib import Path

import polars as pl

from eval import metrics
from search import embeddings, fusion

KEYWORD = "bm25_full"
DENSE = embeddings.BEST_OPEN
METHOD = "hybrid"
DEPTH = 100  # products per method and query that are merged, and products that are kept
# The settings compared on dev: k and the weight of the embeddings. The weight of BM25 is always 1.
COMBINATIONS = list(product((10, 60), (1, 2, 3, 5)))


def rankings(run: pl.DataFrame) -> dict[int, list[str]]:
    """The product IDs of each query, best first."""
    ranked = metrics.rank(run)
    return {q: group["product_id"].to_list() for (q,), group in ranked.group_by("query_id", maintain_order=True)}


def fuse(
    keyword: dict[int, list[str]], dense: dict[int, list[str]], k: int, weight: float, depth: int | None = None
) -> pl.DataFrame:
    """The hybrid run. With `depth`, each query keeps only that many products."""
    rows = [
        (query_id, product_id, score)
        for query_id in sorted(keyword.keys() | dense.keys())
        for product_id, score in fusion.rrf(
            [keyword.get(query_id, []), dense.get(query_id, [])], [fusion.BM25_WEIGHT, weight], k
        ).items()
    ]
    schema = {"query_id": pl.Int64, "product_id": pl.String, "score": pl.Float64}
    run = pl.DataFrame(rows, schema=schema, orient="row")
    return metrics.rank(run).group_by("query_id", maintain_order=True).head(depth) if depth else run


def load_rankings(path: Path, command: str) -> dict[int, list[str]]:
    """Read a saved run. Products with a BM25 score of 0 match no word, so a real search does not return them."""
    if not path.exists():
        raise SystemExit(f"{path} does not exist. Create it with `uv run {command}`.")
    run = metrics.read_run(path)
    return rankings(run.filter(pl.col("score") > 0) if KEYWORD in path.name else run)


def load_rerank(split: str, runs_dir: Path) -> list[dict[int, list[str]]]:
    return [
        load_rankings(metrics.rerank_run_path(m, split, runs_dir), f"eval/rerank.py --method {m} --split {split}")
        for m in (KEYWORD, DENSE)
    ]


def load_retrieval(split: str, runs_dir: Path) -> list[dict[int, list[str]]]:
    return [
        load_rankings(metrics.retrieval_run_path(m, split, runs_dir), f"eval/retrieve.py --method {m}")
        for m in (KEYWORD, DENSE)
    ]


def rerank_run(split: str, runs_dir: Path, k: int = fusion.K, weight: float = fusion.EMBEDDING_WEIGHT) -> pl.DataFrame:
    """Hybrid scores of the graded products."""
    return fuse(*load_rerank(split, runs_dir), k, weight)


def retrieval_run(
    split: str, runs_dir: Path, k: int = fusion.K, weight: float = fusion.EMBEDDING_WEIGHT
) -> pl.DataFrame:
    """The best products of the whole catalogue, merged from the top 100 of both methods."""
    return fuse(*load_retrieval(split, runs_dir), k, weight, DEPTH)
