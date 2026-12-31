"""Search all US products with one method and print the recall of the Exact products.

Run with `uv run eval/retrieve.py --method bm25_title --split dev`. This is a rough guide only, because most
products have no grade and count as misses. An existing run is read, not searched again.
"""

import argparse
from collections.abc import Collection
from pathlib import Path

import polars as pl

from eval import hybrid, metrics
from search import bm25, embeddings, rerankers

DEPTH = hybrid.DEPTH
RERANK_DEPTH = 50  # products of hybrid search that a reranker sorts
SCHEMA = {"query_id": pl.Int64, "product_id": pl.String, "score": pl.Float64}


def search_all(judgments: pl.DataFrame, index: bm25.BM25Index, k: int = DEPTH) -> pl.DataFrame:
    queries = judgments.select("query_id", "query").unique().sort("query_id")
    rows = [
        (query_id, product_id, score)
        for query_id, query in queries.iter_rows()
        for product_id, score in index.search(query, k)
    ]
    return pl.DataFrame(rows, schema=SCHEMA, orient="row")


def search_vectors(
    judgments: pl.DataFrame,
    folder: Path,
    product_ids: Collection[str],
    k: int = DEPTH,
    query_folder: str = "queries",
) -> pl.DataFrame:
    """Exact search over a model's stored vectors, which must cover exactly the given products."""
    stored = embeddings.stored_ids(folder / "products")
    if len(stored) != len(product_ids) or set(stored) != set(product_ids):
        raise ValueError(f"{folder} has {len(stored):,} products, expected the {len(product_ids):,} of the catalogue")
    query_ids = judgments["query_id"].unique().sort().to_list()
    queries = embeddings.load(folder / query_folder, [str(query_id) for query_id in query_ids])
    results = embeddings.search_exact(folder / "products", queries, k)
    rows = [(q, product_id, score) for q, found in zip(query_ids, results, strict=True) for product_id, score in found]
    return pl.DataFrame(rows, schema=SCHEMA, orient="row")


def rerank_run(method: str, run: pl.DataFrame, runs_dir: Path) -> pl.DataFrame:
    """The results of a search, with the first 50 sorted by a reranker."""
    candidates = metrics.rank(run)
    top = candidates.group_by("query_id", maintain_order=True).head(RERANK_DEPTH)
    scores = rerankers.load(top, rerankers.folder(method, runs_dir))
    return rerankers.rerank_top(candidates, scores, RERANK_DEPTH)


def search_run(
    method: str, judgments: pl.DataFrame, split: str, data_dir: Path, runs_dir: Path, query_folder: str = "queries"
) -> pl.DataFrame:
    if method == hybrid.METHOD:
        return hybrid.retrieval_run(split, runs_dir)
    if method in rerankers.RERANKERS:
        return rerank_run(method, hybrid.retrieval_run(split, runs_dir), runs_dir)
    products_path = data_dir / "esci" / "products.parquet"
    if method in embeddings.MODELS:
        product_ids = pl.read_parquet(products_path, columns=["product_id"])["product_id"].to_list()
        return search_vectors(judgments, data_dir / "vectors" / method, product_ids, query_folder=query_folder)
    return search_all(judgments, bm25.load_index(method, products_path, data_dir / "index"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=[*bm25.INPUTS, embeddings.BEST_OPEN, hybrid.METHOD, *rerankers.RERANKERS])
    parser.add_argument("--split", default="dev", choices=["dev"], help="retrieval is only evaluated on dev")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    judgments = pl.read_parquet(args.data_dir / "esci" / "judgments.parquet").filter(pl.col("split") == args.split)
    path = metrics.retrieval_run_path(args.method, args.split, args.runs_dir)
    if path.exists():
        print(f"using the existing run {path}")
    else:
        metrics.write_run(search_run(args.method, judgments, args.split, args.data_dir, args.runs_dir), path)
        print(f"wrote {path}")

    result = metrics.retrieval_metrics(metrics.read_run(path), judgments)
    perfect = metrics.retrieval_metrics(judgments.select("query_id", "product_id", score="gain"), judgments)
    print(f"{args.method} on {args.split}: {result.height:,} queries, mean and 95% interval")
    for metric in ("recall@10", "recall@100"):
        mean, low, high = metrics.bootstrap(result[metric])
        print(f"{metric:10} {mean:.4f}  [{low:.4f}, {high:.4f}]  highest possible {perfect[metric].mean():.4f}")


if __name__ == "__main__":
    main()
