"""Search all US products with one method and print the recall of the Exact products.

Run with `uv run eval/retrieve.py --method bm25_title --split dev`. This is a rough guide only, because most
products have no grade and count as misses. An existing run is read, not searched again.
"""

import argparse
from pathlib import Path

import polars as pl

from eval import metrics
from search import bm25

DEPTH = 100


def search_all(judgments: pl.DataFrame, index: bm25.BM25Index, k: int = DEPTH) -> pl.DataFrame:
    queries = judgments.select("query_id", "query").unique().sort("query_id")
    rows = [
        (query_id, product_id, score)
        for query_id, query in queries.iter_rows()
        for product_id, score in index.search(query, k)
    ]
    schema = {"query_id": pl.Int64, "product_id": pl.String, "score": pl.Float64}
    return pl.DataFrame(rows, schema=schema, orient="row")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=list(bm25.INPUTS))
    parser.add_argument("--split", default="dev", choices=["dev"], help="retrieval is only evaluated on dev")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    judgments = pl.read_parquet(args.data_dir / "esci" / "judgments.parquet").filter(pl.col("split") == args.split)
    path = metrics.retrieval_run_path(args.method, args.split, args.runs_dir)
    if path.exists():
        print(f"using the existing run {path}")
    else:
        index = bm25.load_index(args.method, args.data_dir / "esci" / "products.parquet", args.data_dir / "index")
        metrics.write_run(search_all(judgments, index), path)
        print(f"wrote {path}")

    result = metrics.retrieval_metrics(metrics.read_run(path), judgments)
    perfect = metrics.retrieval_metrics(judgments.select("query_id", "product_id", score="gain"), judgments)
    print(f"{args.method} on {args.split}: {result.height:,} queries, mean and 95% interval")
    for metric in ("recall@10", "recall@100"):
        mean, low, high = metrics.bootstrap(result[metric])
        print(f"{metric:10} {mean:.4f}  [{low:.4f}, {high:.4f}]  highest possible {perfect[metric].mean():.4f}")


if __name__ == "__main__":
    main()
