"""Compare Qdrant with exact search on dev, and measure its speed.

Run with `uv run eval/qdrant.py` after `uv run pipeline/index.py`. It needs the runs of `bm25_full`, `bge_m3` and
`hybrid` from `eval/retrieve.py`. The numbers go to `runs/qdrant_dev.json`. Existing ones are read, not measured
again. The times do not include the embedding of the query.
"""

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from eval import hybrid, metrics
from pipeline.index import ALL_PRODUCTS
from search import bm25, embeddings, qdrant, sparse

EF_VALUES = (64, 128, 256)
TOP = 10
WARM_UP = 200
BM25_CHECK = 200
MIN_FOUND = 0.95

Results = list[tuple[str, float]]


def result_path(runs_dir: Path) -> Path:
    return runs_dir / "qdrant_dev.json"


def share_found(expected: dict[int, list[str]], found: dict[int, list[str]]) -> float:
    """The mean share of the expected products that were found, over the queries."""
    return float(np.mean([len(set(ids) & set(found[query])) / len(ids) for query, ids in expected.items()]))


def timed(search: Callable[[int], Results], count: int) -> tuple[list[Results], dict[str, float]]:
    """Run `count` searches one after another, after a warm-up, and return the times in milliseconds."""
    for row in range(min(WARM_UP, count)):
        search(row)
    results, times = [], []
    for row in range(count):
        start = time.perf_counter()
        results.append(search(row))
        times.append(1000 * (time.perf_counter() - start))
    median, high = np.percentile(times, [50, 95])
    return results, {"median_ms": round(float(median), 2), "p95_ms": round(float(high), 2)}


def choose_ef(measured: dict[str, dict[str, float]]) -> int:
    """The smallest value that finds enough of the exact top 10, or else the largest one."""
    good = [int(ef) for ef, row in measured.items() if row["found"] >= MIN_FOUND]
    return min(good) if good else max(int(ef) for ef in measured)


def measure(data_dir: Path, runs_dir: Path) -> dict[str, object]:
    judgments = pl.read_parquet(data_dir / "esci" / "judgments.parquet").filter(pl.col("split") == "dev")
    queries = judgments.select("query_id", "query").unique().sort("query_id")
    query_ids, texts = queries["query_id"].to_list(), queries["query"].to_list()
    folder = data_dir / "vectors" / hybrid.DENSE / "queries"
    dense = embeddings.normalise(embeddings.load(folder, [str(q) for q in query_ids])).tolist()
    vocabulary = sparse.load_vocabulary(data_dir)
    words = [sparse.query_vector(query, vocabulary) for query in texts]
    client = qdrant.connect()
    info = client.get_collection(ALL_PRODUCTS)

    exact_run = hybrid.rankings(metrics.read_run(metrics.retrieval_run_path(hybrid.DENSE, "dev", runs_dir)))
    exact = {query: ids[:TOP] for query, ids in exact_run.items()}
    measured = {}
    for ef in EF_VALUES:
        results, times = timed(
            lambda row, ef=ef: qdrant.dense_search(client, ALL_PRODUCTS, dense[row], TOP, ef), len(query_ids)
        )
        found = {q: [product_id for product_id, _ in result] for q, result in zip(query_ids, results, strict=True)}
        measured[str(ef)] = {"found": round(share_found(exact, found), 4), **times}
        print(ef, measured[str(ef)], flush=True)
    ef = choose_ef(measured)

    results, times = timed(
        lambda row: qdrant.hybrid_search(client, ALL_PRODUCTS, dense[row], words[row], hybrid.DEPTH, hnsw_ef=ef),
        len(query_ids),
    )
    rows = [(q, p, score) for q, result in zip(query_ids, results, strict=True) for p, score in result]
    schema = {"query_id": pl.Int64, "product_id": pl.String, "score": pl.Float64}
    recall = metrics.retrieval_metrics(pl.DataFrame(rows, schema=schema, orient="row"), judgments)

    index = bm25.load_index(hybrid.KEYWORD, data_dir / "esci" / "products.parquet", data_dir / "index")
    largest = 0.0
    for row in range(BM25_CHECK):
        found = qdrant.sparse_search(client, ALL_PRODUCTS, words[row], TOP)
        expected = index.score(texts[row], [product_id for product_id, _ in found])
        largest = max([largest, *(abs(a - b) for (_, a), b in zip(found, expected, strict=True))])

    return {
        "products": info.points_count,
        "indexed_vectors": info.indexed_vectors_count,
        "queries": len(query_ids),
        "dense": measured,
        "chosen_ef": ef,
        "hybrid": {**{name: round(float(recall[name].mean()), 4) for name in ("recall@10", "recall@100")}, **times},
        "bm25_largest_difference": largest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    path = result_path(args.runs_dir)
    if not path.exists():
        result = measure(args.data_dir, args.runs_dir)
        path.write_text(json.dumps(result, indent=2))
    print(path.read_text())


if __name__ == "__main__":
    main()
