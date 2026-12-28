"""Metrics for reranking and retrieval, with bootstrap confidence intervals.

A run is a table with `query_id, product_id, score`. The functions here only read runs and judgments, so
they never call a model.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl

SEED = 0
RESAMPLES = 10_000
RUN_COLUMNS = ["query_id", "product_id", "score"]


# Metrics for one query. The inputs are in ranked order, best first.


def dcg(gains: Sequence[float]) -> float:
    values = np.asarray(gains, dtype=float)
    return float((values / np.log2(np.arange(2, len(values) + 2))).sum())


def ndcg(gains: Sequence[float], k: int | None = None) -> float:
    """nDCG with linear gains. `gains` must hold every graded product, because they define the ideal order."""
    ideal = dcg(sorted(gains, reverse=True)[:k])
    if ideal == 0:
        raise ValueError("nDCG is undefined for a query whose gains are all 0")
    return dcg(gains[:k]) / ideal


def reciprocal_rank(is_exact: Sequence[bool]) -> float:
    """1 / rank of the first Exact product, or 0 if there is none."""
    return next((1 / rank for rank, exact in enumerate(is_exact, start=1) if exact), 0.0)


def recall_at_k(is_exact: Sequence[bool], exact_total: int, k: int) -> float:
    """Share of the query's `exact_total` Exact products that are in the top `k`."""
    if exact_total <= 0:
        raise ValueError("recall is undefined for a query with no Exact product")
    return sum(is_exact[:k]) / exact_total


# Runs


def rerank_run_path(method: str, split: str, runs_dir: Path = Path("runs")) -> Path:
    return runs_dir / f"{method}_{split}.parquet"


def retrieval_run_path(method: str, split: str, runs_dir: Path = Path("runs")) -> Path:
    return runs_dir / f"retrieval_{method}_{split}.parquet"


def check_run(run: pl.DataFrame) -> None:
    if missing := set(RUN_COLUMNS) - set(run.columns):
        raise ValueError(f"the run has no column {sorted(missing)}")
    if not run["score"].cast(pl.Float64).is_finite().fill_null(False).all():
        raise ValueError("the run has scores that are missing or not finite")
    if run.select("query_id", "product_id").n_unique() != run.height:
        raise ValueError("the run has the same product twice for a query")


def write_run(run: pl.DataFrame, path: Path) -> None:
    check_run(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    run.select(RUN_COLUMNS).write_parquet(temporary)
    temporary.replace(path)


def read_run(path: Path) -> pl.DataFrame:
    run = pl.read_parquet(path)
    check_run(run)
    return run


def rank(run: pl.DataFrame) -> pl.DataFrame:
    """Sort each query by score, best first. Ties get a seeded random order that ignores the row order."""
    check_run(run)
    rows = run.sort("query_id", "product_id")
    tie_break = pl.Series("tie_break", np.random.default_rng(SEED).random(rows.height))
    return (
        rows.with_columns(tie_break)
        .sort("query_id", "score", "tie_break", descending=[False, True, False])
        .drop("tie_break")
    )


def rerank_metrics(run: pl.DataFrame, judgments: pl.DataFrame) -> pl.DataFrame:
    """nDCG, nDCG@10 and reciprocal rank per query. The run must score exactly the products in `judgments`."""
    key = ["query_id", "product_id"]
    missing = judgments.join(run, on=key, how="anti").height
    extra = run.join(judgments, on=key, how="anti").height
    if missing or extra:
        raise ValueError(f"the run misses {missing:,} graded products and has {extra:,} without a grade")

    graded = rank(run).join(judgments.select(*key, "label", "gain"), on=key, how="left", maintain_order="left")
    rows = []
    for (query_id,), group in graded.group_by("query_id", maintain_order=True):
        gains = group["gain"].to_list()
        rows.append(
            {
                "query_id": query_id,
                "ndcg": ndcg(gains),
                "ndcg@10": ndcg(gains, 10),
                "mrr": reciprocal_rank((group["label"] == "E").to_list()),
            }
        )
    return pl.DataFrame(rows)


def retrieval_metrics(run: pl.DataFrame, judgments: pl.DataFrame, ks: Sequence[int] = (10, 100)) -> pl.DataFrame:
    """Recall@k of the Exact products per query. Products without a grade, and queries without results, are misses."""
    if unknown := run.join(judgments, on="query_id", how="anti")["query_id"].n_unique():
        raise ValueError(f"the run has {unknown:,} queries that are not in the judgments")

    exact = judgments.filter(pl.col("label") == "E").select("query_id", "product_id", is_exact=pl.lit(True))
    ranked = (
        rank(run)
        .join(exact, on=["query_id", "product_id"], how="left", maintain_order="left")
        .with_columns(pl.col("is_exact").fill_null(False))
    )
    hits = {q: group["is_exact"].to_list() for (q,), group in ranked.group_by("query_id", maintain_order=True)}
    totals = judgments.group_by("query_id").agg(total=(pl.col("label") == "E").sum()).sort("query_id")
    return pl.DataFrame(
        [
            {"query_id": q} | {f"recall@{k}": recall_at_k(hits.get(q, []), total, k) for k in ks}
            for q, total in totals.iter_rows()
        ]
    )


# Confidence intervals


class Interval(NamedTuple):
    mean: float
    low: float
    high: float


def bootstrap(values: Sequence[float] | pl.Series, resamples: int = RESAMPLES, seed: int = SEED) -> Interval:
    """Mean over the queries with a 95% percentile interval, resampling the queries."""
    data = np.asarray(values, dtype=float)
    if len(data) == 0:
        raise ValueError("cannot bootstrap without queries")
    rng = np.random.default_rng(seed)
    batch = 250  # keeps memory small
    means = np.concatenate(
        [
            data[rng.integers(len(data), size=(min(batch, resamples - done), len(data)))].mean(axis=1)
            for done in range(0, resamples, batch)
        ]
    )
    low, high = np.percentile(means, [2.5, 97.5])
    return Interval(float(data.mean()), float(low), float(high))


def paired_bootstrap(
    a: pl.DataFrame, b: pl.DataFrame, metric: str, resamples: int = RESAMPLES, seed: int = SEED
) -> Interval:
    """The difference `a` - `b` in a metric, resampling the queries that both methods share."""
    pairs = a.select("query_id", a=metric).join(b.select("query_id", b=metric), on="query_id", validate="1:1")
    if not pairs.height == a.height == b.height:
        raise ValueError("the two methods were not scored on the same queries")
    pairs = pairs.sort("query_id")
    return bootstrap(pairs["a"] - pairs["b"], resamples, seed)
