"""The rerankers, and the store that keeps their scores on disk.

`runs/rerankers/<name>/` holds numbered parts with the score of each pair of a query and a product. New parts are
only ever added, so an interrupted job continues where it stopped.
"""

from pathlib import Path
from typing import NamedTuple

import polars as pl

from search import text

KEY = ["query_id", "product_id"]
SCHEMA = {"query_id": pl.Int64, "product_id": pl.String, "score": pl.Float64}


class Reranker(NamedTuple):
    repo: str
    revision: str
    padding_side: str = "right"
    instruction: str = ""


RERANKERS = {
    "bge_rerank": Reranker("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"),
    "qwen3_rerank": Reranker(
        "Qwen/Qwen3-Reranker-0.6B",
        "e61197ed45024b0ed8a2d74b80b4d909f1255473",
        "left",
        "Given a shopping search query, judge whether the product matches the query",
    ),
    # bge_rerank after `pipeline/train.py`. The model is on the Modal Volume `shop-models`, not on Hugging Face.
    "bge_rerank_ft": Reranker("/models/bge_rerank_ft", ""),
}


def folder(name: str, runs_dir: Path) -> Path:
    return runs_dir / "rerankers" / name


def settings(name: str) -> dict[str, object]:
    """Everything that changes the scores. Scores made with other settings must not be mixed."""
    return {**RERANKERS[name]._asdict(), "columns": text.COLUMNS, "max_length": text.MAX_LENGTH}


def stored(path: Path) -> pl.DataFrame:
    parts = sorted(path.glob("part-*.parquet"))
    return pl.concat([pl.read_parquet(part) for part in parts]) if parts else pl.DataFrame(schema=SCHEMA)


def save_part(path: Path, scores: pl.DataFrame) -> None:
    """Add one part, through a temporary file, so that an interrupted run leaves no broken part."""
    if not scores["score"].is_finite().all():
        raise ValueError("a score is not finite")
    path.mkdir(parents=True, exist_ok=True)
    part = path / f"part-{len(list(path.glob('part-*.parquet'))):05}.parquet"
    temporary = path / "part.tmp"
    scores.select(pl.col(name).cast(kind) for name, kind in SCHEMA.items()).write_parquet(temporary)
    temporary.replace(part)


def missing(pairs: pl.DataFrame, path: Path) -> pl.DataFrame:
    """The pairs without a stored score, in the same order."""
    return pairs.join(stored(path), on=KEY, how="anti", maintain_order="left")


def load(pairs: pl.DataFrame, path: Path) -> pl.DataFrame:
    """The stored scores of the given pairs, in the same order."""
    if count := missing(pairs, path).height:
        raise ValueError(f"{count:,} of {pairs.height:,} pairs have no score in {path}. Run pipeline/rerank.py first.")
    return pairs.select(KEY).join(stored(path), on=KEY, how="left", maintain_order="left")


def rerank_top(candidates: pl.DataFrame, scores: pl.DataFrame, depth: int) -> pl.DataFrame:
    """Sort the first `depth` candidates of each query by the new scores. The others follow in their old order.

    `candidates` must be sorted, best first. The scores in the result are ranks, counted down.
    """
    ranked = candidates.with_columns(old=pl.int_range(pl.len()).over("query_id"))
    if ranked.filter(pl.col("old") < depth).join(scores, on=KEY, how="anti").height:
        raise ValueError("a candidate has no reranker score")
    new = scores.select(*KEY, new="score")
    return (
        ranked.join(new, on=KEY, how="left", maintain_order="left")
        .with_columns(new=pl.when(pl.col("old") < depth).then("new"))
        .sort("query_id", "new", "old", descending=[False, True, False], nulls_last=True)
        .select(*KEY, score=-pl.int_range(pl.len()).over("query_id").cast(pl.Float64))
    )
