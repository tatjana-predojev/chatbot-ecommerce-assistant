from pathlib import Path

import polars as pl
import pytest

from eval import hybrid, metrics
from search import fusion


def test_rrf_by_hand() -> None:
    scores = fusion.rrf([["a", "b"], ["b", "c"]], weights=[1, 2], k=10)
    assert scores == pytest.approx(
        {
            "a": 1 / (9 + 1),  # only in the first ranking
            "b": 1 / (9 + 2) + 1 / (9 + 1 / 2),
            "c": 1 / (9 + 2 / 2),  # only in the second ranking
        }
    )


def test_rrf_with_equal_weights_is_the_usual_formula_with_ranks_from_0() -> None:
    assert fusion.rrf([["a", "b", "c"]], [1], k=60) == pytest.approx({"a": 1 / 60, "b": 1 / 61, "c": 1 / 62})


def test_rrf_needs_one_weight_per_ranking() -> None:
    with pytest.raises(ValueError):
        fusion.rrf([["a"], ["b"]], [1], k=10)


def write(path: Path, rows: list[tuple[int, str, float]]) -> None:
    metrics.write_run(pl.DataFrame(rows, schema=metrics.RUN_COLUMNS, orient="row"), path)


def test_bm25_scores_of_0_are_left_out(tmp_path: Path) -> None:
    # Query 2 has no match in BM25, so it keeps the order of the embeddings.
    write(tmp_path / "bm25_full_dev.parquet", [(1, "a", 0.0), (1, "b", 3.0), (2, "a", 0.0), (2, "b", 0.0)])
    write(tmp_path / "bge_m3_dev.parquet", [(1, "a", -0.1), (1, "b", -0.2), (2, "a", 0.5), (2, "b", 0.6)])
    keyword, dense = hybrid.load_rerank("dev", tmp_path)
    assert keyword == {1: ["b"]}
    assert dense == {1: ["a", "b"], 2: ["b", "a"]}
    run = hybrid.fuse(keyword, dense, k=10, weight=1)
    scores = {(q, p): score for q, p, score in run.iter_rows()}
    assert scores == pytest.approx({(1, "a"): 1 / 10, (1, "b"): 1 / 10 + 1 / 11, (2, "b"): 1 / 10, (2, "a"): 1 / 11})


def test_depth_keeps_the_best_products() -> None:
    run = hybrid.fuse({1: ["a", "b"]}, {1: ["b", "c"]}, k=10, weight=1, depth=2)
    assert run["product_id"].to_list()[0] == "b"
    assert run.height == 2


def test_a_missing_run_names_the_command(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="eval/rerank.py --method bm25_full --split dev"):
        hybrid.load_rerank("dev", tmp_path)
