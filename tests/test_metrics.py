from math import log2
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import ndcg_score

from eval import metrics

GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}


def judge(grades: dict[int, str]) -> pl.DataFrame:
    """`{1: "ES"}` is query 1 with product p0 graded E and p1 graded S."""
    return pl.DataFrame(
        [
            {"query_id": q, "product_id": f"p{i}", "label": label, "gain": GAINS[label]}
            for q, labels in grades.items()
            for i, label in enumerate(labels)
        ]
    )


def make_run(scores: dict[int, dict[str, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        [{"query_id": q, "product_id": p, "score": s} for q, products in scores.items() for p, s in products.items()]
    )


def test_ndcg_by_hand() -> None:
    # Ranked S, E, I. The discounts of ranks 1, 2 and 3 are 1, 1/log2(3) and 1/2.
    got = 0.1 + 1 / log2(3)
    ideal = 1 + 0.1 / log2(3)
    assert metrics.ndcg([0.1, 1.0, 0.0]) == pytest.approx(got / ideal)
    assert metrics.ndcg([1.0, 0.1, 0.0]) == 1


def test_ndcg_cutoff_uses_the_best_products_of_the_whole_list() -> None:
    # Only S is in the top 1, but the ideal top 1 is the E at rank 2.
    assert metrics.ndcg([0.1, 1.0, 0.0], k=1) == pytest.approx(0.1)


def test_ndcg_of_a_list_shorter_than_k() -> None:
    assert metrics.ndcg([0.1, 1.0], k=10) == metrics.ndcg([0.1, 1.0])


def test_ndcg_rejects_gains_that_are_all_zero() -> None:
    with pytest.raises(ValueError, match="all 0"):
        metrics.ndcg([0.0, 0.0])


@pytest.mark.parametrize("k", [None, 1, 5, 10])
def test_ndcg_agrees_with_sklearn(k: int | None) -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        size = int(rng.integers(2, 41))
        gains = rng.choice(list(GAINS.values()), size=size)
        gains[rng.integers(size)] = 1.0
        scores = rng.permutation(size).astype(float)  # no ties
        ranked = gains[np.argsort(-scores)]
        assert metrics.ndcg(ranked, k) == pytest.approx(ndcg_score([gains], [scores], k=k))


def test_reciprocal_rank() -> None:
    assert metrics.reciprocal_rank([True, True]) == 1
    assert metrics.reciprocal_rank([False, False, True]) == pytest.approx(1 / 3)
    assert metrics.reciprocal_rank([False, False]) == 0


def test_recall_at_k() -> None:
    ranked = [True, False, True, False]
    assert metrics.recall_at_k(ranked, exact_total=4, k=1) == 1 / 4
    assert metrics.recall_at_k(ranked, exact_total=4, k=3) == 2 / 4
    assert metrics.recall_at_k(ranked, exact_total=4, k=100) == 2 / 4  # shorter than k
    with pytest.raises(ValueError, match="no Exact"):
        metrics.recall_at_k([False], exact_total=0, k=1)


def test_rerank_metrics_by_hand() -> None:
    judgments = judge({1: "ES", 2: "SI"})  # query 2 has no Exact product
    run = make_run({1: {"p0": 1.0, "p1": 2.0}, 2: {"p0": 5.0, "p1": 4.0}})
    first, second = metrics.rerank_metrics(run, judgments).to_dicts()
    ndcg = (0.1 + 1 / log2(3)) / (1 + 0.1 / log2(3))
    assert first == pytest.approx({"query_id": 1, "ndcg": ndcg, "ndcg@10": ndcg, "mrr": 0.5})
    assert second == {"query_id": 2, "ndcg": 1.0, "ndcg@10": 1.0, "mrr": 0.0}


def test_rerank_run_must_match_the_judgments() -> None:
    judgments = judge({1: "ES"})
    with pytest.raises(ValueError, match="misses 1 graded products and has 0"):
        metrics.rerank_metrics(make_run({1: {"p0": 1.0}}), judgments)
    with pytest.raises(ValueError, match="misses 0 graded products and has 1"):
        metrics.rerank_metrics(make_run({1: {"p0": 1.0, "p1": 1.0, "other": 1.0}}), judgments)


def test_ties_are_random_but_ignore_the_row_order() -> None:
    # In every query, the only Exact product comes first in the file.
    judgments = judge({q: "EIII" for q in range(400)})
    run = judgments.select("query_id", "product_id", score=pl.lit(0.0))
    result = metrics.rerank_metrics(run, judgments)

    # A random order gives a mean reciprocal rank of (1 + 1/2 + 1/3 + 1/4) / 4 = 0.52, the file order gives 1.
    assert result["mrr"].mean() == pytest.approx(0.52, abs=0.05)
    shuffled = run.sample(fraction=1.0, shuffle=True, seed=1)
    assert metrics.rerank_metrics(shuffled, judgments).equals(result)


def test_retrieval_metrics() -> None:
    judgments = judge({1: "EES", 2: "E"})
    run = make_run({1: {"p2": 4.0, "p0": 3.0, "ungraded": 2.0, "p1": 1.0}})  # nothing found for query 2
    assert metrics.retrieval_metrics(run, judgments, ks=(1, 3, 100)).to_dicts() == [
        {"query_id": 1, "recall@1": 0.0, "recall@3": 0.5, "recall@100": 1.0},
        {"query_id": 2, "recall@1": 0.0, "recall@3": 0.0, "recall@100": 0.0},
    ]
    with pytest.raises(ValueError, match="1 queries that are not in the judgments"):
        metrics.retrieval_metrics(make_run({3: {"p0": 1.0}}), judgments)


def test_run_files(tmp_path: Path) -> None:
    path = metrics.rerank_run_path("bm25", "dev", tmp_path / "runs")
    assert path.name == "bm25_dev.parquet"
    assert path != metrics.retrieval_run_path("bm25", "dev", tmp_path / "runs")
    run = make_run({1: {"p0": 1.0, "p1": 0.5}})
    metrics.write_run(run, path)
    assert metrics.read_run(path).equals(run)


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf")])
def test_run_rejects_bad_scores(bad: float | None) -> None:
    run = pl.DataFrame({"query_id": [1, 1], "product_id": ["p0", "p1"], "score": [1.0, bad]})
    with pytest.raises(ValueError, match="not finite"):
        metrics.check_run(run)


def test_run_rejects_duplicates() -> None:
    run = make_run({1: {"p0": 1.0}})
    with pytest.raises(ValueError, match="twice"):
        metrics.check_run(pl.concat([run, run]))


def test_bootstrap() -> None:
    values = np.random.default_rng(1).normal(size=400)
    result = metrics.bootstrap(values)
    assert result == metrics.bootstrap(values)
    assert result.mean == pytest.approx(values.mean())
    # For a mean, the interval is close to the usual 1.96 standard errors.
    margin = 1.96 * values.std() / 20
    assert result.low == pytest.approx(values.mean() - margin, abs=0.01)
    assert result.high == pytest.approx(values.mean() + margin, abs=0.01)


def test_paired_bootstrap() -> None:
    a = pl.DataFrame({"query_id": [1, 2, 3], "ndcg": [0.5, 0.7, 0.9]})
    b = pl.DataFrame({"query_id": [3, 2, 1], "ndcg": [0.8, 0.6, 0.4]})  # 0.1 lower on every query
    assert metrics.paired_bootstrap(a, a, "ndcg") == (0, 0, 0)
    assert metrics.paired_bootstrap(a, b, "ndcg") == pytest.approx((0.1, 0.1, 0.1))
    with pytest.raises(ValueError, match="same queries"):
        metrics.paired_bootstrap(a, b.head(2), "ndcg")
