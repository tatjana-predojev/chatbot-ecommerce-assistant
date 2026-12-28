from math import log
from pathlib import Path

import polars as pl
import pytest

from eval import metrics, rerank, retrieve
from search import bm25

PRODUCTS = pl.DataFrame(
    {
        "product_id": ["p1", "p2", "p3"],
        "title": ["Red lamp", "Lamp for the desk", "Blue chair"],
        "brand": ["Lumo", "", "Sitwell"],
        "color": ["Red", "", "Blue"],
        "bullets": ["Bright", "", "Soft"],
    }
)


def title_index() -> bm25.BM25Index:
    return bm25.BM25Index.build(PRODUCTS["title"].to_list(), PRODUCTS["product_id"].to_list())


@pytest.fixture
def products_path(tmp_path: Path) -> Path:
    path = tmp_path / "products.parquet"
    PRODUCTS.write_parquet(path)
    return path


def test_tokenize_lowercases_and_keeps_stop_words() -> None:
    assert bm25.tokenize(["The Lamp for a DESK"]) == [["the", "lamp", "for", "desk"]]


def test_score_by_hand() -> None:
    # "lamp" is in 2 of 3 titles. The titles have 2, 4 and 2 words, so the average length is 8/3.
    idf = log(1 + (3 - 2 + 0.5) / (2 + 0.5))

    def expected(length: int) -> float:
        return idf * 1 / (1 + 1.2 * (1 - 0.75 + 0.75 * length / (8 / 3)))

    scores = title_index().score("LAMP", ["p2", "p3", "p1"])
    assert scores == pytest.approx([expected(4), 0, expected(2)])


def test_unknown_words_score_zero() -> None:
    index = title_index()
    assert index.score("zzz", ["p1", "p2"]) == [0, 0]
    assert index.score("", ["p1"]) == [0]
    assert index.search("zzz", 10) == []
    assert index.score("zzz lamp", ["p1"]) == index.score("lamp", ["p1"])


def test_search_is_sorted_and_leaves_out_products_without_a_match() -> None:
    index = title_index()
    assert [product_id for product_id, _ in index.search("red lamp", 10)] == ["p1", "p2"]
    assert [product_id for product_id, _ in index.search("red lamp", 1)] == ["p1"]


def test_the_full_input_also_searches_the_brand(products_path: Path, tmp_path: Path) -> None:
    title = bm25.load_index("bm25_title", products_path, tmp_path / "index")
    full = bm25.load_index("bm25_full", products_path, tmp_path / "index")
    assert title.search("sitwell", 10) == []
    assert [product_id for product_id, _ in full.search("sitwell", 10)] == ["p3"]


def test_a_saved_index_is_reused(
    products_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = title_index().score("red lamp", ["p1", "p2", "p3"])
    bm25.load_index("bm25_title", products_path, tmp_path / "index")
    monkeypatch.setattr(bm25.BM25Index, "build", None)  # building again would fail
    loaded = bm25.load_index("bm25_title", products_path, tmp_path / "index")
    assert loaded.score("red lamp", ["p1", "p2", "p3"]) == pytest.approx(built)

    monkeypatch.setattr(bm25, "K1", 2.0)
    with pytest.raises(ValueError, match="was built with"):
        bm25.load_index("bm25_title", products_path, tmp_path / "index")


def judgments() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "query_id": [7, 8, 7, 8],
            "query": ["red lamp", "chair", "red lamp", "chair"],
            "product_id": ["p3", "p3", "p1", "p2"],
            "label": ["I", "E", "E", "I"],
            "gain": [0.0, 1.0, 1.0, 0.0],
        }
    )


def test_each_product_gets_its_own_score() -> None:
    index = title_index()
    run = rerank.score_with_index(judgments(), index)
    assert run.height == 4
    for query_id, product_id, score in run.iter_rows():
        query = {7: "red lamp", 8: "chair"}[query_id]
        assert score == index.score(query, [product_id])[0]
    assert metrics.rerank_metrics(run, judgments())["ndcg"].to_list() == [1, 1]


def test_retrieval_run() -> None:
    run = retrieve.search_all(judgments(), title_index())
    assert run.select("query_id", "product_id").rows() == [(7, "p1"), (7, "p2"), (8, "p3")]


def test_random_scores_ignore_the_row_order() -> None:
    first, second = rerank.score_random(judgments()), rerank.score_random(judgments().reverse())
    assert first.equals(second)
    assert first["score"].n_unique() == 4


def test_an_existing_run_is_not_scored_again(tmp_path: Path) -> None:
    path = tmp_path / "random_test.parquet"
    run = rerank.get_run(judgments(), rerank.score_random, path)

    def fail(_: pl.DataFrame) -> pl.DataFrame:
        raise AssertionError("scored twice")

    assert rerank.get_run(judgments(), fail, path).equals(run)
