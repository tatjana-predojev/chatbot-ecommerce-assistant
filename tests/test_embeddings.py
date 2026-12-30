from pathlib import Path

import numpy as np
import polars as pl
import pytest

from eval import retrieve
from pipeline import embed as pipeline
from search import embeddings

TABLE = pl.DataFrame({"id": ["a", "b", "c", "d", "e"], "text": ["1", "22", "333", "4444", "55555"]})


def direction(value: str) -> np.ndarray:
    """An invented vector that depends only on the text."""
    return np.array([len(value), 1.0], dtype=np.float32)


class FakeEmbedder:
    def __init__(self, fail_at_call: int | None = None) -> None:
        self.calls: list[tuple[list[str], str]] = []
        self.fail_at_call = fail_at_call

    def __call__(self, texts: list[str], instruction: str) -> tuple[np.ndarray, dict[str, object]]:
        if len(self.calls) + 1 == self.fail_at_call:
            raise ConnectionError
        self.calls.append((texts, instruction))
        return np.stack([direction(value) for value in texts]), {"usd": 0.5}


def expected(texts: list[str]) -> np.ndarray:
    return embeddings.normalise(np.stack([direction(value) for value in texts]))


def test_vectors_come_back_in_the_requested_order(tmp_path: Path) -> None:
    pipeline.embed_missing(TABLE, tmp_path, FakeEmbedder(), part_size=2)
    vectors = embeddings.load(tmp_path, ["e", "a", "d", "a"])
    assert vectors.dtype == np.float16
    np.testing.assert_allclose(vectors, expected(["55555", "1", "4444", "1"]), atol=1e-3)
    np.testing.assert_allclose(np.linalg.norm(vectors.astype(np.float32), axis=1), 1, atol=1e-3)


def test_second_run_embeds_nothing(tmp_path: Path) -> None:
    pipeline.embed_missing(TABLE, tmp_path, FakeEmbedder())
    again = FakeEmbedder()
    pipeline.embed_missing(TABLE, tmp_path, again)
    assert again.calls == []


def test_interrupted_run_continues_with_the_missing_rows(tmp_path: Path) -> None:
    with pytest.raises(ConnectionError):
        pipeline.embed_missing(TABLE, tmp_path, FakeEmbedder(fail_at_call=2), part_size=2)
    assert embeddings.stored_ids(tmp_path) == ["a", "b"]
    again = FakeEmbedder()
    pipeline.embed_missing(TABLE, tmp_path, again, "find: ", part_size=2)
    assert again.calls == [(["333", "4444"], "find: "), (["55555"], "find: ")]
    ids = TABLE["id"].to_list()
    np.testing.assert_allclose(embeddings.load(tmp_path, ids), expected(TABLE["text"].to_list()), atol=1e-3)


def test_cost_is_added_up(tmp_path: Path) -> None:
    pipeline.embed_missing(TABLE, tmp_path / "products", FakeEmbedder(), part_size=2)
    pipeline.embed_missing(TABLE, tmp_path / "queries", FakeEmbedder())
    assert pipeline.spent(tmp_path) == 2.0


def test_load_rejects_unknown_ids(tmp_path: Path) -> None:
    embeddings.save_part(tmp_path, ["a"], np.ones((1, 2)))
    with pytest.raises(ValueError, match="1 of 2 IDs"):
        embeddings.load(tmp_path, ["a", "x"])


@pytest.mark.parametrize("vectors", [np.zeros((1, 2)), np.array([[np.nan, 1.0]]), np.ones((2, 2))])
def test_broken_vectors_are_not_saved(tmp_path: Path, vectors: np.ndarray) -> None:
    with pytest.raises(ValueError):
        embeddings.save_part(tmp_path, ["a"], vectors)
    assert embeddings.stored_ids(tmp_path) == []


def test_changed_settings_are_rejected(tmp_path: Path) -> None:
    for name in embeddings.MODELS:
        embeddings.check_settings(tmp_path / name, embeddings.settings(name))
        embeddings.check_settings(tmp_path / name, embeddings.settings(name))
    with pytest.raises(ValueError, match="Delete it"):
        embeddings.check_settings(tmp_path / "bge_m3", {**embeddings.settings("bge_m3"), "max_length": 512})


def test_only_qwen_queries_have_an_instruction() -> None:
    assert [name for name, model in embeddings.MODELS.items() if model.query_instruction] == ["qwen3_emb"]


def test_graded_products_are_those_of_dev_and_test(tmp_path: Path) -> None:
    (tmp_path / "esci").mkdir()
    pl.DataFrame(
        {
            "product_id": ["p3", "p1", "p2"],
            "title": ["C", "A", "B"],
            "brand": [""] * 3,
            "color": [""] * 3,
            "bullets": [""] * 3,
        }
    ).write_parquet(tmp_path / "esci" / "products.parquet")
    pl.DataFrame(
        {
            "query_id": [10, 10, 9, 8],
            "query": ["x", "x", "y", "z"],
            "product_id": ["p1", "p3", "p1", "p2"],
            "split": ["dev", "dev", "test", "train"],
        }
    ).write_parquet(tmp_path / "esci" / "judgments.parquet")
    assert pipeline.load_products(tmp_path, "graded")["id"].to_list() == ["p1", "p3"]
    assert pipeline.load_products(tmp_path, "all")["id"].to_list() == ["p1", "p2", "p3"]
    assert pipeline.load_queries(tmp_path).rows() == [("9", "y"), ("10", "x")]


def test_min_cosine() -> None:
    first = np.array([[1.0, 0.0], [1.0, 1.0]])
    assert pipeline.min_cosine(first, 3 * first) == pytest.approx(1)
    assert pipeline.min_cosine(first, np.array([[1.0, 0.0], [1.0, 0.0]])) == pytest.approx(0.5**0.5)


def test_exact_search_equals_a_full_sort(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    products, queries = rng.normal(size=(50, 8)), rng.normal(size=(6, 8))
    ids = [f"p{row}" for row in range(50)]
    for start, stop in ((0, 3), (3, 30), (30, 50)):  # the first part has fewer products than k
        embeddings.save_part(tmp_path, ids[start:stop], products[start:stop])
    scores = embeddings.normalise(queries) @ embeddings.normalise(products).T
    for row, found in enumerate(embeddings.search_exact(tmp_path, queries, k=10)):
        order = np.argsort(-scores[row])[:10]
        assert [product_id for product_id, _ in found] == [ids[i] for i in order]
        assert [score for _, score in found] == pytest.approx(scores[row][order].tolist(), abs=1e-3)


def test_search_with_vectors_needs_the_whole_catalogue(tmp_path: Path) -> None:
    embeddings.save_part(tmp_path / "queries", ["10", "9"], np.array([[1.0, 0.0], [0.0, 1.0]]))
    embeddings.save_part(tmp_path / "products", ["p1", "p2"], np.array([[1.0, 0.1], [0.1, 1.0]]))
    judgments = pl.DataFrame({"query_id": [10, 9, 10]})
    run = retrieve.search_vectors(judgments, tmp_path, ["p2", "p1"], k=1)
    assert run.select("query_id", "product_id").rows() == [(9, "p2"), (10, "p1")]
    with pytest.raises(ValueError, match="2 products, expected the 3"):
        retrieve.search_vectors(judgments, tmp_path, ["p1", "p2", "p3"])


def test_budget_counts_all_models_of_the_phase(tmp_path: Path) -> None:
    for name in embeddings.MODELS:
        pipeline.embed_missing(TABLE, tmp_path / name / "products", FakeEmbedder())
    (tmp_path / "bge_m3" / "smoke.json").write_text('{"usd": 0.25}')
    assert pipeline.phase_spent(tmp_path, "qwen3_emb") == 1.25
    assert pipeline.phase_spent(tmp_path, "openai_small") == 0.5
