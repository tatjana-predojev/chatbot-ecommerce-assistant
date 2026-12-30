"""Sparse vectors, and searches in a running Qdrant. Tests that need Qdrant are skipped if it is not running."""

import socket
from collections.abc import Iterator

import numpy as np
import polars as pl
import pytest
from qdrant_client import QdrantClient

from eval import qdrant as evaluation
from pipeline import index
from search import bm25, embeddings, fusion, qdrant, sparse

COLLECTION = "test_shop_assistant"
VOCABULARY = {"red": 4, "lamp": 7, "chair": 9}


def test_document_vector_by_hand() -> None:
    vector = sparse.document_vector(["red", "lamp", "red"], VOCABULARY, average_length=2)
    norm = 1.2 * (1 - 0.75 + 0.75 * 3 / 2)
    assert vector.indices == [4, 7]
    assert vector.values == pytest.approx([2 / (2 + norm), 1 / (1 + norm)])


def test_query_vector_counts_known_words() -> None:
    assert sparse.query_vector("Red red unknown CHAIR", VOCABULARY) == ([4, 9], [2.0, 1.0])
    assert sparse.query_vector("unknown", VOCABULARY) == ([], [])


def test_payload_has_no_empty_fields() -> None:
    row = {"product_id": ["p1"], "price": [9.5], "brand": [""], "rating": [4.0], "subcategory": [None]}
    assert index.payloads(pl.DataFrame(row)) == [{"product_id": "p1", "price": 9.5, "rating": 4.0}]
    assert index.payloads(pl.DataFrame({"product_id": ["p1"], "brand": ["x"]})) == [{"product_id": "p1"}]


def test_share_found_and_choice_of_ef() -> None:
    assert evaluation.share_found({1: ["a", "b"], 2: ["c", "d"]}, {1: ["b", "a"], 2: ["d", "x"]}) == 0.75
    assert evaluation.choose_ef({"64": {"found": 0.9}, "128": {"found": 0.95}, "256": {"found": 0.99}}) == 128
    assert evaluation.choose_ef({"64": {"found": 0.5}, "128": {"found": 0.6}}) == 128


# Tests with a running Qdrant

COUNT, SIZE = 60, 8
WORDS = ["red", "blue", "lamp", "chair", "table", "wood", "steel", "small"]


@pytest.fixture(scope="module")
def client() -> Iterator[QdrantClient]:
    try:
        socket.create_connection(("localhost", 6334), timeout=0.5).close()
    except OSError:
        pytest.skip("Qdrant is not running")
    client = qdrant.connect()
    client.delete_collection(COLLECTION)
    yield client
    client.delete_collection(COLLECTION)


@pytest.fixture(scope="module")
def shop(client: QdrantClient) -> tuple[pl.DataFrame, np.ndarray, dict[str, int]]:
    """Invented products with random words, vectors and prices, loaded into a temporary collection."""
    rng = np.random.default_rng(0)
    titles = [" ".join(rng.choice(WORDS, size=rng.integers(2, 7))) for _ in range(COUNT)]
    empty = [""] * COUNT
    table = pl.DataFrame(
        {
            "product_id": [f"p{row:02}" for row in range(COUNT)],
            "title": titles,
            "brand": empty,
            "color": empty,
            "bullets": empty,
            "price": rng.uniform(1, 100, COUNT),
            "rating": [4.0] * COUNT,
            "subcategory": empty,
        }
    )
    vectors = embeddings.normalise(rng.normal(size=(COUNT, SIZE)))
    vocabulary = {word: number for number, word in enumerate(WORDS)}
    index.create_collection(client, COLLECTION, SIZE, large=False)
    average = index.average_length(table)
    client.upload_points(COLLECTION, index.points(table, 0, vectors, vocabulary, average), wait=True)
    return table, vectors, vocabulary


QUERY = "small red lamp red"


def query_embedding() -> np.ndarray:
    return embeddings.normalise(np.random.default_rng(1).normal(size=(1, SIZE)))[0]


def bm25_scores(table: pl.DataFrame) -> dict[str, float]:
    ids = table["product_id"].to_list()
    return dict(bm25.BM25Index.build(table["title"].to_list(), ids).search(QUERY, COUNT))


def test_sparse_scores_equal_bm25s(client: QdrantClient, shop: tuple) -> None:
    table, _, vocabulary = shop
    scores = dict(qdrant.sparse_search(client, COLLECTION, sparse.query_vector(QUERY, vocabulary), COUNT))
    assert scores == pytest.approx(bm25_scores(table), abs=1e-3)


def keyword_ranking(client: QdrantClient, words: sparse.SparseVector) -> list[str]:
    """The BM25 ranking of Qdrant, because equal BM25 scores have no fixed order."""
    return [product_id for product_id, _ in qdrant.sparse_search(client, COLLECTION, words, qdrant.PREFETCH)]


@pytest.mark.parametrize(("k", "weights"), [(10, (1, 1)), (60, (1, 3)), (10, (2, 1))])
def test_qdrant_and_fusion_give_the_same_order(
    client: QdrantClient, shop: tuple, k: int, weights: tuple[float, float]
) -> None:
    table, vectors, vocabulary = shop
    dense = query_embedding()
    words = sparse.query_vector(QUERY, vocabulary)
    ids = table["product_id"].to_list()
    keyword = keyword_ranking(client, words)
    assert 0 < len(keyword) < COUNT  # some products are found by the embeddings only
    by_vector = [ids[row] for row in np.argsort(-(vectors @ dense))]
    expected = fusion.rrf([keyword, by_vector], weights, k)

    found = qdrant.hybrid_search(client, COLLECTION, dense, words, COUNT, k=k, weights=weights)
    assert dict(found) == pytest.approx(expected, abs=1e-5)
    # Equal scores may swap places, so compare the scores in order.
    assert [expected[p] for p, _ in found] == pytest.approx(sorted(expected.values(), reverse=True), abs=1e-5)


def test_price_limit_reaches_both_prefetches(client: QdrantClient, shop: tuple) -> None:
    table, vectors, vocabulary = shop
    dense, words = query_embedding(), sparse.query_vector(QUERY, vocabulary)
    ids = table["product_id"].to_list()
    cheap = set(table.filter(pl.col("price") <= 20)["product_id"])
    keyword = keyword_ranking(client, words)
    by_vector = [ids[row] for row in np.argsort(-(vectors @ dense))]
    before = fusion.rrf([[p for p in ranking if p in cheap] for ranking in (keyword, by_vector)], [1, 1], fusion.K)
    after = {p: score for p, score in fusion.rrf([keyword, by_vector], [1, 1], fusion.K).items() if p in cheap}

    found = dict(qdrant.hybrid_search(client, COLLECTION, dense, words, COUNT, max_price=20))
    assert 0 < len(cheap) < COUNT and before != pytest.approx(after, abs=1e-3)
    # The scores are those of rankings that were filtered before they were merged.
    assert found == pytest.approx(before, abs=1e-5)
