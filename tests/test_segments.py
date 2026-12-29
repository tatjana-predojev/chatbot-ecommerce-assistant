import io
import json

import polars as pl
import pytest

from eval.rerank import filter_segment
from pipeline import segments

HOME, APPLIANCES, BOOKS = "Home and Kitchen", "Appliances", "Books"


@pytest.mark.parametrize(
    ("categories", "expected"),
    [
        ([HOME, HOME, None, None], "unknown"),  # only 2 known
        ([HOME, APPLIANCES, BOOKS], "home_kitchen"),  # exactly 3 known, and both categories count
        ([HOME, BOOKS, BOOKS], "other"),
        ([HOME, HOME, BOOKS, BOOKS], "other"),  # exactly half is not more than half
        ([HOME, HOME, BOOKS, None, None, None], "home_kitchen"),  # unknown products do not count
        ([None, None, None], "unknown"),
    ],
)
def test_query_rule(categories: list[str | None], expected: str) -> None:
    ids = [f"p{i}" for i in range(len(categories))]
    judgments = pl.DataFrame({"query_id": [1] * len(ids), "product_id": ids})
    known = [(i, c) for i, c in zip(ids, categories, strict=True) if c]
    table = pl.DataFrame(known, schema={"product_id": pl.String, "category": pl.String}, orient="row")
    assert segments.segment_queries(judgments, table).rows() == [(1, expected)]


@pytest.mark.parametrize("chunk_size", [1, 7, 1000])
def test_read_pairs_does_not_depend_on_the_chunks(chunk_size: int) -> None:
    pairs = {"A1": HOME, "A2": BOOKS, "A3": ""}
    file = io.BytesIO(json.dumps(pairs).encode())
    assert dict(segments.read_pairs(file, chunk_size)) == pairs


@pytest.mark.parametrize("text", [b'{"A1": "x", "A2": 3, "A3": "y"}', b'{"A1": "x", "A2'])
def test_read_pairs_rejects_other_content(text: bytes) -> None:
    with pytest.raises(ValueError, match="unexpected"):
        list(segments.read_pairs(io.BytesIO(text)))


def test_match_categories_keeps_only_esci_products() -> None:
    file = io.BytesIO(json.dumps({"A1": HOME, "A2": BOOKS}).encode())
    assert segments.match_categories(file, {"A2", "A9"}).rows() == [("A2", BOOKS)]


def test_filter_segment() -> None:
    result = pl.DataFrame({"query_id": [1, 2], "ndcg": [0.5, 0.7]})
    table = pl.DataFrame({"query_id": [1, 2, 3], "segment": ["other", "home_kitchen", "home_kitchen"]})
    assert filter_segment(result, table, "home_kitchen").rows() == [(2, 0.7)]
    with pytest.raises(ValueError, match="no query"):
        filter_segment(result, table, "unknown")
    with pytest.raises(ValueError, match="1 queries have no segment"):
        filter_segment(result, table.head(1), "other")
