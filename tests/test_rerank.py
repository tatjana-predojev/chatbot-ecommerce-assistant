import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from eval import rerank, retrieve
from pipeline import rerank as pipeline_rerank
from search import embeddings

JUDGMENTS = pl.DataFrame({"query_id": [7, 7, 8, 7], "product_id": ["p1", "p2", "p1", "p3"]})


def save_vectors(folder: Path) -> None:
    # Stored in another order than the judgments, and with different lengths.
    embeddings.save_part(folder / "queries", ["8", "7"], np.array([[0.0, 2.0], [5.0, 0.0]]))
    embeddings.save_part(folder / "products", ["p3", "p1"], np.array([[-1.0, 0.0], [3.0, 4.0]]))


def test_score_is_the_cosine_of_each_row(tmp_path: Path) -> None:
    save_vectors(tmp_path)
    embeddings.save_part(tmp_path / "products", ["p2"], np.array([[0.0, 9.0]]))
    run = rerank.score_with_vectors(JUDGMENTS, tmp_path)
    assert run.select("query_id", "product_id").equals(JUDGMENTS)
    assert run["score"].to_list() == pytest.approx([0.6, 0, 0.8, -1], abs=1e-3)


def test_a_missing_vector_is_an_error(tmp_path: Path) -> None:
    save_vectors(tmp_path)
    with pytest.raises(ValueError, match="1 of 3 IDs have no vector"):
        rerank.score_with_vectors(JUDGMENTS, tmp_path)


def test_searching_all_products_is_only_scored_on_dev(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["retrieve.py", "--method", "bge_m3", "--split", "test"])
    with pytest.raises(SystemExit):
        retrieve.main()
    monkeypatch.setattr(sys, "argv", ["rerank.py", "--model", "bge_rerank", "--split", "test", "--pairs", "top50"])
    with pytest.raises(SystemExit):
        pipeline_rerank.main()
