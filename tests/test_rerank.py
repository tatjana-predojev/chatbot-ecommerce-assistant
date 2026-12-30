import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from eval import rerank
from search import embeddings, rerankers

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


@pytest.mark.parametrize("split", ["test", "train"])
@pytest.mark.parametrize("method", [*embeddings.MODELS, "hybrid", *rerankers.RERANKERS])
def test_new_methods_are_scored_on_dev_only(
    method: str, split: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["rerank.py", "--method", method, "--split", split])
    with pytest.raises(SystemExit):
        rerank.main()
    assert "dev only" in capsys.readouterr().err
