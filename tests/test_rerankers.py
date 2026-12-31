import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from eval import latency
from gpu.rerank import cut_products
from pipeline import costs
from pipeline import rerank as pipeline
from search import rerankers

PAIRS = pl.DataFrame(
    {"query_id": [1, 1, 2], "product_id": ["a", "b", "a"], "query": ["q1", "q1", "q2"], "text": ["ta", "tb", "ta"]}
)


class WordTokenizer:
    """One token per word, called like a Hugging Face tokenizer."""

    def __call__(self, texts, add_special_tokens, return_offsets_mapping=False):
        offsets = []
        for text in texts:
            row, start = [], 0
            for word in text.split():
                start = text.index(word, start)
                row.append((start, start + len(word)))
                start += len(word)
            offsets.append(row)
        return {"input_ids": [[0] * len(row) for row in offsets], "offset_mapping": offsets}


def test_only_the_product_text_is_cut() -> None:
    pairs = [("red  lamp", "one two  three four"), ("lamp", "one two"), ("a b c d e f", "one two")]
    cut = cut_products(WordTokenizer(), pairs, 5)
    assert cut == [("red  lamp", "one two  three"), ("lamp", "one two"), ("a b c d e f", "")]


def test_an_interrupted_job_continues_and_a_second_run_does_nothing(tmp_path: Path) -> None:
    asked: list[tuple[str, str]] = []

    def score(pairs: list[tuple[str, str]]) -> tuple[np.ndarray, dict[str, object]]:
        if len(asked) == 2 and len(pairs) == 2:
            raise AssertionError("scored twice")
        asked.extend(pairs)
        return np.arange(len(pairs), dtype=np.float32) + 0.5, {"usd": 0.25}

    pipeline.score_missing(PAIRS.head(2), tmp_path, score, part_size=2)
    pipeline.score_missing(PAIRS, tmp_path, score, part_size=2)
    pipeline.score_missing(PAIRS, tmp_path, score, part_size=2)
    assert asked == [("q1", "ta"), ("q1", "tb"), ("q2", "ta")]
    # In the order of the pairs that were asked for.
    loaded = rerankers.load(PAIRS.reverse(), tmp_path)
    assert loaded.rows() == [(2, "a", 0.5), (1, "b", 1.5), (1, "a", 0.5)]
    assert costs.spent(tmp_path) == 0.5


def test_missing_and_invalid_scores_are_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="3 of 3 pairs have no score"):
        rerankers.load(PAIRS, tmp_path)
    with pytest.raises(ValueError, match="not finite"):
        rerankers.save_part(tmp_path, PAIRS.head(1).with_columns(score=pl.lit(float("nan"))))


def test_only_the_top_is_reranked() -> None:
    candidates = pl.DataFrame({"query_id": [1, 1, 1, 1, 2], "product_id": list("abcda"), "score": [9.0, 8, 7, 6, 5]})
    # c also has a score, because it was graded, but it is below the depth and keeps its place.
    scores = pl.DataFrame({"query_id": [1, 1, 1, 2], "product_id": list("abca"), "score": [-3.0, 2.0, 99.0, 0.0]})
    result = rerankers.rerank_top(candidates, scores, 2)
    assert result.sort("query_id", "score", descending=[False, True])["product_id"].to_list() == list("bacda")
    assert result.group_by("query_id", maintain_order=True).agg(pl.col("score").n_unique())["score"].to_list() == [4, 1]
    with pytest.raises(ValueError, match="no reranker score"):
        rerankers.rerank_top(candidates, scores.head(1), 2)


def test_the_modal_budget_counts_embeddings_and_rerankers(tmp_path: Path) -> None:
    for folder, usd in (("vectors/bge_m3", 1.0), ("vectors/openai_small", 0.5), ("runs/rerankers/x", 0.25)):
        path = tmp_path / folder / "products"
        path.mkdir(parents=True)
        (path / "jobs.jsonl").write_text(json.dumps({"usd": usd}) + "\n")
    for name in ("smoke.json", "latency_l4.json"):
        (tmp_path / "runs" / "rerankers" / "x" / name).write_text('{"usd": 0.125}')
    (tmp_path / "runs" / "training").mkdir()
    (tmp_path / "runs" / "training" / "training.json").write_text('{"usd": 2.0}')
    assert costs.modal_spent(tmp_path, tmp_path / "runs") == 3.5
    assert costs.openai_spent(tmp_path) == 0.5
    (tmp_path / "german").mkdir()
    (tmp_path / "german" / "jobs.jsonl").write_text('{"usd": 0.25}')
    assert costs.openai_spent(tmp_path) == 0.75
    assert costs.modal_spent(tmp_path, tmp_path / "runs") == 3.5
    costs.check_budget("modal", 1.5, 8.5)
    with pytest.raises(SystemExit, match="over the budget"):
        costs.check_budget("modal", 1.5, 8.6)


def test_latency_summary() -> None:
    assert latency.summary([1.0, 2.0, 3.0]) == {"queries": 3, "median_ms": 2.0, "p95_ms": 2.9}
