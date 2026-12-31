from pathlib import Path

import polars as pl

from eval import german as evaluation
from eval import metrics
from pipeline import german, rerank


def test_numbers_must_survive() -> None:
    assert german.problem("1.7 fridge 44x25", "1,7 Kühlschrank 44x25") is None
    assert german.problem("2 cups 2 lids", "2 Tassen mit Deckeln") == "number missing"
    assert german.problem("cup", "  ") == "empty"
    assert german.problem("cup", "Tasse\nOder: Becher") == "too long"


def test_choose_queries() -> None:
    names = ["red cup", "12” pan", "tasse café", "other thing", "train cup"]
    splits = ["dev", "test", "dev", "dev", "train"]
    ids = list(range(5))
    judgments = pl.DataFrame({"query_id": ids * 2, "query": names * 2, "split": splits * 2})
    segments = pl.DataFrame({"query_id": ids, "segment": ["home_kitchen"] * 3 + ["other", "home_kitchen"]})
    assert german.choose_queries(judgments, segments)["query"].to_list() == ["red cup", "12” pan"]


def test_failed_translations_are_asked_twice_and_nothing_is_asked_again(tmp_path: Path) -> None:
    asked = []

    def ask(task: str, text: str) -> tuple[str, int, int]:
        asked.append(text)
        return {"red cup": "rote Tasse", "3 pans": "Pfannen"}[text], 100, 10

    texts = {1: "red cup", 2: "3 pans"}
    for _ in range(2):
        assert german.translate(texts, "german", tmp_path, ask) == {1: "rote Tasse"}
    assert sorted(asked) == ["3 pans", "3 pans", "red cup"]
    queries = pl.DataFrame({"query_id": [1, 2], "split": ["dev", "dev"], "query": list(texts.values())})
    checks = german.check_summary(queries, german.read_answers(tmp_path))["dev"]
    assert (checks["failed_first"], checks["dropped"], checks["kept"]) == (1, 1, 1)


def test_translated_queries_replace_the_english_ones() -> None:
    judgments = pl.DataFrame({"query_id": [1, 1, 2], "product_id": ["a", "b", "a"], "query": ["cup", "cup", "pan"]})
    queries = pl.DataFrame({"query_id": [1], "query": ["cup"], "german": ["Tasse"], "back": ["mug"]})
    rows = evaluation.replace_queries(judgments, queries, "german")
    assert rows.rows() == [(1, "a", "Tasse"), (1, "b", "Tasse")]


def test_pairs_for_the_reranker_are_not_repeated(tmp_path: Path) -> None:
    judgments = pl.DataFrame({"query_id": [1, 1], "product_id": ["a", "b"]})
    for method, products in (("hybrid", ["b", "c"]), ("bge_m3", ["c", "d"])):
        run = pl.DataFrame({"query_id": [1, 1], "product_id": products, "score": [2.0, 1.0]})
        metrics.write_run(run, metrics.retrieval_run_path(method, "dev", tmp_path))
    assert rerank.translated_pairs(judgments, tmp_path)["product_id"].to_list() == ["a", "b", "c", "d"]
