from pathlib import Path

import polars as pl
import pytest

from eval import metrics, report


def make_inputs(runs_dir: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Queries 1 and 2 are in test, 3 and 4 are in dev. Each has an Exact product "e" and an Irrelevant one "i"."""
    judgments = pl.DataFrame(
        [
            {"query_id": q, "query": "x Without y" if q == 3 else "withouts", "product_id": p, "label": label, "gain": gain, "split": split}
            for q, split in ((1, "test"), (2, "test"), (3, "dev"), (4, "dev"))
            for p, label, gain in (("e", "E", 1.0), ("i", "I", 0.0))
        ]
    )
    segments = pl.DataFrame({"query_id": [1, 2, 3, 4], "segment": ["home_kitchen", "other", "other", "other"]})

    def run(good: set[int], queries: tuple[int, ...]) -> pl.DataFrame:
        rows = [(q, p, float((p == "e") == (q in good))) for q in queries for p in ("e", "i")]
        return pl.DataFrame(rows, schema=metrics.RUN_COLUMNS, orient="row")

    # bm25_title is right for query 1 only, bm25_full for both, random for none.
    for method, good in (("random", set()), ("bm25_title", {1}), ("bm25_full", {1, 2})):
        metrics.write_run(run(good, (1, 2)), metrics.rerank_run_path(method, "test", runs_dir))
    # On dev, bm25_full is right for query 4 only, which does not have the word "without".
    for method, good in (("random", set()), ("bm25_full", {4})):
        metrics.write_run(run(good, (3, 4)), metrics.rerank_run_path(method, "dev", runs_dir))
    for method in ("bm25_title", "bm25_full"):
        metrics.write_run(run({3, 4}, (3, 4)), metrics.retrieval_run_path(method, "dev", runs_dir))
    return judgments, segments


def test_table_numbers(tmp_path: Path) -> None:
    text = report.build_tables(*make_inputs(tmp_path), tmp_path)
    every, home = text.split("### The 1 home and kitchen test queries")
    assert "### All 2 test queries" in every
    # The Exact product is at rank 2 in a wrong order: MRR 1/2 and nDCG 1/log2(3) = 0.631.
    assert "| Random order | 0.631 [0.631, 0.631] | 0.631 [0.631, 0.631] | 0.500 [0.500, 0.500] |" in every
    assert "| BM25, title only | 0.815 [0.631, 1.000] |" in every
    assert "| BM25, title + brand + color + bullets | +0.185 [+0.000, +0.369] |" in every
    assert "| Random order | -0.185 [-0.369, +0.000] |" in every
    assert "| BM25, title only | 1.000 [1.000, 1.000] |" in home
    assert '| With the word "without" | 1 | 0.631 [0.631, 0.631] | 0.631 [0.631, 0.631] | +0.000' in home
    assert "| All others | 1 | 0.631 [0.631, 0.631] | 1.000 [1.000, 1.000] | +0.369" in home
    assert "| Highest possible | 1.000 | 1.000 |" in home


def test_a_missing_run_names_the_command(tmp_path: Path) -> None:
    judgments, segments = make_inputs(tmp_path)
    metrics.rerank_run_path("bm25_full", "test", tmp_path).unlink()
    with pytest.raises(SystemExit, match="eval/rerank.py --method bm25_full --split test"):
        report.build_tables(judgments, segments, tmp_path)


def test_replacing_the_tables_keeps_the_handwritten_text() -> None:
    page = f"# Title\n\nBefore.\n\n{report.START}\nold\n{report.END}\n\nAfter.\n"
    once = report.replace_tables(page, "new")
    assert once == f"# Title\n\nBefore.\n\n{report.START}\n\nnew\n\n{report.END}\n\nAfter.\n"
    assert report.replace_tables(once, "new") == once
    with pytest.raises(ValueError, match="two lines once"):
        report.replace_tables("no markers", "new")
