import json
from pathlib import Path

import polars as pl
import pytest

from eval import german, latency, latency_query, metrics, report


def test_grades_of_the_first_results() -> None:
    judgments = pl.DataFrame({"query_id": [1, 1, 1], "product_id": ["a", "b", "c"], "label": ["E", "S", "I"]})
    found = pl.DataFrame({"query_id": [1] * 5, "product_id": list("axbyc"), "score": [5.0, 4.0, 3.0, 2.0, 1.0]})
    row = report.grade_table({"hybrid": found}, judgments, k=4).splitlines()[-1]
    assert row.endswith("| 25.0% | 25.0% | 0.0% | 0.0% | 50.0% |")


def make_inputs(runs_dir: Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict]:
    """Queries 1 and 3 are also translated.

    Queries 1 and 2 are in test, 3 and 4 are in dev. Each has an Exact product "e" and an Irrelevant one "i"."""
    judgments = pl.DataFrame(
        [
            {"query_id": q, "query": "x Without y" if q == 3 else "withouts", "product_id": p, "label": label, "gain": gain, "split": split}
            for q, split in ((1, "test"), (2, "test"), (3, "dev"), (4, "dev"))
            for p, label, gain in (("e", "E", 1.0), ("i", "I", 0.0))
        ]
    )
    segments = pl.DataFrame({"query_id": [1, 2, 3, 4], "segment": ["home_kitchen", "other", "home_kitchen", "other"]})

    def run(good: set[int], queries: tuple[int, ...]) -> pl.DataFrame:
        rows = [(q, p, float((p == "e") == (q in good))) for q in queries for p in ("e", "i")]
        return pl.DataFrame(rows, schema=metrics.RUN_COLUMNS, orient="row")

    # bm25_title is right for query 1 only, random for none, all others for both.
    for method in report.TEST_METHODS:
        good = {"random": set(), "bm25_title": {1}}.get(method, {1, 2})
        metrics.write_run(run(good, (1, 2)), metrics.rerank_run_path(method, "test", runs_dir))
    # On dev, bm25_full is right for query 4 only, which does not have the word "without".
    # The embedding models: bge_m3 is right for query 3 only, the others for both.
    dev_good = {"random": set(), "bm25_full": {4}, "bge_m3": {3}, "qwen3_emb": {3, 4}, "openai_small": {3, 4}, "hybrid": {3, 4}}
    dev_good |= {"bge_rerank": {4}, "qwen3_rerank": {3, 4}, "bge_rerank_ft": {3, 4}}
    for method, good in dev_good.items():
        metrics.write_run(run(good, (3, 4)), metrics.rerank_run_path(method, "dev", runs_dir))
    for method in ("bm25_title", "bm25_full", "bge_m3", "hybrid", "bge_rerank", "qwen3_rerank", "bge_rerank_ft"):
        metrics.write_run(run({3, 4}, (3, 4)), metrics.retrieval_run_path(method, "dev", runs_dir))
    for method in ("bge_rerank", "qwen3_rerank"):
        for device, seconds in (("l4", 0.5), ("cpu", 20.0)):
            path = latency.result_path(method, device, runs_dir)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"median_ms": 1000 * seconds, "p95_ms": 1500 * seconds}))
    row = {"found": 0.961, "median_ms": 3.21, "p95_ms": 5.0}
    result = {
        "products": 1234,
        "dense": {"64": {**row, "found": 0.9}, "128": row},
        "chosen_ef": 128,
        "hybrid": {"recall@10": 0.25, "recall@100": 0.5, "median_ms": 7.0, "p95_ms": 9.0},
    }
    (runs_dir / "qdrant_dev.json").write_text(json.dumps(result))
    # In German, only the rerankers are right. Translated back, every method is.
    for variant in german.VARIANTS:
        folder = german.variant_dir(variant, runs_dir)
        for method in german.METHODS:
            good = {3} if variant == "back" or method in german.RERANKERS else set()
            metrics.write_run(run(good, (3,)), metrics.rerank_run_path(method, "dev", folder))
            metrics.write_run(run({3}, (3,)), metrics.retrieval_run_path(method, "dev", folder))
            test_good = {1} if variant == "back" else set()
            metrics.write_run(run(test_good, (1,)), metrics.rerank_run_path(method, "test", folder))
            if method in german.RERANKERS:
                metrics.write_run(run({3}, (3,)), german.dense_reranked_path(method, folder))
    translated = {"query": ["withouts", "x Without y"], "german": ["ohne", "x ohne y"], "back": ["none", "x lacking y"]}
    queries = pl.DataFrame({"query_id": [1, 3], "split": ["test", "dev"], **translated})
    times = {"median_ms": 100.0, "p95_ms": 200.0}
    speeds = {
        latency_query.embedding_path("bge_m3", "l4", runs_dir): times,
        latency_query.embedding_path("bge_m3", "cpu", runs_dir): times,
        latency_query.embedding_path("qwen3_emb", "l4", runs_dir): times,
        latency_query.embedding_path("openai_small", "openai", runs_dir): {**times, "usd_per_search": 0.001},
        latency_query.translation_path(runs_dir): {**times, "usd_per_search": 0.002},
        latency_query.qdrant_path(runs_dir): {"bm25_full": times, "bge_m3": times, "hybrid": times},
        runs_dir / "failure_groups.json": {"A": [3], "B": [4]},
    }
    for path, content in speeds.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content))
    check = {"queries": 2, "failed_first": 1, "dropped": 1, "kept": 1, "identical_to_english": 0}
    return judgments, segments, queries, {"model": "some-model", "checks": {"dev": check}}


def test_table_numbers(tmp_path: Path) -> None:
    text = report.build_tables(*make_inputs(tmp_path), tmp_path, tmp_path)
    test, dev = text.split("## Ranking the graded products, `dev`")
    every, home = test.split("### The 1 home and kitchen test queries")
    assert "### All 2 test queries" in every
    # The Exact product is at rank 2 in a wrong order: MRR 1/2 and nDCG 1/log2(3) = 0.631.
    assert "| Random order | 0.631 [0.631, 0.631] | 0.631 [0.631, 0.631] | 0.500 [0.500, 0.500] |" in every
    assert "| BM25, title only | 0.815 [0.631, 1.000] |" in every
    assert "| BM25, title only - BM25, title + brand + color + bullets | -0.185 [-0.369, +0.000] |" in every
    assert "| Random order - BM25, title + brand + color + bullets | -0.369 [-0.369, -0.369] |" in every
    # 0.1 s of embedding, search and 0.5 s of reranking. Only the first and the last cost money.
    line = "| Hybrid + bge-reranker-v2-m3 |  | 100 / 200 ms | 100 / 200 ms | 500 / 750 ms | 700 ms | $0.1764 |"
    assert line in every + home
    assert "| 100 ms | $0 |" in every + home
    # BGE-M3 is right for query 3 only, where BM25 is wrong.
    assert "| A | 1 | 1 | 1 | 0 | 1 |" in dev
    assert "| B | 1 | 0 | 0 | 0 | 0 |" in dev
    assert "| BM25, title only | 1.000 [1.000, 1.000] |" in home
    assert "| Highest possible | 1.000 | 1.000 |" in dev

    assert dev.count("(chosen)") == 2  # one hybrid setting and one hnsw_ef
    assert "| 128 (chosen) | 96.1% | 3.2 ms | 5.0 ms |" in dev
    assert "| BGE-M3 alone | 0.815 | 0.815 | 1.000 | 1.000 |" in dev

    assert "| bge-reranker-v2-m3 | 0.50 s | 0.75 s | 20.00 s | 30.00 s |" in dev

    dev_every, rest = dev.split("### The 1 home and kitchen dev queries")
    dev_home, without = rest.split('### Queries with "without"')
    assert "| Qwen3-Embedding-0.6B | 1.000 [1.000, 1.000] |" in dev_every
    assert "| Qwen3-Embedding-0.6B - BGE-M3 | +0.185 [+0.000, +0.369] |" in dev_every
    assert "| BGE-M3 - BM25, title + brand + color + bullets | +0.369 [+0.369, +0.369] |" in dev_home
    # Query 3 has the word, query 4 does not.
    right, wrong = "1.000 [1.000, 1.000] | +0.369 [+0.369, +0.369]", "0.631 [0.631, 0.631] | +0.000 [+0.000, +0.000]"
    assert '| Method | With "without" (1) |' in without
    assert f"| BM25, title + brand + color + bullets | {wrong} | {right} |" in without
    assert f"| BGE-M3 | {right} | {wrong} |" in without


def test_german_table(tmp_path: Path) -> None:
    whole = report.build_tables(*make_inputs(tmp_path), tmp_path, tmp_path)
    text = whole.split("## German home and kitchen queries, `dev`")[1]
    assert "| `dev` | 2 | 1 | 1 | 1 | 0 |" in text
    right, wrong = "1.000 [1.000, 1.000]", "0.631 [0.631, 0.631]"
    assert f"| BGE-M3 | {wrong} | {right} | {right} |" in whole.split("### German: machine")[1].split("## Time and cost")[0]
    # German, translated back, English (bge_m3 is right for query 3), and the first minus the last.
    assert f"| BGE-M3 | {wrong} | {right} | {right} | -0.369 [-0.369, -0.369] |" in text
    assert "| BGE-M3: translated back - German | +0.369 [+0.369, +0.369] |" in text
    assert "| Not the same as the original after translating back | 1 | +0.000 [+0.000, +0.000] |" in text


def test_overlap_by_hand() -> None:
    judgments = pl.DataFrame(
        {
            "query_id": [1, 1, 1, 1, 1, 2],
            "product_id": ["a", "b", "c", "d", "x", "a"],
            "label": ["E", "E", "E", "E", "S", "E"],
        }
    )
    # Both find 1a. Only the first finds 1b, only the second finds 1c and 2a, neither finds 1d.
    first = pl.DataFrame({"query_id": [1, 1, 1], "product_id": ["a", "b", "x"], "score": [3.0, 2.0, 1.0]})
    second = pl.DataFrame({"query_id": [1, 1, 2], "product_id": ["c", "a", "a"], "score": [0.9, 0.8, 0.7]})
    counts = report.overlap_counts(first, second, judgments)
    assert counts == {"both": 1, "first": 1, "second": 2, "neither": 1}
    assert "| Only B | 2 | 40.0% |" in report.overlap_table(counts, "A", "B")
    assert report.union_recall(first, second, judgments).to_list() == [0.75, 1.0]


def test_best_order_of_the_top_by_hand() -> None:
    judgments = pl.DataFrame({"query_id": [1, 1, 1], "product_id": ["a", "b", "c"], "label": ["E", "E", "S"]})
    candidates = pl.DataFrame({"query_id": [1, 1, 1], "product_id": ["x", "a", "b"], "score": [3.0, 2.0, 1.0]})
    assert report.best_reranked(candidates, judgments, depth=2).to_list() == [0.5]
    assert report.best_reranked(candidates, judgments, depth=3).to_list() == [1.0]


def test_a_missing_run_names_the_command(tmp_path: Path) -> None:
    inputs = make_inputs(tmp_path)
    metrics.rerank_run_path("bm25_full", "test", tmp_path).unlink()
    with pytest.raises(SystemExit, match="eval/rerank.py --method bm25_full --split test"):
        report.build_tables(*inputs, tmp_path, tmp_path)


def test_replacing_the_tables_keeps_the_handwritten_text() -> None:
    page = f"# Title\n\nBefore.\n\n{report.START}\nold\n{report.END}\n\nAfter.\n"
    once = report.replace_tables(page, "new")
    assert once == f"# Title\n\nBefore.\n\n{report.START}\n\nnew\n\n{report.END}\n\nAfter.\n"
    assert report.replace_tables(once, "new") == once
    with pytest.raises(ValueError, match="two lines once"):
        report.replace_tables("no markers", "new")
