import random

import polars as pl
import pytest

from eval import metrics
from gpu import train as gpu
from pipeline import train as pipeline


def test_the_split_keeps_queries_whole_and_ignores_the_row_order() -> None:
    rows = [(q, f"p{n}", 1.0, "dev" if q >= 40 else "train") for q in range(50) for n in range(4)]
    judgments = pl.DataFrame(rows, schema=["query_id", "product_id", "gain", "split"], orient="row")
    split = pipeline.split_queries(judgments)
    assert split.height == 160 and split["query_id"].max() == 39
    held = split.group_by("query_id").agg(pl.col("held_out").n_unique().alias("kinds"), pl.col("held_out").first())
    assert held["kinds"].max() == 1 and held["held_out"].sum() == 2
    assert pipeline.split_queries(judgments.reverse()).equals(split)
    assert pipeline.count_pairs(judgments) == {"train": 152, "train_queries": 38, "held_out": 8, "held_out_queries": 2}


def test_held_out_ndcg_is_the_ndcg_of_the_evaluation() -> None:
    rng = random.Random(0)
    gains = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
    rows = [(q, f"p{n}", rng.choice("ESCI"), rng.random()) for q in range(30) for n in range(12)]
    table = pl.DataFrame(rows, schema=["query_id", "product_id", "label", "score"], orient="row")
    table = table.with_columns(gain=pl.col("label").replace_strict(gains))
    expected = metrics.rerank_metrics(table.select("query_id", "product_id", "score"), table.drop("score"))["ndcg"].mean()
    assert gpu.mean_ndcg(table["query_id"], table["gain"], table["score"]) == pytest.approx(expected)


def test_batches_have_similar_lengths_and_each_row_once() -> None:
    lengths = [random.Random(n).randint(1, 256) for n in range(1000)]
    first = list(gpu.length_batches(lengths, 32, 10, seed=0, epoch=0))
    assert sorted(row for batch in first for row in batch) == list(range(1000))
    assert len(first) == 32 and max(map(len, first)) == 32
    padded = sum(len(batch) * max(lengths[row] for row in batch) for batch in first)
    assert padded < 1.15 * sum(lengths)
    assert first == list(gpu.length_batches(lengths, 32, 10, seed=0, epoch=0))
    assert first != list(gpu.length_batches(lengths, 32, 10, seed=0, epoch=1))


def test_the_estimate_adds_steps_checks_and_the_rest() -> None:
    smoke = {"steps_per_epoch": 1000, "step_seconds": 0.5, "check_seconds": 60, "gpu_seconds": 400}
    smoke["other_seconds"] = pipeline.other_seconds(smoke, steps=200, checks=3)
    assert smoke["other_seconds"] == 120
    assert pipeline.estimate_seconds(smoke, epochs=2, checks_per_epoch=4) == 1000 + 540 + 120


def test_a_pause_does_not_change_the_step_time() -> None:
    assert gpu.step_seconds([(10, 0.0), (20, 5.0), (30, 65.0), (40, 70.0)]) == 0.5
