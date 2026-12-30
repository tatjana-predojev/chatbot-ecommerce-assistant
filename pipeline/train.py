"""Fine-tune bge-reranker-v2-m3 on the ESCI train queries, on Modal, as `bge_rerank_ft`.

Run with `uv run pipeline/train.py --smoke` first: it trains 200 steps, checks that a job can continue, and
measures the time and cost. Without `--yes` the script only shows the estimate. With `--yes` it trains, or
continues an interrupted job, and writes `results/reranker_training.json`. The job keeps running if this script is
stopped. Run it again to continue or to collect the result. `--clean` deletes the training pairs and checkpoints.
"""

import argparse
import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from eval import metrics
from pipeline import costs
from pipeline.rerank import add_texts
from search import rerankers, text

BASE = "bge_rerank"
TUNED = "bge_rerank_ft"
HELD_OUT = 0.05  # share of the train queries that choose the checkpoint
SMOKE_STEPS = 200
VOLUME = "shop-training"


def split_queries(judgments: pl.DataFrame, share: float = HELD_OUT) -> pl.DataFrame:
    """The train judgments with a column `held_out`, which is the same for all products of a query.

    The rows are shuffled, so that their order says nothing about the grades.
    """
    train = judgments.filter(pl.col("split") == "train")
    query_ids = train["query_id"].unique().sort()
    held = query_ids.sample(fraction=share, seed=metrics.SEED, shuffle=True)
    return (
        train.with_columns(held_out=pl.col("query_id").is_in(held.implode()))
        .sort("query_id", "product_id")
        .sample(fraction=1, seed=metrics.SEED, shuffle=True)
    )


def training_pairs(data_dir: Path) -> pl.DataFrame:
    judgments = split_queries(pl.read_parquet(data_dir / "esci" / "judgments.parquet"))
    pairs = add_texts(judgments.select(*rerankers.KEY, "gain", "held_out"), judgments, data_dir)
    return pairs.select("query_id", "query", "text", "gain", "held_out")


def upload(pairs: pl.DataFrame) -> None:
    """Put the pairs on the Volume, if they are not there."""
    import modal

    from gpu.train import PAIRS_FILE

    volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
    if any(entry.path == PAIRS_FILE for entry in volume.listdir("/")):
        return
    with TemporaryDirectory() as folder:
        path = Path(folder) / PAIRS_FILE
        pairs.write_parquet(path)
        print(f"uploading {pairs.height:,} pairs, {path.stat().st_size / 1e6:.0f} MB", flush=True)
        with volume.batch_upload() as batch:
            batch.put_file(path, f"/{PAIRS_FILE}")


@contextmanager
def modal_training(name: str) -> Iterator[object]:
    """The remote function. A detached app keeps running if this script loses its connection."""
    import modal

    from gpu import train as gpu

    with modal.enable_output(), gpu.app.run(name=name, detach=True):
        yield gpu.fine_tune


def run_job(smoke_steps: int) -> dict[str, object]:
    from gpu import train as gpu

    base = rerankers.RERANKERS[BASE]
    with modal_training("shop-train-smoke" if smoke_steps else "shop-train") as fine_tune:
        result = fine_tune.remote(base.repo, base.revision, text.MAX_LENGTH, TUNED, smoke_steps)
    return {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        **result,
        "gpu": gpu.GPU,
        "usd": result["gpu_seconds"] * usd_per_second(),
        "versions": {**gpu.VERSIONS, "modal": version("modal")},
    }


def usd_per_second() -> float:
    from gpu.rerank import USD_PER_SECOND

    return USD_PER_SECOND


def estimate_seconds(smoke: dict, epochs: int, checks_per_epoch: int) -> float:
    """The GPU time of the full run: all steps, the checks with saving, and the time for loading."""
    steps = epochs * smoke["steps_per_epoch"] * smoke["step_seconds"]
    checks = (epochs * checks_per_epoch + 1) * smoke["check_seconds"]
    return steps + checks + smoke["other_seconds"]


def other_seconds(result: dict, steps: int, checks: int) -> float:
    """What the smoke test spent on loading, preparing the pairs and saving."""
    return max(result["gpu_seconds"] - steps * result["step_seconds"] - checks * result["check_seconds"], 0)


def summary(result: dict, pairs: dict[str, int], settings: dict, usd_smoke: float) -> dict[str, object]:
    """What goes to `results/`: settings and numbers, no Amazon text."""
    base = rerankers.RERANKERS[BASE]
    return {
        "name": TUNED,
        "base_model": base.repo,
        "revision": base.revision,
        "max_length": text.MAX_LENGTH,
        "labels": "gains: Exact 1.0, Substitute 0.1, Complement 0.01, Irrelevant 0.0",
        "pairs": pairs,
        "settings": settings,
        "held_out_ndcg_before": round(result["ndcg_before"], 4),
        "held_out_ndcg_best": round(result["best_ndcg"], 4),
        "best_step": result["best_step"],
        "last_step": result["last_step"],
        "steps_per_epoch": result["steps_per_epoch"],
        "checks": [{"step": row["step"], "ndcg": round(row["ndcg"], 4)} for row in result["checks"]],
        "loss": [{"step": row["step"], "loss": round(row["loss"], 4)} for row in result["loss"]],
        "pairs_per_second": round(settings["batch_size"] / result["step_seconds"], 1),
        "gpu": result["gpu"],
        "gpu_minutes": round(result["gpu_seconds"] / 60, 1),
        "usd": round(result["usd"], 2),
        "usd_smoke_test": round(usd_smoke, 2),
        "versions": result["versions"],
        "date": result["date"],
    }


def count_pairs(judgments: pl.DataFrame) -> dict[str, int]:
    train = split_queries(judgments)
    held = train.filter(pl.col("held_out"))
    fit = train.filter(~pl.col("held_out"))
    return {
        "train": fit.height,
        "train_queries": fit["query_id"].n_unique(),
        "held_out": held.height,
        "held_out_queries": held["query_id"].n_unique(),
    }


def clean() -> None:
    import modal

    modal.Volume.objects.delete(VOLUME, allow_missing=True)
    print(f"deleted the Volume {VOLUME}. The trained model is on shop-models.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="train 200 steps to measure the speed, and stop")
    parser.add_argument("--yes", action="store_true", help="start or continue the paid training run")
    parser.add_argument("--clean", action="store_true", help="delete the training pairs and checkpoints on Modal")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    from gpu.train import SETTINGS

    folder: Path = args.runs_dir / "training"
    smoke_path, result_path = folder / "smoke.json", folder / "training.json"
    if args.clean:
        if not result_path.exists():
            raise SystemExit("there is no finished training run, so the checkpoints are still needed")
        clean()
        return

    if args.smoke:
        if not smoke_path.exists():
            upload(training_pairs(args.data_dir))
            result = run_job(SMOKE_STEPS)
            # Two parts of 100 steps, each with a check at its end, and one check before the first.
            result["other_seconds"] = other_seconds(result, SMOKE_STEPS, checks=3)
            folder.mkdir(parents=True, exist_ok=True)
            smoke_path.write_text(json.dumps(result, indent=2))
        print(smoke_path.read_text())

    if not result_path.exists():
        if not smoke_path.exists():
            raise SystemExit("run --smoke first, to know the cost")
        smoke = json.loads(smoke_path.read_text())
        seconds = estimate_seconds(smoke, SETTINGS["epochs"], SETTINGS["checks_per_epoch"])
        print(
            f"{SETTINGS['batch_size'] / smoke['step_seconds']:.0f} pairs per second, at most {seconds / 60:.0f} minutes"
        )
        costs.check_budget("modal", costs.modal_spent(args.data_dir, args.runs_dir), seconds * usd_per_second())
        if args.smoke or not args.yes:
            print("add --yes to start the training run")
            return
        upload(training_pairs(args.data_dir))
        result_path.write_text(json.dumps(run_job(0), indent=2))

    result = json.loads(result_path.read_text())
    pairs = count_pairs(pl.read_parquet(args.data_dir / "esci" / "judgments.parquet"))
    usd_smoke = json.loads(smoke_path.read_text())["usd"]
    path = args.results_dir / "reranker_training.json"
    path.write_text(json.dumps(summary(result, pairs, SETTINGS, usd_smoke), indent=2) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
