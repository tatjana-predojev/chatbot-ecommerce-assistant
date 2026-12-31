"""Modal app `shop-train`: fine-tunes a reranker on pairs of a query and a product text on an L4.

It has no command of its own: `pipeline/train.py` starts it. The training pairs and checkpoints are on the Volume
`shop-training`, the finished model is on `shop-models`. `train` also runs on a CPU, which the checks use. Only this
folder is copied to the container, so it must not import from the other folders.
"""

import itertools
import json
import math
import random
import shutil
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import modal

from gpu.rerank import (
    CPU_CORES,
    GPU,
    MEMORY_GIB,
    MODEL_DIR,
    cut_products,
    models,
    predict,
    special_tokens,
)
from gpu.rerank import VERSIONS as RERANK_VERSIONS

WORK_DIR = "/training"
PAIRS_FILE = "pairs.parquet"
# This limits the cost of a job that hangs to about $4.80. The smoke test predicts up to 3.75 hours.
TIMEOUT = 16_200
VERSIONS = {**RERANK_VERSIONS, "accelerate": "1.16.0", "datasets": "5.2.0"}
SETTINGS = {
    "loss": "BinaryCrossEntropyLoss",
    "learning_rate": 2e-5,
    "warmup_share": 0.1,
    "weight_decay": 0.01,
    "batch_size": 32,
    "precision": "bf16",
    "epochs": 2,
    "checks_per_epoch": 4,
    "patience": 3,
    "seed": 0,
    "batches_sorted_together": 50,
}

app = modal.App("shop-train")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(*[f"{name}=={version}" for name, version in VERSIONS.items()])
    .env({"HF_HOME": MODEL_DIR})
)
work = modal.Volume.from_name("shop-training", create_if_missing=True)


def mean_ndcg(query_ids: Sequence[int], gains: Sequence[float], scores: Sequence[float]) -> float:
    """The mean nDCG over the queries, as in `eval/metrics.py`. Ties keep the order of the rows."""
    groups: dict[int, list[tuple[float, float]]] = {}
    for query_id, gain, score in zip(query_ids, gains, scores, strict=True):
        groups.setdefault(query_id, []).append((-float(score), gain))

    def dcg(values: list[float]) -> float:
        return sum(gain / math.log2(rank + 2) for rank, gain in enumerate(values))

    total = 0.0
    for rows in groups.values():
        best = dcg(sorted((gain for _, gain in rows), reverse=True))
        ranked = [gain for _, gain in sorted(rows, key=lambda row: row[0])]
        total += dcg(ranked) / best if best else 0.0
    return total / len(groups)


def length_batches(
    lengths: Sequence[int], batch_size: int, sorted_together: int, seed: int, epoch: int
) -> Iterator[list[int]]:
    """Batches of similar length in random order. Each row is in one batch, and an epoch has its own order."""
    rng = random.Random(f"{seed}-{epoch}")
    rows = list(range(len(lengths)))
    rng.shuffle(rows)
    size = batch_size * sorted_together
    batches = []
    for start in range(0, len(rows), size):
        chunk = sorted(rows[start : start + size], key=lambda row: lengths[row])
        batches += [chunk[first : first + batch_size] for first in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return iter(batches)


def train(
    model,
    rows: dict[str, list],
    out_dir: Path,
    max_length: int,
    settings: dict,
    stop_after: int | None = None,
    on_save=None,
) -> dict:
    """Train on the rows that are not held out, and keep the checkpoint with the best nDCG on the held-out ones.

    Continues from the last checkpoint in `out_dir`. `stop_after` ends the run after that many steps, without
    changing the schedule. At the end, `model` has the weights of the best checkpoint.
    """
    import torch
    from datasets import Dataset
    from sentence_transformers.base.evaluation import BaseEvaluator
    from sentence_transformers.base.sampler import DefaultBatchSampler
    from sentence_transformers.cross_encoder import CrossEncoderTrainer, CrossEncoderTrainingArguments
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss
    from transformers import EarlyStoppingCallback, TrainerCallback

    on_gpu = model.device.type == "cuda"
    held = [row for row, value in enumerate(rows["held_out"]) if value]
    fit = [row for row, value in enumerate(rows["held_out"]) if not value]
    pairs = list(zip(rows["query"], rows["text"], strict=True))
    held_pairs = [pairs[row] for row in held]
    fit_pairs = cut_products(model.tokenizer, [pairs[row] for row in fit], max_length - special_tokens(model, ""))
    lengths = [len(ids) for ids in model.tokenizer([text for _, text in fit_pairs])["input_ids"]]
    dataset = Dataset.from_dict(
        {
            "query": [query for query, _ in fit_pairs],
            "text": [text for _, text in fit_pairs],
            "label": [float(rows["gain"][row]) for row in fit],
        }
    )
    times: dict[str, list] = {"steps": [], "checks": []}

    class HeldOut(BaseEvaluator):
        def __call__(self, model, output_path=None, epoch=-1, steps=-1) -> dict[str, float]:
            start = time.monotonic()
            # The same half precision as in `gpu/rerank.py`.
            with torch.autocast(model.device.type, torch.float16, enabled=on_gpu):
                scores = predict(model, held_pairs, max_length, "")
            times["checks"].append(time.monotonic() - start)
            value = mean_ndcg([rows["query_id"][r] for r in held], [rows["gain"][r] for r in held], scores)
            print(f"step {steps}: held-out nDCG {value:.4f}", flush=True)
            return {"ndcg": value}

    class LengthSampler(DefaultBatchSampler):
        def __iter__(self) -> Iterator[list[int]]:
            together = settings["batches_sorted_together"]
            return length_batches(lengths, self.batch_size, together, settings["seed"], self.epoch)

        def __len__(self) -> int:
            return math.ceil(len(lengths) / self.batch_size)

    class Trainer(CrossEncoderTrainer):
        # Not given in the arguments, because these are saved with each checkpoint and a local class cannot be.
        def get_batch_sampler(self, dataset, **kwargs):
            return LengthSampler(dataset, **kwargs)

    class Watch(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step % 10 == 0:
                if on_gpu:
                    torch.cuda.synchronize()
                times["steps"].append((state.global_step, time.monotonic()))
            if state.global_step == stop_after:
                control.should_save = control.should_evaluate = control.should_training_stop = True

        def on_save(self, args, state, control, **kwargs):
            if on_save:
                on_save()

    steps_per_epoch = math.ceil(len(fit) / settings["batch_size"])
    every = math.ceil(steps_per_epoch / settings["checks_per_epoch"])  # rounded up, so that no short part is left over
    arguments = CrossEncoderTrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=settings["epochs"],
        per_device_train_batch_size=settings["batch_size"],
        learning_rate=settings["learning_rate"],
        warmup_steps=settings["warmup_share"],
        weight_decay=settings["weight_decay"],
        bf16=on_gpu,
        use_cpu=not on_gpu,
        eval_strategy="steps",
        eval_steps=every,
        save_strategy="steps",
        save_steps=every,
        save_total_limit=1,  # and the best one
        load_best_model_at_end=True,
        metric_for_best_model="ndcg",
        greater_is_better=True,
        restore_callback_states_from_checkpoint=True,
        logging_steps=max(every // 8, 1),
        seed=settings["seed"],
        report_to="none",
        disable_tqdm=True,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=dataset,
        loss=BinaryCrossEntropyLoss(model),
        evaluator=HeldOut(),
        callbacks=[EarlyStoppingCallback(settings["patience"]), Watch()],
    )
    before_path = out_dir / "before.json"
    if not before_path.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        before_path.write_text(json.dumps(trainer.evaluator(model, steps=0)))
    trainer.train(resume_from_checkpoint=any(out_dir.glob("checkpoint-*")))
    state = trainer.state
    return {
        "ndcg_before": json.loads(before_path.read_text())["ndcg"],
        "checks": [{"step": r["step"], "ndcg": r["eval_ndcg"]} for r in state.log_history if "eval_ndcg" in r],
        "loss": [{"step": r["step"], "loss": r["loss"]} for r in state.log_history if "loss" in r],
        "best_step": state.best_global_step,
        "best_ndcg": state.best_metric,
        "last_step": state.global_step,
        "steps_per_epoch": steps_per_epoch,
        "times": times,
    }


def step_seconds(steps: list[tuple[int, float]]) -> float:
    """The median time of a step, measured every ten steps, so that checks and saving do not count."""
    speeds = sorted((b[1] - a[1]) / (b[0] - a[0]) for a, b in itertools.pairwise(steps))
    return speeds[len(speeds) // 2]


@app.function(
    image=image,
    gpu=GPU,
    cpu=CPU_CORES,
    memory=MEMORY_GIB * 1024,
    volumes={MODEL_DIR: models, WORK_DIR: work},
    max_containers=1,
    timeout=TIMEOUT,
    scaledown_window=30,
)
def fine_tune(repo: str, revision: str, max_length: int, name: str, smoke_steps: int = 0) -> dict:
    """Train and save the best model as `/models/<name>`. A smoke test trains twice, to check that it can continue."""
    begin = time.monotonic()
    import pyarrow.parquet as pq
    import torch
    from sentence_transformers import CrossEncoder

    out_dir = Path(WORK_DIR) / ("smoke" if smoke_steps else "run")
    result_path = out_dir / "result.json"
    if result_path.exists() and not smoke_steps:
        return json.loads(result_path.read_text())
    if smoke_steps:
        shutil.rmtree(out_dir, ignore_errors=True)
    rows = pq.read_table(Path(WORK_DIR) / PAIRS_FILE).to_pydict()

    def run(stop_after: int | None) -> tuple[object, dict]:
        # Training needs the weights in full precision. `bf16` applies to the calculations.
        model = CrossEncoder(
            repo,
            revision=revision,
            device="cuda",
            model_kwargs={"dtype": torch.float32},
            processor_kwargs={"padding_side": "right"},
            activation_fn=torch.nn.Identity(),
        )
        models.commit()
        return model, train(model, rows, out_dir, max_length, SETTINGS, stop_after, work.commit)

    if smoke_steps:
        _, first = run(smoke_steps // 2)
        torch.cuda.empty_cache()
        _, result = run(smoke_steps)
        result["first_part"] = first
        shutil.rmtree(out_dir)
    else:
        model, result = run(None)
        model.half().save_pretrained(f"{MODEL_DIR}/{name}")
        models.commit()
    result["step_seconds"] = step_seconds(result["times"]["steps"])
    result["check_seconds"] = max(result["times"]["checks"])
    del result["times"]
    result["memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
    result["gpu_seconds"] = time.monotonic() - begin
    if not smoke_steps:
        result_path.write_text(json.dumps(result))
    work.commit()
    return result
