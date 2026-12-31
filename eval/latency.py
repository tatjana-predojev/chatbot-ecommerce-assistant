"""Measure how long a reranker needs for the 50 best products of one query.

Run with `uv run eval/latency.py --model bge_rerank --device l4 --yes` (paid, about a cent) or with
`uv run --group cpu eval/latency.py --model bge_rerank --device cpu`, which downloads the model. The numbers go to
`runs/rerankers/<model>/`. Existing ones are read, not measured again. Network time is not included.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from eval import metrics
from pipeline import rerank
from search import rerankers, text

# The CPU needs 40 to 90 seconds per query, so 50 queries with both models would take almost two hours.
QUERIES = {"l4": 50, "cpu": 10}
WARM_UP = {"l4": 5, "cpu": 1}
# The tuned model has the same size as bge_rerank, so it needs the same time.
MODELS = [name for name in rerankers.RERANKERS if name != "bge_rerank_ft"]


def result_path(name: str, device: str, runs_dir: Path) -> Path:
    return rerankers.folder(name, runs_dir) / f"latency_{device}.json"


def sample_queries(data_dir: Path, runs_dir: Path, count: int) -> list[list[tuple[str, str]]]:
    """The query and the texts of its 50 best products in hybrid search, for random dev queries."""
    judgments = rerank.load_judgments(data_dir)
    chosen = judgments.select("query_id").unique().sort("query_id").sample(count, seed=metrics.SEED, shuffle=True)
    pairs = rerank.search_top(runs_dir).join(chosen, on="query_id", how="semi", maintain_order="left")
    table = rerank.add_texts(pairs, judgments, data_dir)
    return [rerank.as_pairs(group) for _, group in table.group_by("query_id", maintain_order=True)]


def summary(times: list[float]) -> dict[str, float]:
    median, high = np.percentile(times, [50, 95])
    return {"queries": len(times), "median_ms": round(float(median), 1), "p95_ms": round(float(high), 1)}


def measure_cpu(name: str, queries: list[list[tuple[str, str]]]) -> dict[str, object]:
    import torch

    from gpu import rerank as gpu

    model = rerankers.RERANKERS[name]
    loaded = gpu.load_model(*model, "cpu")
    times = gpu.time_queries(loaded, queries, WARM_UP["cpu"], text.MAX_LENGTH, model.instruction)
    return {**summary(times), "threads": torch.get_num_threads(), "versions": gpu.VERSIONS}


def measure_gpu(name: str, queries: list[list[tuple[str, str]]]) -> dict[str, object]:
    with rerank.modal_reranker(name) as remote:
        result = remote.latency.remote(queries, WARM_UP["l4"])
    return {**summary(result["times"]), **rerank.cost_record(result["gpu_seconds"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--device", required=True, choices=list(WARM_UP))
    parser.add_argument("--queries", type=int, help="on the CPU: another number than 10")
    parser.add_argument("--yes", action="store_true", help="start the paid measurement on the L4")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    path = result_path(args.model, args.device, args.runs_dir)
    if path.exists():
        print(path.read_text())
        return
    if args.device == "l4" and not args.yes:
        raise SystemExit("this uses the GPU for about a minute. Add --yes to start")
    if args.device == "l4" and args.queries:
        parser.error("--queries is for the CPU")
    queries = sample_queries(args.data_dir, args.runs_dir, args.queries or QUERIES[args.device])
    result = (measure_cpu if args.device == "cpu" else measure_gpu)(args.model, queries)
    path.write_text(json.dumps(result, indent=2))
    print(path.read_text())


if __name__ == "__main__":
    main()
