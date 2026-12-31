"""Measure the parts of a search before the reranker: embedding or translating a query, and searching in Qdrant.

Run with `uv run eval/latency_query.py --part qdrant` (needs Qdrant), `--part l4 --yes` and `--part openai --yes`
(paid, a few cents together), or `uv run --group cpu eval/latency_query.py --part cpu`, which downloads BGE-M3
(2.3 GB). Each part handles one query at a time, after a warm-up. The times on the L4 and in Qdrant do not include
the network. Those of OpenAI do. Existing numbers are read, not measured again.
"""

import argparse
import json
import time
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import polars as pl

from eval import german, hybrid, metrics
from eval.latency import summary
from eval.qdrant import timed
from pipeline.index import ALL_PRODUCTS
from pipeline.rerank import load_judgments
from search import embeddings, text

QUERIES = 50
WARM_UP = 5
OPEN_MODELS = ("bge_m3", "qwen3_emb")


def embedding_path(model: str, device: str, data_dir: Path) -> Path:
    return data_dir / "vectors" / model / f"latency_{device}.json"


def translation_path(data_dir: Path) -> Path:
    return data_dir / "german" / "latency_openai.json"


def qdrant_path(runs_dir: Path) -> Path:
    return runs_dir / "latency_qdrant.json"


def sample(table: pl.DataFrame, column: str) -> list[str]:
    """Random dev queries. The first ones are the warm-up and are not measured."""
    queries = table.select("query_id", column).unique().sort("query_id")
    return queries.sample(WARM_UP + QUERIES, seed=metrics.SEED, shuffle=True)[column].to_list()


def time_calls(call: Callable[[str], object], queries: list[str]) -> list[float]:
    """Milliseconds per query, without the warm-up."""
    times = []
    for query in queries:
        start = time.perf_counter()
        call(query)
        times.append(1000 * (time.perf_counter() - start))
    return times[WARM_UP:]


def measure_l4(model: str, queries: list[str]) -> dict[str, object]:
    import modal

    from gpu import embed as gpu
    from pipeline.embed import modal_class

    with modal.enable_output(), gpu.app.run(name=f"shop-embed-{model}"):
        result = modal_class(model).latency.remote(queries, embeddings.MODELS[model].query_instruction)
    seconds = result["gpu_seconds"]
    return {**summary(result["times"][WARM_UP:]), "gpu_seconds": round(seconds, 1), "usd": seconds * gpu.USD_PER_SECOND}


def measure_cpu(model: str, queries: list[str]) -> dict[str, object]:
    import torch
    from sentence_transformers import SentenceTransformer

    chosen = embeddings.MODELS[model]
    loaded = SentenceTransformer(chosen.repo, revision=chosen.revision, device="cpu")
    loaded.max_seq_length = text.MAX_LENGTH
    return {**summary(time_calls(lambda query: loaded.encode([query]), queries)), "threads": torch.get_num_threads()}


def measure_openai_embedding(queries: list[str]) -> dict[str, object]:
    from pipeline.embed import openai_embedder

    usd = 0.0
    with openai_embedder("openai_small") as embed:

        def call(query: str) -> None:
            nonlocal usd
            usd += embed([query], "")[1]["usd"]

        times = time_calls(call, queries)
    return {**summary(times), "usd": usd, "usd_per_search": usd / len(queries), "versions": {"openai": version("openai")}}


def measure_translation(queries: list[str]) -> dict[str, object]:
    from pipeline import german as translation

    ask, usd = translation.openai_ask(), 0.0

    def call(query: str) -> None:
        nonlocal usd
        _, tokens_in, tokens_out = ask("english", query)
        usd += tokens_in * translation.USD_PER_TOKEN["input"] + tokens_out * translation.USD_PER_TOKEN["output"]

    times = time_calls(call, queries)
    return {**summary(times), "usd": usd, "usd_per_search": usd / len(queries), "model": translation.MODEL}


def measure_qdrant(data_dir: Path) -> dict[str, object]:
    """The time for the best 100 products of all US products, with every dev query."""
    from search import qdrant, sparse

    queries = load_judgments(data_dir).select("query_id", "query").unique().sort("query_id")
    folder = data_dir / "vectors" / hybrid.DENSE / "queries"
    dense = embeddings.normalise(embeddings.load(folder, [str(q) for q in queries["query_id"]])).tolist()
    vocabulary = sparse.load_vocabulary(data_dir)
    words = [sparse.query_vector(query, vocabulary) for query in queries["query"]]
    client, depth = qdrant.connect(), hybrid.DEPTH
    return {
        "queries": len(words),
        "products": depth,
        "bm25_full": timed(lambda row: qdrant.sparse_search(client, ALL_PRODUCTS, words[row], depth), len(words))[1],
        "bge_m3": timed(lambda row: qdrant.dense_search(client, ALL_PRODUCTS, dense[row], depth), len(words))[1],
        "hybrid": timed(
            lambda row: qdrant.hybrid_search(client, ALL_PRODUCTS, dense[row], words[row], depth), len(words)
        )[1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", required=True, choices=["qdrant", "l4", "cpu", "openai"])
    parser.add_argument("--yes", action="store_true", help="start a paid measurement")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    english = sample(load_judgments(args.data_dir), "query")
    jobs: dict[Path, Callable[[], dict[str, object]]]
    if args.part == "qdrant":
        jobs = {qdrant_path(args.runs_dir): lambda: measure_qdrant(args.data_dir)}
    elif args.part == "cpu":
        jobs = {embedding_path(hybrid.DENSE, "cpu", args.data_dir): lambda: measure_cpu(hybrid.DENSE, english)}
    elif args.part == "l4":
        jobs = {
            embedding_path(model, "l4", args.data_dir): lambda model=model: measure_l4(model, english)
            for model in OPEN_MODELS
        }
    else:
        translated = sample(german.load_queries(args.data_dir).filter(pl.col("split") == "dev"), "german")
        jobs = {
            embedding_path("openai_small", "openai", args.data_dir): lambda: measure_openai_embedding(english),
            translation_path(args.data_dir): lambda: measure_translation(translated),
        }
    for path, measure in jobs.items():
        if not path.exists():
            if args.part in ("l4", "openai") and not args.yes:
                raise SystemExit("this costs a few cents. Add --yes to start")
            path.write_text(json.dumps(measure(), indent=2))
        print(path, path.read_text())


if __name__ == "__main__":
    main()
