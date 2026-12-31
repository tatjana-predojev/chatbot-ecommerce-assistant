"""Embed the products and all dev and test queries with one model, and store the vectors in `data/vectors/`.

Run with `uv run pipeline/embed.py --model bge_m3 --products graded`. Without `--yes` it only shows what is
missing and what it would cost. `--smoke` measures the speed of an open model on 2,000 products first; it uses
the GPU for a few minutes and saves no vectors.
"""

import argparse
import json
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl

from eval import german
from eval.metrics import SEED
from pipeline import costs
from search import embeddings, text

PART_SIZE = 10_000
SMOKE_PRODUCTS = 2_000
SMOKE_REPEATED = 100
OPENAI_BATCH = 1_000  # texts per request: at most 256,000 tokens, below the limit of 300,000
OPENAI_USD_PER_TOKEN = 0.02 / 1e6

# Takes texts and an instruction. Returns their vectors and a record of the seconds, cost and versions.
Embed = Callable[[list[str], str], tuple[np.ndarray, dict[str, object]]]


def load_products(data_dir: Path, which: str) -> pl.DataFrame:
    """The IDs and texts of the products graded in dev or test, or of all US products."""
    products = pl.scan_parquet(data_dir / "esci" / "products.parquet")
    if which == "graded":
        graded = pl.scan_parquet(data_dir / "esci" / "judgments.parquet").filter(pl.col("split") != "train")
        products = products.join(graded, on="product_id", how="semi")
    table = products.select("product_id", *text.COLUMNS).collect().sort("product_id")
    return pl.DataFrame({"id": table["product_id"], "text": text.product_texts(table)})


def load_queries(data_dir: Path) -> pl.DataFrame:
    judgments = pl.read_parquet(data_dir / "esci" / "judgments.parquet").filter(pl.col("split") != "train")
    queries = judgments.select("query_id", "query").unique().sort("query_id")
    return queries.select(id=pl.col("query_id").cast(pl.String), text="query")


def embed_german(name: str, data_dir: Path, runs_dir: Path, start: bool) -> None:
    """Embed the translated dev and test queries, each variant in its own folder."""
    queries = german.load_queries(data_dir)
    folder = data_dir / "vectors" / name
    tables = {
        folder / german.query_folder(variant): queries.select(id=pl.col("query_id").cast(pl.String), text=variant)
        for variant in german.VARIANTS
    }
    todo = pl.concat([missing_rows(table, path) for path, table in tables.items()])
    print(f"{name}: {todo.height:,} translated queries are missing")
    if todo.is_empty():
        return
    usd = estimate_usd(name, todo["text"], folder)
    if usd is None:
        raise SystemExit("run --smoke first, to know the cost")
    costs.check_budget("modal", costs.modal_spent(data_dir, runs_dir), usd)
    if not start:
        print("add --yes to start")
        return
    with modal_embedder(name) as embed:
        for path, table in tables.items():
            embed_missing(table, path, embed, embeddings.MODELS[name].query_instruction)


def missing_rows(table: pl.DataFrame, folder: Path) -> pl.DataFrame:
    """The rows without a stored vector, in the same order."""
    stored = pl.DataFrame({"id": embeddings.stored_ids(folder)}, schema={"id": pl.String})
    return table.join(stored, on="id", how="anti", maintain_order="left")


def embed_missing(
    table: pl.DataFrame, folder: Path, embed: Embed, instruction: str = "", part_size: int = PART_SIZE
) -> None:
    """Embed and save the missing rows part by part, and add a record of each part to `jobs.jsonl`."""
    todo = missing_rows(table, folder)
    for number, part in enumerate(todo.iter_slices(part_size), start=1):
        vectors, record = embed(part["text"].to_list(), instruction)
        embeddings.save_part(folder, part["id"].to_list(), vectors)
        record = {"date": datetime.now(UTC).isoformat(timespec="seconds"), "rows": part.height, **record}
        with (folder / "jobs.jsonl").open("a") as file:
            file.write(json.dumps(record) + "\n")
        print(f"{folder.name}: {min(number * part_size, todo.height):,} of {todo.height:,}", flush=True)


def openai_tokens(texts: Sequence[str]) -> list[list[int]]:
    """The tokens of each text, not cut."""
    import tiktoken

    return tiktoken.get_encoding("cl100k_base").encode_ordinary_batch(list(texts))


@contextmanager
def openai_embedder(name: str) -> Iterator[Embed]:
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    client = OpenAI(max_retries=10)  # waits and tries again when the rate limit is reached

    def embed(texts: list[str], instruction: str) -> tuple[np.ndarray, dict[str, object]]:
        start = time.monotonic()
        tokens = [ids[: text.MAX_LENGTH] for ids in openai_tokens([instruction + value for value in texts])]
        vectors, used = [], 0
        for first in range(0, len(tokens), OPENAI_BATCH):
            batch = tokens[first : first + OPENAI_BATCH]
            response = client.embeddings.create(model=embeddings.MODELS[name].repo, input=batch)
            vectors += [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
            used += response.usage.total_tokens
        return np.asarray(vectors, dtype=np.float32), {
            "tokens": used,
            "seconds": round(time.monotonic() - start, 1),
            "usd": used * OPENAI_USD_PER_TOKEN,
            "versions": {"openai": version("openai"), "tiktoken": version("tiktoken")},
        }

    yield embed


def modal_class(name: str):
    from gpu.embed import Embedder

    model = embeddings.MODELS[name]
    return Embedder(
        repo=model.repo, revision=model.revision, padding_side=model.padding_side, max_length=text.MAX_LENGTH
    )


@contextmanager
def modal_embedder(name: str) -> Iterator[Embed]:
    import modal

    from gpu import embed as gpu

    # The app, and with it the container, stops when this block ends, also after an error.
    with modal.enable_output(), gpu.app.run(name=f"shop-embed-{name}"):
        remote = modal_class(name)

        def embed(texts: list[str], instruction: str) -> tuple[np.ndarray, dict[str, object]]:
            result = remote.embed.remote(texts, instruction)
            seconds = result["gpu_seconds"]
            return result["vectors"], {
                "gpu": gpu.GPU,
                "gpu_seconds": round(seconds, 1),
                "usd": seconds * gpu.USD_PER_SECOND,
                "versions": {**gpu.VERSIONS, "modal": version("modal")},
            }

        yield embed


def min_cosine(first: np.ndarray, second: np.ndarray) -> float:
    """The lowest cosine similarity between the same rows of two arrays."""
    return float((embeddings.normalise(first) * embeddings.normalise(second)).sum(axis=1).min())


def text_size(texts: pl.Series, max_length: int = text.MAX_LENGTH) -> int:
    """A rough measure of the work: characters, with long texts counted up to about the maximum length."""
    return int(texts.str.len_chars().clip(upper_bound=4 * max_length).sum())


def smoke(name: str, data_dir: Path) -> dict[str, object]:
    """Measure an open model on random graded products and estimate the full jobs."""
    import modal

    from gpu import embed as gpu

    graded = load_products(data_dir, "graded")
    sample = graded.sample(SMOKE_PRODUCTS, seed=SEED, shuffle=True)
    with modal.enable_output(), gpu.app.run(name=f"shop-embed-{name}"):
        result = modal_class(name).smoke.remote(sample["text"].to_list(), SMOKE_REPEATED)

    tokens = np.asarray(result["tokens"])
    report: dict[str, object] = {
        "products": sample.height,
        "products_per_second": round(sample.height / result["encode_seconds"], 1),
        "mean_tokens": round(float(tokens.mean()), 1),
        "share_cut": round(float((tokens > text.MAX_LENGTH).mean()), 3),
        "longest_kept": result["longest_kept"],
        "last_token": result["last_token"],
        "padding_side": result["padding_side"],
        "min_cosine_two_batches": round(min_cosine(result["vectors"][:SMOKE_REPEATED], result["alone"]), 6),
        "gpu_seconds": round(result["gpu_seconds"], 1),
        "usd": round(result["gpu_seconds"] * gpu.USD_PER_SECOND, 4),
        "versions": gpu.VERSIONS,
        "seconds_per_character": result["encode_seconds"] / text_size(sample["text"]),
    }
    for which, table in (("graded", graded), ("all", load_products(data_dir, "all"))):
        seconds = report["seconds_per_character"] * text_size(table["text"])
        report[f"estimate_{which}"] = {
            "products": table.height,
            "minutes": round(seconds / 60, 1),
            "usd": round(seconds * gpu.USD_PER_SECOND, 2),
        }
    return report


def estimate_usd(name: str, texts: pl.Series, folder: Path) -> float | None:
    """The expected cost of embedding the texts, or None for an open model without a smoke test."""
    if name == "openai_small":
        lengths = np.array([len(ids) for ids in openai_tokens(texts.to_list())])
        kept = np.minimum(lengths, text.MAX_LENGTH)
        print(f"{kept.sum():,} tokens, {kept.mean():.0f} per text, {(lengths > text.MAX_LENGTH).mean():.1%} are cut")
        return float(kept.sum() * OPENAI_USD_PER_TOKEN)
    path = folder / "smoke.json"
    if not path.exists():
        return None
    from gpu.embed import USD_PER_SECOND

    return json.loads(path.read_text())["seconds_per_character"] * text_size(texts) * USD_PER_SECOND


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=list(embeddings.MODELS))
    parser.add_argument("--products", default="graded", choices=["graded", "all"])
    parser.add_argument("--german", action="store_true", help="embed only the queries of pipeline/german.py")
    parser.add_argument("--smoke", action="store_true", help="measure an open model on 2,000 products and stop")
    parser.add_argument("--yes", action="store_true", help="start the paid job")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"), help="to count the cost of the rerankers")
    args = parser.parse_args()
    folder: Path = args.data_dir / "vectors" / args.model
    is_openai = args.model == "openai_small"

    embeddings.check_settings(folder, embeddings.settings(args.model))
    if args.smoke:
        if is_openai:
            parser.error("--smoke is for the open models")
        path = folder / "smoke.json"
        if not path.exists():
            path.write_text(json.dumps(smoke(args.model, args.data_dir), indent=2))
        print(path.read_text())
        return

    if args.german:
        if args.model != embeddings.BEST_OPEN:
            parser.error(f"--german is for {embeddings.BEST_OPEN}, the model used for search")
        embed_german(args.model, args.data_dir, args.runs_dir, args.yes)
        return

    products, queries = load_products(args.data_dir, args.products), load_queries(args.data_dir)
    new_products = missing_rows(products, folder / "products")
    new_queries = missing_rows(queries, folder / "queries")
    print(
        f"{args.model}: {new_products.height:,} of {products.height:,} products and "
        f"{new_queries.height:,} of {queries.height:,} queries are missing"
    )
    if new_products.is_empty() and new_queries.is_empty():
        return

    usd = estimate_usd(args.model, pl.concat([new_products["text"], new_queries["text"]]), folder)
    if usd is None:
        raise SystemExit("run --smoke first, to know the cost")
    if is_openai:
        costs.check_budget("openai", costs.openai_spent(args.data_dir), usd)
    else:
        costs.check_budget("modal", costs.modal_spent(args.data_dir, args.runs_dir), usd)
    if not args.yes:
        print("add --yes to start")
        return

    instruction = embeddings.MODELS[args.model].query_instruction
    with (openai_embedder if is_openai else modal_embedder)(args.model) as embed:
        embed_missing(queries, folder / "queries", embed, instruction)
        embed_missing(products, folder / "products", embed)
    print(f"spent on this model: ${costs.spent(folder):.2f}")


if __name__ == "__main__":
    main()
