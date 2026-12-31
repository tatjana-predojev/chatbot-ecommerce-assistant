"""Score pairs of a query and a product with a reranker on Modal, and store the scores in `runs/rerankers/`.

Run with `uv run pipeline/rerank.py --model bge_rerank --pairs graded`. `--pairs top50` takes the first 50 products
of hybrid search instead. Pairs that have a score are not scored again. Without `--yes` it only shows what is
missing and what it would cost. `--smoke` checks a model with invented pairs and measures its speed first; it uses
the GPU for a few minutes and saves no scores.
"""

import argparse
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl

from eval import german, hybrid, metrics
from pipeline import costs
from search import embeddings, rerankers, text

PART_SIZE = 5_000
SMOKE_PAIRS = 2_000
SMOKE_REPEATED = 100
TOP = 50
# Invented: a query, a product that matches it, and one that does not.
INVENTED = [
    ("stainless steel water bottle", "Insulated Steel Bottle 750 ml, keeps drinks cold", "Cotton Bath Towel, set of 4"),
    ("red desk lamp", "LED Table Lamp for Office, Red, dimmable", "Garden Hose 20 m with spray nozzle"),
    ("kids rain boots", "Toddler Rubber Boots, waterproof, size 8", "Wireless Computer Mouse, black"),
    ("coffee grinder", "Electric Burr Mill for Coffee Beans, 12 settings", "Yoga Mat, non-slip, 6 mm"),
    ("queen size bed sheets", "Microfiber Sheet Set, Queen, 4 pieces, grey", "Dog Collar with name tag"),
    ("usb c charging cable", "Type-C Fast Charge Cord 2 m, braided", "Ceramic Flower Pot with drainage hole"),
    ("non stick frying pan", "28 cm Skillet with non-stick coating", "Acoustic Guitar Strings, light"),
    ("vacuum cleaner bags", "Replacement Dust Bags for Vacuums, pack of 10", "Children's Puzzle, 100 pieces"),
    ("wall clock silent", "Quiet Non-Ticking Clock for the Wall, 30 cm", "Protein Powder, vanilla, 1 kg"),
    ("shower curtain hooks", "Metal Rings for Shower Curtain, set of 12", "Car Phone Holder, magnetic"),
]

# Takes pairs of a query and a product text. Returns their scores and a record of the seconds, cost and versions.
Score = Callable[[list[tuple[str, str]]], tuple[np.ndarray, dict[str, object]]]


def load_judgments(data_dir: Path, split: str = "dev") -> pl.DataFrame:
    return pl.read_parquet(data_dir / "esci" / "judgments.parquet").filter(pl.col("split") == split)


def search_top(runs_dir: Path, method: str = hybrid.METHOD, depth: int = TOP) -> pl.DataFrame:
    """The first products of a search in the whole catalogue, for each dev query."""
    path = metrics.retrieval_run_path(method, "dev", runs_dir)
    if not path.exists():
        raise SystemExit(f"{path} does not exist. Create it with `uv run eval/retrieve.py --method {method}`, or eval/german.py.")
    ranked = metrics.rank(metrics.read_run(path))
    return ranked.group_by("query_id", maintain_order=True).head(depth).select(rerankers.KEY)


def translated_pairs(judgments: pl.DataFrame, folder: Path) -> pl.DataFrame:
    """The graded products, and the best 50 of hybrid search and of BGE-M3 alone, each pair once."""
    parts = [judgments.select(rerankers.KEY), *(search_top(folder, method) for method in (hybrid.METHOD, hybrid.DENSE))]
    return pl.concat(parts).unique(maintain_order=True)


def add_texts(pairs: pl.DataFrame, judgments: pl.DataFrame, data_dir: Path) -> pl.DataFrame:
    """The pairs with the query and the product text."""
    products = (
        pl.scan_parquet(data_dir / "esci" / "products.parquet")
        .join(pairs.lazy(), on="product_id", how="semi")
        .select("product_id", *text.COLUMNS)
        .collect()
    )
    texts = pl.DataFrame({"product_id": products["product_id"], "text": text.product_texts(products)})
    queries = judgments.select("query_id", "query").unique()
    result = pairs.join(queries, on="query_id", how="left", maintain_order="left").join(
        texts, on="product_id", how="left", maintain_order="left"
    )
    if result["query"].null_count() or result["text"].null_count():
        raise ValueError("a pair has no query or no product")
    return result


def as_pairs(table: pl.DataFrame) -> list[tuple[str, str]]:
    return list(table.select("query", "text").iter_rows())


def score_missing(pairs: pl.DataFrame, path: Path, score: Score, part_size: int = PART_SIZE) -> None:
    """Score and save the missing pairs part by part, and add a record of each part to `jobs.jsonl`."""
    todo = rerankers.missing(pairs, path)
    for number, part in enumerate(todo.iter_slices(part_size), start=1):
        scores, record = score(as_pairs(part))
        rerankers.save_part(path, part.select(*rerankers.KEY, score=pl.Series(np.asarray(scores, dtype=np.float64))))
        record = {"date": datetime.now(UTC).isoformat(timespec="seconds"), "pairs": part.height, **record}
        with (path / "jobs.jsonl").open("a") as file:
            file.write(json.dumps(record) + "\n")
        print(f"{path.name}: {min(number * part_size, todo.height):,} of {todo.height:,}", flush=True)


@contextmanager
def modal_reranker(name: str) -> Iterator[object]:
    """The remote class. The app, and with it the container, stops when this block ends, also after an error."""
    import modal

    from gpu import rerank as gpu

    model = rerankers.RERANKERS[name]
    with modal.enable_output(), gpu.app.run(name=f"shop-rerank-{name}"):
        yield gpu.Reranker(**model._asdict(), max_length=text.MAX_LENGTH)


def cost_record(gpu_seconds: float) -> dict[str, object]:
    from gpu import rerank as gpu

    return {
        "gpu": gpu.GPU,
        "gpu_seconds": round(gpu_seconds, 1),
        "usd": gpu_seconds * gpu.USD_PER_SECOND,
        "versions": {**gpu.VERSIONS, "modal": version("modal")},
    }


def smoke(name: str, table: pl.DataFrame) -> dict[str, object]:
    """Check a model with invented pairs, and measure its speed on random pairs."""
    sample = table.sample(SMOKE_PAIRS, seed=metrics.SEED, shuffle=True)
    invented = [(query, product) for query, good, bad in INVENTED for product in (good, bad)]
    with modal_reranker(name) as remote:
        result = remote.smoke.remote(as_pairs(sample), SMOKE_REPEATED, invented)
    scores = np.asarray(result["invented"]).reshape(-1, 2)
    difference = np.abs(np.asarray(result["scores"][:SMOKE_REPEATED]) - np.asarray(result["alone"]))
    kept = ("share_cut", "longest_input", "short_input", "long_input_tokens", "long_input_end", "padding_side")
    return {
        "pairs_per_second": round(sample.height / result["predict_seconds"], 1),
        "invented_scores": scores.round(2).tolist(),
        "invented_right": int((scores[:, 0] > scores[:, 1]).sum()),
        "score_range": [round(float(f(result["scores"])), 2) for f in (np.min, np.max)],
        "largest_difference_alone": round(float(difference.max()), 4),
        **{key: result[key] for key in kept},
        **cost_record(result["gpu_seconds"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=list(rerankers.RERANKERS))
    parser.add_argument("--pairs", default="graded", choices=["graded", "top50"])
    parser.add_argument("--split", default="dev", choices=["dev", "test"], help="test: only for the final numbers")
    parser.add_argument("--queries", default="english", choices=["english", *german.VARIANTS])
    parser.add_argument("--smoke", action="store_true", help="check the model and measure its speed, and stop")
    parser.add_argument("--yes", action="store_true", help="start the paid job")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    path = rerankers.folder(args.model, args.runs_dir)
    embeddings.check_settings(path, rerankers.settings(args.model))
    if args.split == "test" and args.pairs == "top50":
        parser.error("searching all products is only evaluated on dev")
    judgments = load_judgments(args.data_dir, args.split)
    smoke_path = path / "smoke.json"

    if args.smoke:
        judgments = load_judgments(args.data_dir)
        if not smoke_path.exists():
            table = add_texts(judgments.select(rerankers.KEY), judgments, args.data_dir)
            smoke_path.write_text(json.dumps(smoke(args.model, table), indent=2))
        print(smoke_path.read_text())
        return

    pairs = judgments.select(rerankers.KEY) if args.pairs == "graded" else search_top(args.runs_dir)
    if args.queries != "english":
        folder = german.variant_dir(args.queries, args.runs_dir)
        judgments = german.load_judgments(args.queries, args.data_dir, args.split)
        path = rerankers.folder(args.model, folder)
        embeddings.check_settings(path, rerankers.settings(args.model))
        # On test only the graded products are scored.
        pairs = translated_pairs(judgments, folder) if args.split == "dev" else judgments.select(rerankers.KEY)
    todo = rerankers.missing(pairs, path)
    print(f"{args.model}: {todo.height:,} of {pairs.height:,} pairs are missing")
    if todo.is_empty():
        return
    if not smoke_path.exists():
        raise SystemExit("run --smoke first, to know the cost")
    from gpu.rerank import USD_PER_SECOND

    seconds = todo.height / json.loads(smoke_path.read_text())["pairs_per_second"]
    print(f"about {seconds / 60:.0f} minutes")
    costs.check_budget("modal", costs.modal_spent(args.data_dir, args.runs_dir), seconds * USD_PER_SECOND)
    if not args.yes:
        print("add --yes to start")
        return

    with modal_reranker(args.model) as remote:

        def score(batch: list[tuple[str, str]]) -> tuple[np.ndarray, dict[str, object]]:
            result = remote.score.remote(batch)
            return result["scores"], cost_record(result["gpu_seconds"])

        score_missing(add_texts(todo, judgments, args.data_dir), path, score)
    print(f"spent on this model: ${costs.spent(path):.2f}")


if __name__ == "__main__":
    main()
