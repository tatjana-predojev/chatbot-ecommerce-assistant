"""Write the tables of `results/search.md` from the cached runs.

Run with `uv run eval/report.py`. It never scores anything. Only the text between the two markers is replaced,
so the rest of the page can be written by hand.
"""

import argparse
from collections.abc import Iterable
from pathlib import Path

import polars as pl

from eval import metrics
from eval.rerank import filter_segment

# Method -> name in the tables. New methods are added here.
RERANK_METHODS = {
    "random": "Random order",
    "bm25_title": "BM25, title only",
    "bm25_full": "BM25, title + brand + color + bullets",
}
DEV_METHODS = {
    "random": RERANK_METHODS["random"],
    "bm25_full": RERANK_METHODS["bm25_full"],
    "bge_m3": "BGE-M3",
    "qwen3_emb": "Qwen3-Embedding-0.6B",
    "openai_small": "OpenAI text-embedding-3-small",
}
# The paired differences shown on dev: first method minus second method.
DEV_PAIRS = [
    ("bge_m3", "bm25_full"),
    ("qwen3_emb", "bm25_full"),
    ("openai_small", "bm25_full"),
    ("qwen3_emb", "bge_m3"),
    ("openai_small", "bge_m3"),
    ("openai_small", "qwen3_emb"),
]
RETRIEVAL_METHODS = {name: RERANK_METHODS[name] for name in ("bm25_title", "bm25_full")}
BASELINE = "bm25_title"
CHOSEN = "bm25_full"  # the BM25 input chosen on dev, used to compare groups of queries
RERANK_METRICS = {"ndcg": "nDCG", "ndcg@10": "nDCG@10", "mrr": "MRR"}
RECALL_METRICS = {"recall@10": "Recall@10", "recall@100": "Recall@100"}
SEGMENTS = {"home_kitchen": "Home and kitchen", "other": "Other categories"}

START = "<!-- tables: written by eval/report.py, do not edit -->"
END = "<!-- end of tables -->"


def load_run(path: Path, command: str) -> pl.DataFrame:
    if not path.exists():
        raise SystemExit(f"{path} does not exist. Create it with `uv run {command}`.")
    return metrics.read_run(path)


def cell(interval: metrics.Interval, signed: bool = False) -> str:
    sign = "+" if signed else ""
    return f"{interval.mean:{sign}.3f} [{interval.low:{sign}.3f}, {interval.high:{sign}.3f}]"


def table(header: Iterable[object], rows: Iterable[Iterable[object]]) -> str:
    head = [str(name) for name in header]
    lines = [head, ["---"] * len(head), *([str(value) for value in row] for row in rows)]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def score_table(results: dict[str, pl.DataFrame], names: dict[str, str], columns: dict[str, str]) -> str:
    rows = [[names[m], *(cell(metrics.bootstrap(r[c])) for c in columns)] for m, r in results.items()]
    return table(["Method", *columns.values()], rows)


def difference_table(results: dict[str, pl.DataFrame]) -> str:
    rows = [
        [RERANK_METHODS[m], *(cell(metrics.paired_bootstrap(r, results[BASELINE], c), True) for c in RERANK_METRICS)]
        for m, r in results.items()
        if m != BASELINE
    ]
    return table([f"Difference from {RERANK_METHODS[BASELINE]}", *RERANK_METRICS.values()], rows)


def pair_table(results: dict[str, pl.DataFrame], pairs: Iterable[tuple[str, str]]) -> str:
    rows = [
        [
            f"{DEV_METHODS[a]} - {DEV_METHODS[b]}",
            *(cell(metrics.paired_bootstrap(results[a], results[b], c), True) for c in RERANK_METRICS),
        ]
        for a, b in pairs
    ]
    return table(["Difference", *RERANK_METRICS.values()], rows)


def without_table(results: dict[str, pl.DataFrame], judgments: pl.DataFrame) -> str:
    """nDCG@10 of each method, and its difference from a random order, with and without the word "without"."""
    groups = {method: split_without(result, judgments) for method, result in results.items()}
    rows = []
    for method, parts in groups.items():
        row = [DEV_METHODS[method]]
        for part, random in zip(parts, groups["random"], strict=True):
            row.append(cell(metrics.bootstrap(part["ndcg@10"])))
            row.append("" if method == "random" else cell(metrics.paired_bootstrap(part, random, "ndcg@10"), True))
        rows.append(row)
    with_word, others = (part.height for part in groups["random"])
    header = ["Method", f'With "without" ({with_word:,})', "Gain over random", f"All others ({others:,})", "Gain over random"]
    return table(header, rows)


def group_table(groups: dict[str, tuple[pl.DataFrame, pl.DataFrame]], method: str) -> str:
    """nDCG@10 of a method and of a random order, for each group of queries."""
    rows = []
    for name, (chosen, random) in groups.items():
        rows.append(
            [
                name,
                f"{chosen.height:,}",
                cell(metrics.bootstrap(random["ndcg@10"])),
                cell(metrics.bootstrap(chosen["ndcg@10"])),
                cell(metrics.paired_bootstrap(chosen, random, "ndcg@10"), True),
            ]
        )
    return table(["Queries", "Number", RERANK_METHODS["random"], RERANK_METHODS[method], "Difference"], rows)


def load_rerank(method: str, split: str, judgments: pl.DataFrame, runs_dir: Path) -> pl.DataFrame:
    command = f"eval/rerank.py --method {method} --split {split}"
    return metrics.rerank_metrics(load_run(metrics.rerank_run_path(method, split, runs_dir), command), judgments)


def split_without(result: pl.DataFrame, judgments: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The results of the queries that contain the word "without", and of all others."""
    has_word = pl.col("query").str.to_lowercase().str.contains(r"\bwithout\b")
    without = judgments.filter(has_word)
    return result.join(without, on="query_id", how="semi"), result.join(without, on="query_id", how="anti")


def build_tables(judgments: pl.DataFrame, segments: pl.DataFrame, runs_dir: Path) -> str:
    test = judgments.filter(pl.col("split") == "test")
    dev = judgments.filter(pl.col("split") == "dev")
    results = {method: load_rerank(method, "test", test, runs_dir) for method in RERANK_METHODS}
    home = {method: filter_segment(result, segments, "home_kitchen") for method, result in results.items()}
    by_segment = {
        name: (filter_segment(results[CHOSEN], segments, s), filter_segment(results["random"], segments, s))
        for s, name in SEGMENTS.items()
    }
    dev_results = {method: load_rerank(method, "dev", dev, runs_dir) for method in DEV_METHODS}
    dev_home = {method: filter_segment(result, segments, "home_kitchen") for method, result in dev_results.items()}
    recall = {
        method: metrics.retrieval_metrics(
            load_run(metrics.retrieval_run_path(method, "dev", runs_dir), f"eval/retrieve.py --method {method}"), dev
        )
        for method in RETRIEVAL_METHODS
    }
    perfect = metrics.retrieval_metrics(dev.select("query_id", "product_id", score="gain"), dev)
    highest = ["Highest possible", *(f"{perfect[c].mean():.3f}" for c in RECALL_METRICS)]

    return f"""## Ranking the graded products, `test`

Each method sorts the up to 40 graded products of a query. The brackets are 95% bootstrap intervals over the
queries. A difference is clear if its interval does not include 0.

### All {results[BASELINE].height:,} test queries

{score_table(results, RERANK_METHODS, RERANK_METRICS)}

{difference_table(results)}

### The {home[BASELINE].height:,} home and kitchen test queries

{score_table(home, RERANK_METHODS, RERANK_METRICS)}

{difference_table(home)}

### Home and kitchen against other categories, nDCG@10

A random order shows how many good products the lists already hold, so compare the last column. Queries whose
category is unknown are left out.

{group_table(by_segment, CHOSEN)}

## Ranking the graded products, `dev`

These numbers are used to choose between methods. The final numbers are those on `test`.

### All {dev_results["random"].height:,} dev queries

{score_table(dev_results, DEV_METHODS, RERANK_METRICS)}

{pair_table(dev_results, DEV_PAIRS)}

### The {dev_home["random"].height:,} home and kitchen dev queries

{score_table(dev_home, DEV_METHODS, RERANK_METRICS)}

{pair_table(dev_home, DEV_PAIRS)}

### Queries with "without", nDCG@10

{without_table(dev_results, dev)}

## Searching all US products, `dev`

A rough guide only, and not comparable with the tables above. Most of the 1.2 million products have no grade
for the query and count as misses, even if they fit.

{score_table(recall, RETRIEVAL_METHODS, RECALL_METRICS)}
| {" | ".join(highest)} |"""


def replace_tables(page: str, tables: str) -> str:
    """Put the tables between the markers and keep everything else."""
    if page.count(START) != 1 or page.count(END) != 1 or page.index(START) > page.index(END):
        raise ValueError(f"the page needs these two lines once, in this order:\n{START}\n{END}")
    before, after = page.split(START)[0], page.split(END)[1]
    return f"{before}{START}\n\n{tables}\n\n{END}{after}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    judgments = pl.read_parquet(args.data_dir / "esci" / "judgments.parquet")
    segments = pl.read_parquet(args.data_dir / "esci" / "query_segment.parquet")
    path: Path = args.results_dir / "search.md"
    page = path.read_text() if path.exists() else f"# Search results\n\n{START}\n{END}\n"
    page = replace_tables(page, build_tables(judgments, segments, args.runs_dir))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
