"""Write the tables of `results/search.md` from the cached runs.

Run with `uv run eval/report.py`. It never scores anything. Only the text between the two markers is replaced,
so the rest of the page can be written by hand.
"""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

import polars as pl

from eval import hybrid, latency, metrics, qdrant
from eval.rerank import filter_segment
from eval.retrieve import DEPTH, RERANK_DEPTH
from search import fusion, rerankers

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
    "hybrid": "Hybrid, BM25 + BGE-M3",
    "bge_rerank": "bge-reranker-v2-m3",
    "qwen3_rerank": "Qwen3-Reranker-0.6B",
    "bge_rerank_ft": "bge-reranker-v2-m3, fine-tuned",
}
# The paired differences shown on dev: first method minus second method.
DEV_PAIRS = [
    ("bge_m3", "bm25_full"),
    ("qwen3_emb", "bm25_full"),
    ("openai_small", "bm25_full"),
    ("qwen3_emb", "bge_m3"),
    ("openai_small", "bge_m3"),
    ("openai_small", "qwen3_emb"),
    ("hybrid", "bm25_full"),
    ("hybrid", "bge_m3"),
    ("bge_rerank", "bm25_full"),
    ("bge_rerank", "bge_m3"),
    ("qwen3_rerank", "bm25_full"),
    ("qwen3_rerank", "bge_m3"),
    ("qwen3_rerank", "bge_rerank"),
    ("bge_rerank_ft", "bge_m3"),
    ("bge_rerank_ft", "bge_rerank"),
]
RETRIEVAL_METHODS = {
    "bm25_title": RERANK_METHODS["bm25_title"],
    "bm25_full": RERANK_METHODS["bm25_full"],
    "bge_m3": DEV_METHODS["bge_m3"],
    "hybrid": DEV_METHODS["hybrid"],
    **{name: f"Hybrid, top {RERANK_DEPTH} sorted by {DEV_METHODS[name]}" for name in rerankers.RERANKERS},
}
RETRIEVAL_PAIRS = [
    ("bge_m3", "bm25_full"),
    ("hybrid", "bge_m3"),
    ("bge_rerank", "hybrid"),
    ("qwen3_rerank", "hybrid"),
    ("qwen3_rerank", "bge_rerank"),
    ("bge_rerank_ft", "bge_rerank"),
]
DEVICES = {"l4": "Nvidia L4", "cpu": "Laptop CPU"}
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


def pair_table(
    results: dict[str, pl.DataFrame], pairs: Iterable[tuple[str, str]], columns: dict[str, str] = RERANK_METRICS
) -> str:
    rows = [
        [
            f"{DEV_METHODS[a]} - {DEV_METHODS[b]}",
            *(cell(metrics.paired_bootstrap(results[a], results[b], c), True) for c in columns),
        ]
        for a, b in pairs
    ]
    return table(["Difference", *columns.values()], rows)


def latency_table(runs_dir: Path) -> str:
    rows = []
    for name in latency.MODELS:
        row = [DEV_METHODS[name]]
        for device in DEVICES:
            path = latency.result_path(name, device, runs_dir)
            if not path.exists():
                raise SystemExit(f"{path} does not exist. Create it with eval/latency.py --model {name} --device {device}.")
            result = json.loads(path.read_text())
            row += [f"{result[key] / 1000:.2f} s" for key in ("median_ms", "p95_ms")]
        rows.append(row)
    header = [f"{device}, {value}" for device in DEVICES.values() for value in ("median", "95th percentile")]
    return table(["Reranker", *header], rows)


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


def combination_table(judgments: pl.DataFrame, runs_dir: Path) -> str:
    """Every hybrid setting that was compared on dev, next to the two methods alone."""
    graded, found = hybrid.load_rerank("dev", runs_dir), hybrid.load_retrieval("dev", runs_dir)
    runs = {}
    for k, weight in hybrid.COMBINATIONS:
        name = f"Hybrid, k {k}, BGE-M3 weight {weight}"
        if (k, weight) == (fusion.K, fusion.EMBEDDING_WEIGHT):
            name += " (chosen)"
        runs[name] = (hybrid.fuse(*graded, k, weight), hybrid.fuse(*found, k, weight, DEPTH))
    for method, name in ((hybrid.KEYWORD, "BM25 alone"), (hybrid.DENSE, "BGE-M3 alone")):
        runs[name] = (
            metrics.read_run(metrics.rerank_run_path(method, "dev", runs_dir)),
            metrics.read_run(metrics.retrieval_run_path(method, "dev", runs_dir)),
        )
    rows = []
    for name, (rerank_run, retrieval_run) in runs.items():
        ranking = metrics.rerank_metrics(rerank_run, judgments)
        recall = metrics.retrieval_metrics(retrieval_run, judgments)
        values = [ranking["ndcg"], ranking["ndcg@10"], recall["recall@10"], recall["recall@100"]]
        rows.append([name, *(f"{value.mean():.3f}" for value in values)])
    return table(["Method", "nDCG", "nDCG@10", *RECALL_METRICS.values()], rows)


def qdrant_section(runs_dir: Path) -> str:
    path = qdrant.result_path(runs_dir)
    if not path.exists():
        raise SystemExit(f"{path} does not exist. Create it with `uv run eval/qdrant.py`.")
    result = json.loads(path.read_text())
    rows = [
        [
            f"{ef} (chosen)" if int(ef) == result["chosen_ef"] else ef,
            f"{row['found']:.1%}",
            f"{row['median_ms']:.1f} ms",
            f"{row['p95_ms']:.1f} ms",
        ]
        for ef, row in result["dense"].items()
    ]
    both = result["hybrid"]
    return f"""## Approximate search in Qdrant, `dev`

Qdrant does not compare a query with every product. It follows a graph, and `hnsw_ef` sets how many candidates it
keeps on the way. The table shows how many of the exact ten best products of BGE-M3 it finds among
{result["products"]:,} products, and the time per search on a laptop, one search at a time, without the embedding of
the query. The smallest value that finds at least {qdrant.MIN_FOUND:.0%} is chosen.

{table(["hnsw_ef", "Share of the exact top 10", "Median", "95th percentile"], rows)}

Hybrid search in Qdrant with this value has a Recall@10 of {both["recall@10"]:.3f} and a Recall@100 of
{both["recall@100"]:.3f}, with a median of {both["median_ms"]:.1f} ms and a 95th percentile of {both["p95_ms"]:.1f} ms
for 100 products."""


def overlap_counts(first: pl.DataFrame, second: pl.DataFrame, judgments: pl.DataFrame) -> dict[str, int]:
    """How many Exact products are in the results of both runs, of only one of them, or of neither."""
    key = ["query_id", "product_id"]
    exact = judgments.filter(pl.col("label") == "E").select(key)
    in_first, in_second = exact.join(first, on=key, how="semi"), exact.join(second, on=key, how="semi")
    both = in_first.join(in_second, on=key, how="semi").height
    counts = {"both": both, "first": in_first.height - both, "second": in_second.height - both}
    return {**counts, "neither": exact.height - sum(counts.values())}


def overlap_table(counts: dict[str, int], first: str, second: str) -> str:
    names = {"both": "Both", "first": f"Only {first}", "second": f"Only {second}", "neither": "Neither"}
    total = sum(counts.values())
    rows = [[name, f"{counts[key]:,}", f"{counts[key] / total:.1%}"] for key, name in names.items()]
    return table(["Found in the top 100 by", "Exact products", "Share"], rows)


def union_recall(first: pl.DataFrame, second: pl.DataFrame, judgments: pl.DataFrame) -> pl.Series:
    """Recall per query of the products that at least one of the two runs found."""
    found = pl.concat([first, second]).select("query_id", "product_id").unique().with_columns(score=pl.lit(1.0))
    return metrics.retrieval_metrics(found, judgments, ks=(2 * DEPTH,))[f"recall@{2 * DEPTH}"]


def best_reranked(candidates: pl.DataFrame, judgments: pl.DataFrame, depth: int = RERANK_DEPTH) -> pl.Series:
    """Recall@10 per query if the first `depth` candidates were sorted perfectly."""
    top = metrics.rank(candidates).group_by("query_id", maintain_order=True).head(depth)
    exact = judgments.filter(pl.col("label") == "E")
    found = top.join(exact, on=rerankers.KEY, how="semi")
    return metrics.retrieval_metrics(found, judgments, ks=(10,))["recall@10"]


def grade_table(found: dict[str, pl.DataFrame], judgments: pl.DataFrame, k: int = 10) -> str:
    """Which grades the first k results have, on average over all results, and how many have no grade."""
    grades = {"E": "Exact", "S": "Substitute", "C": "Complement", "I": "Irrelevant"}
    rows = []
    for method, run in found.items():
        top = metrics.rank(run).group_by("query_id", maintain_order=True).head(k)
        labels = top.join(judgments.select(*rerankers.KEY, "label"), on=rerankers.KEY, how="left")["label"]
        shares = [(labels == grade).sum() / top.height for grade in grades]
        rows.append([RETRIEVAL_METHODS[method], *(f"{share:.1%}" for share in (*shares, 1 - sum(shares)))])
    return table([f"Share of the top {k}", *grades.values(), "No grade"], rows)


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
    found = {
        method: load_run(metrics.retrieval_run_path(method, "dev", runs_dir), f"eval/retrieve.py --method {method}")
        for method in RETRIEVAL_METHODS
    }
    recall = {method: metrics.retrieval_metrics(run, dev) for method, run in found.items()}
    overlap = overlap_counts(found[CHOSEN], found["bge_m3"], dev)
    union = union_recall(found[CHOSEN], found["bge_m3"], dev)
    highest_reranked = best_reranked(found["hybrid"], dev)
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

### Time to rerank 50 products for one query

Random dev queries with their 50 best products of hybrid search, one query at a time, after a warm-up, without
network time: {latency.QUERIES["l4"]} queries on the L4, but only {latency.QUERIES["cpu"]} on the laptop, because it is so slow. Its 95th percentile
is therefore rough.

{latency_table(runs_dir)}

The fine-tuned model has the same size as bge-reranker-v2-m3, so it was not measured again.

## Searching all US products, `dev`

A rough guide only, and not comparable with the tables above. Most of the 1.2 million products have no grade
for the query and count as misses, even if they fit.

{score_table(recall, RETRIEVAL_METHODS, RECALL_METRICS)}
| {" | ".join(highest)} |

{pair_table(recall, RETRIEVAL_PAIRS, RECALL_METRICS)}

A reranker only changes the order inside the top {RERANK_DEPTH}, so it cannot change Recall@100. Its Recall@10 cannot be higher
than {highest_reranked.mean():.3f}, which a perfect order of these {RERANK_DEPTH} products would reach.

### Grades of the first ten results

Products without a grade count as misses in the recall, so a method that puts more of them first gets a lower recall,
whether they fit the query or not.

{grade_table({method: found[method] for method in ("hybrid", *rerankers.RERANKERS)}, dev)}

### Do BM25 and the embeddings find the same products?

The Exact products of all dev queries, by which method has them in its top 100. BM25 searches title, brand, color
and bullets.

{overlap_table(overlap, "BM25", "BGE-M3")}

Both top 100s together, up to 200 products per query, have a recall of {cell(metrics.bootstrap(union))}. A hybrid
of these two lists cannot find more.

### Hybrid search, eight settings

Weighted reciprocal rank fusion with the formula of Qdrant and a BM25 weight of 1. nDCG is measured on the graded
products, recall on all US products. The setting with the highest nDCG is chosen. The best of eight looks slightly
too good on the queries it was chosen on.

{combination_table(dev, runs_dir)}

On the graded products, both methods rank the same list. There, a higher weight in this formula makes the order of
BGE-M3 count less, not more, because its scores fall more slowly from rank to rank.

{qdrant_section(runs_dir)}"""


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
