"""Write the tables of `results/search.md` from the cached runs.

Run with `uv run eval/report.py`. It never scores anything. Only the text between the two markers is replaced,
so the rest of the page can be written by hand.
"""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

import polars as pl

from eval import german, hybrid, latency, latency_query, metrics, qdrant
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
TEST_METHODS = {**RERANK_METHODS, **DEV_METHODS}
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
# On test: every method against BM25, and what each step of the chosen setup adds.
TEST_PAIRS = [
    *((method, "bm25_full") for method in TEST_METHODS if method != "bm25_full"),
    ("openai_small", "bge_m3"),
    ("hybrid", "bge_m3"),
    ("bge_rerank", "bge_m3"),
    ("bge_rerank_ft", "bge_rerank"),
    ("bge_rerank_ft", "hybrid"),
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
CHOSEN = "bm25_full"  # the BM25 input chosen on dev, used to compare groups of queries
RERANK_METRICS = {"ndcg": "nDCG", "ndcg@10": "nDCG@10", "mrr": "MRR"}
RECALL_METRICS = {"recall@10": "Recall@10", "recall@100": "Recall@100"}
CLEARLY_BETTER = 0.2  # nDCG@10 of a single query, for the groups of failures
SETUP_METRICS = (("ndcg", "ndcg@10"), ("recall@10", "recall@100"))  # of the graded products, and of all products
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


def pair_table(
    results: dict[str, pl.DataFrame], pairs: Iterable[tuple[str, str]], columns: dict[str, str] = RERANK_METRICS
) -> str:
    rows = [
        [
            f"{TEST_METHODS[a]} - {TEST_METHODS[b]}",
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


def read_json(path: Path, command: str) -> dict:
    if not path.exists():
        raise SystemExit(f"{path} does not exist. Create it with `uv run {command}`.")
    return json.loads(path.read_text())


def speed_table(data_dir: Path, runs_dir: Path) -> str:
    """The time of each part of a search, and the cost of 1,000 searches."""
    from gpu.rerank import USD_PER_SECOND

    script = "eval/latency_query.py"
    embed = {
        "bge_m3": read_json(latency_query.embedding_path("bge_m3", "l4", data_dir), script),
        "qwen3_emb": read_json(latency_query.embedding_path("qwen3_emb", "l4", data_dir), script),
        "openai_small": read_json(latency_query.embedding_path("openai_small", "openai", data_dir), script),
    }
    translate = read_json(latency_query.translation_path(data_dir), script)
    search = read_json(latency_query.qdrant_path(runs_dir), script)
    rerank = {name: read_json(latency.result_path(name, "l4", runs_dir), "eval/latency.py") for name in latency.MODELS}
    rerank["bge_rerank_ft"] = rerank["bge_rerank"]  # the same size

    def usd(part: dict) -> float:
        return part.get("usd_per_search", part["median_ms"] / 1000 * USD_PER_SECOND)

    def show(part: dict | None) -> str:
        return f"{part['median_ms']:.0f} / {part['p95_ms']:.0f} ms" if part else ""

    # Name, translation, query embedding, search, reranking.
    setups = [
        (DEV_METHODS["bm25_full"], None, None, search["bm25_full"], None),
        *((DEV_METHODS[name], None, embed[name], search["bge_m3"], None) for name in embed),
        (DEV_METHODS["hybrid"], None, embed["bge_m3"], search["hybrid"], None),
        *((f"Hybrid + {DEV_METHODS[n]}", None, embed["bge_m3"], search["hybrid"], rerank[n]) for n in rerankers.RERANKERS),
        ("German: translation + the setup above", translate, embed["bge_m3"], search["hybrid"], rerank["bge_rerank_ft"]),
    ]
    rows = []
    for name, *parts in setups:
        total = sum(part["median_ms"] for part in parts if part)
        # Qdrant runs on the own computer.
        cost = 1000 * sum(usd(part) for part in (parts[0], parts[1], parts[3]) if part)
        rows.append([name, *map(show, parts), f"{total:.0f} ms", f"${cost:.4f}" if cost else "$0"])
    header = ["Method", "Translation", "Query embedding", "Search", "Reranking of 50", "Sum of medians", "Cost of 1,000 searches"]
    return table(header, rows)


def speed_section(data_dir: Path, runs_dir: Path) -> str:
    from gpu.rerank import USD_PER_SECOND

    cpu = read_json(latency_query.embedding_path("bge_m3", "cpu", data_dir), "eval/latency_query.py")
    return f"""## Time and cost of a search

Median / 95th percentile, one search at a time, after a warm-up. The open models run on an Nvidia L4, and Qdrant searches
all US products on a laptop for the best {hybrid.DEPTH}. These times do not include the network. The two OpenAI models, for the
embedding of `text-embedding-3-small` and for the translation, are measured from the laptop with the network.

{speed_table(data_dir, runs_dir)}

- The search time of the other two embedding models is that of BGE-M3, because only its vectors are in Qdrant.
- The fine-tuned reranker has the same size as bge-reranker-v2-m3, so its time is the one of that model.
- The cost counts only the seconds the GPU works. An L4 that is always on costs ${3600 * USD_PER_SECOND:.2f} per hour, however few searches
  there are.
- On the laptop CPU, BGE-M3 embeds a query in {cpu["median_ms"]:.0f} ms (95th percentile {cpu["p95_ms"]:.0f} ms), but reranking takes almost a minute."""


def failure_table(results: dict[str, pl.DataFrame], groups: dict[str, list[int]]) -> str:
    """How many of the queries where BM25 failed have a clearly better nDCG@10 with other methods, by group."""
    methods = ("bge_m3", "hybrid", "bge_rerank", "bge_rerank_ft")
    rows = []
    for name, ids in [*groups.items(), ("All", [i for group in groups.values() for i in group])]:
        counts = []
        for method in methods:
            pairs = results[method].join(results[CHOSEN], on="query_id", suffix="_bm25", validate="1:1")
            gain = pl.col("ndcg@10") - pl.col("ndcg@10_bm25")
            counts.append(pairs.filter(pl.col("query_id").is_in(ids), gain >= CLEARLY_BETTER).height)
        rows.append([name, len(ids), *counts])
    return table(["Kind of failure", "Queries", *(DEV_METHODS[method] for method in methods)], rows)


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


def german_results(
    judgments: pl.DataFrame, queries: pl.DataFrame, runs_dir: Path
) -> dict[str, dict[str, tuple[pl.DataFrame, pl.DataFrame]]]:
    """For English and each translation: method -> ranking and recall per query, for the translated dev queries.

    The rerankers appear once more as `bge_m3+<name>`, where they sort the top 50 of BGE-M3 alone.
    """
    dev = judgments.join(queries, on="query_id", how="semi")
    results: dict[str, dict[str, tuple[pl.DataFrame, pl.DataFrame]]] = {}
    for variant in ("english", *german.VARIANTS):
        folder = runs_dir if variant == "english" else german.variant_dir(variant, runs_dir)
        results[variant] = {}
        for method in german.METHODS:
            ranking = load_run(metrics.rerank_run_path(method, "dev", folder), "eval/german.py")
            found = load_run(metrics.retrieval_run_path(method, "dev", folder), "eval/german.py")
            if variant == "english":
                ranking, found = (run.join(dev, on="query_id", how="semi") for run in (ranking, found))
            scores = metrics.rerank_metrics(ranking, dev)
            results[variant][method] = (scores, metrics.retrieval_metrics(found, dev))
            if variant != "english" and method in german.RERANKERS:
                found = load_run(german.dense_reranked_path(method, folder), "eval/german.py")
                results[variant][f"bge_m3+{method}"] = (scores, metrics.retrieval_metrics(found, dev))
    return results


def german_test_section(judgments: pl.DataFrame, queries: pl.DataFrame, runs_dir: Path) -> str:
    """The final German numbers, on the graded products only."""
    test = judgments.join(queries, on="query_id", how="semi")
    results: dict[str, dict[str, pl.DataFrame]] = {}
    for variant in (*german.VARIANTS, "english"):
        folder = runs_dir if variant == "english" else german.variant_dir(variant, runs_dir)
        results[variant] = {}
        for method in german.METHODS:
            run = load_run(metrics.rerank_run_path(method, "test", folder), "eval/german.py --split test")
            run = run.join(test, on="query_id", how="semi")
            results[variant][method] = metrics.rerank_metrics(run, test)
    de, back, en = results.values()
    header = ["Method", "German", german.VARIANTS["back"], "The same queries in English"]
    tables = []
    for metric in ("ndcg", "ndcg@10"):
        rows = [[TEST_METHODS[m], *(cell(metrics.bootstrap(r[m][metric])) for r in (de, back, en))] for m in german.METHODS]
        tables.append(table([f"{header[0]}, {RERANK_METRICS[metric]}", *header[1:]], rows))
    method = german.CHOSEN[1]
    pairs = {
        "Fine-tuned reranker: translated back - German": (back[method], de[method]),
        "Fine-tuned reranker: translated back - English": (back[method], en[method]),
        "Fine-tuned reranker: German - English": (de[method], en[method]),
        "Fine-tuned - untuned reranker, German": (de[method], de["bge_rerank"]),
        "Fine-tuned - untuned reranker, translated back": (back[method], back["bge_rerank"]),
        "German, translated back, fine-tuned reranker - BM25 in German": (back[method], de["bm25_full"]),
    }
    rows = [[n, *(cell(metrics.paired_bootstrap(a, b, c), True) for c in RERANK_METRICS)] for n, (a, b) in pairs.items()]
    return f"""### German: machine-translated queries, not checked by a person

{de[method].height:,} home and kitchen `test` queries. The limits are the same as for the German `dev` queries below: the translation
can be wrong, and translating back has an unfair advantage, because the German text came from English.

{tables[0]}

{tables[1]}

{table(["Difference", *RERANK_METRICS.values()], rows)}"""


def german_checks(summary: dict) -> str:
    rows = [
        [f"`{split}`", *(row[key] for key in ("queries", "failed_first", "dropped", "kept", "identical_to_english"))]
        for split, row in summary["checks"].items()
    ]
    header = ["Queries", "Translated", "Failed the check at first", "Dropped", "Kept", "Identical to the English query"]
    return table(header, rows)


def german_section(judgments: pl.DataFrame, queries: pl.DataFrame, summary: dict, runs_dir: Path) -> str:
    results = german_results(judgments, queries, runs_dir)
    de, back, en = results["german"], results["back"], results["english"]

    def language_table(metric: str) -> str:
        rows = [
            [
                DEV_METHODS[method],
                *(cell(metrics.bootstrap(result[method][0][metric])) for result in (de, back, en)),
                cell(metrics.paired_bootstrap(de[method][0], en[method][0], metric), True),
            ]
            for method in german.METHODS
        ]
        header = ["Method", "German", german.VARIANTS["back"], "The same queries in English", "German - English"]
        return table([f"{header[0]}, {RERANK_METRICS[metric]}", *header[1:]], rows)

    def name(method: str) -> str:
        candidates, _, reranker = method.partition("+")
        return f"BGE-M3, top {RERANK_DEPTH} sorted by {DEV_METHODS[reranker]}" if reranker else RETRIEVAL_METHODS[candidates]

    recall_rows = [
        [
            name(method),
            *(
                f"{result[method][1][metric].mean():.3f}" if method in result else ""
                for metric in RECALL_METRICS
                for result in (de, back, en)
            ),
        ]
        for method in de
    ]
    recall_header = [f"{column}, {language}" for column in RECALL_METRICS.values() for language in ("German", "back", "English")]

    def difference(label: str, a: pl.DataFrame, b: pl.DataFrame, columns: Iterable[str]) -> list[str]:
        return [label, *(cell(metrics.paired_bootstrap(a, b, column), True) for column in columns)]

    tuned, untuned = "bge_rerank_ft", "bge_rerank"
    ranking_rows = [
        difference(f"{DEV_METHODS[a]} - {DEV_METHODS[b]}", de[a][0], de[b][0], RERANK_METRICS)
        for a, b in (("bge_m3", "bm25_full"), ("hybrid", "bge_m3"), (untuned, "bge_m3"), (tuned, "bge_m3"), (tuned, untuned))
    ]
    ranking_rows += [
        difference(f"{DEV_METHODS[m]}: translated back - German", back[m][0], de[m][0], RERANK_METRICS)
        for m in german.METHODS
    ]
    search_rows = [
        difference(f"{name(a)} - {name(b)}", de[a][1], de[b][1], RECALL_METRICS)
        for a, b in (("hybrid", "bge_m3"), (f"bge_m3+{tuned}", tuned), (f"bge_m3+{untuned}", untuned))
    ]
    variant, method = german.CHOSEN
    chosen, direct = results[variant][method], de[german.BEST_DIRECT]
    changed = queries.filter(pl.col("query").str.to_lowercase() != pl.col("back").str.to_lowercase())
    setup_rows = []
    for label, kept in (("All", queries), ("Not the same as the original after translating back", changed)):
        a, b = ([part.join(kept, on="query_id", how="semi") for part in parts] for parts in (chosen, direct))
        differences = [metrics.paired_bootstrap(a[i], b[i], c) for i, columns in enumerate(SETUP_METRICS) for c in columns]
        setup_rows.append([label, f"{a[0].height:,}", *(cell(difference, True) for difference in differences)])
    setup_header = ["Queries", "Number", *(({**RERANK_METRICS, **RECALL_METRICS})[c] for columns in SETUP_METRICS for c in columns)]
    return f"""## German home and kitchen queries, `dev`

Machine-translated queries, not checked by a person. `{summary["model"]}` translated English queries of ESCI into German,
and the products and grades stayed the same. A second call translated the German query back to English.

- A lower score can come from a bad translation as well as from the search.
- Translating back has an unfair advantage: the German text came from English.
- The translation also corrects some spelling mistakes of the English queries, which can help the German scores.

{german_checks(summary)}

A translation fails if it is empty, lacks a number of the English query or is far too long. It is then tried once more,
and dropped if it fails again.

### The graded products of the {next(iter(de.values()))[0].height:,} German dev queries

{language_table("ndcg")}

{language_table("ndcg@10")}

{table(["Difference, German queries", *RERANK_METRICS.values()], ranking_rows)}

### All US products, German queries

The same rough guide as above: products without a grade count as misses.

{table(["Method", *recall_header], recall_rows)}

{table(["Difference, German queries", *RECALL_METRICS.values()], search_rows)}

### The setup for German

**Translate the query to English, then search as in English:** hybrid search, with the top {RERANK_DEPTH} sorted by the fine-tuned
reranker. The best setup without translation is BGE-M3 alone, sorted by the same reranker. The rules were fixed before
the first German score: the candidates with the higher Recall@100, the reranker with the higher nDCG, and translation
only if it is clearly better. The table shows the gain from translating:

{table(setup_header, setup_rows)}

The gain does not only come from queries that return to exactly the same words. It may still be smaller for questions
that were written in German. Translating needs a paid call for every search, and its time was not measured."""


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


def build_tables(
    judgments: pl.DataFrame,
    segments: pl.DataFrame,
    translated: pl.DataFrame,
    translation: dict,
    data_dir: Path,
    runs_dir: Path,
) -> str:
    test = judgments.filter(pl.col("split") == "test")
    dev = judgments.filter(pl.col("split") == "dev")
    results = {method: load_rerank(method, "test", test, runs_dir) for method in TEST_METHODS}
    home = {method: filter_segment(result, segments, "home_kitchen") for method, result in results.items()}
    by_segment = {
        name: (filter_segment(results[CHOSEN], segments, s), filter_segment(results["random"], segments, s))
        for s, name in SEGMENTS.items()
    }
    queries = translated.filter(pl.col("split") == "dev")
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

### All {results[CHOSEN].height:,} test queries

{score_table(results, TEST_METHODS, RERANK_METRICS)}

{pair_table(results, TEST_PAIRS)}

### The {home[CHOSEN].height:,} home and kitchen test queries

{score_table(home, TEST_METHODS, RERANK_METRICS)}

{pair_table(home, TEST_PAIRS)}

{german_test_section(test, translated.filter(pl.col("split") == "test"), runs_dir)}

### Home and kitchen against other categories, nDCG@10

A random order shows how many good products the lists already hold, so compare the last column. Queries whose
category is unknown are left out.

{group_table(by_segment, CHOSEN)}

{speed_section(data_dir, runs_dir)}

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

### The 20 queries where BM25 fails most

How many of them have an nDCG@10 that is at least {CLEARLY_BETTER} higher than with BM25. The groups are explained at the end of the
page. These queries were picked because BM25 is bad at them, so almost any other method looks good here.

{failure_table(dev_results, read_json(runs_dir / "failure_groups.json", "nothing: the groups were assigned by hand"))}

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

{qdrant_section(runs_dir)}

{german_section(dev, queries, translation, runs_dir)}"""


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
    translated = german.load_queries(args.data_dir)
    translation = json.loads((args.results_dir / "german_queries.json").read_text())
    path: Path = args.results_dir / "search.md"
    page = path.read_text() if path.exists() else f"# Search results\n\n{START}\n{END}\n"
    page = replace_tables(page, build_tables(judgments, segments, translated, translation, args.data_dir, args.runs_dir))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
