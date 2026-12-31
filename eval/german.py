"""Compare the search methods on the German dev queries, and on the same queries translated back to English.

Run with `uv run eval/german.py`, after `pipeline/german.py` and `pipeline/embed.py --model bge_m3 --german`.
It writes the runs of BM25, BGE-M3 and hybrid search that do not exist yet. The rerankers follow after
`pipeline/rerank.py --queries german` and `--queries back`. Each variant has its own folder `runs/german/<variant>/`,
which looks like `runs/`, so that the English code can read it.
"""

import argparse
from pathlib import Path

import polars as pl

from eval import hybrid, metrics, retrieve
from eval.rerank import get_scorer
from search import rerankers

SPLIT = "dev"  # for every choice. test is only for the final numbers, and only on the graded products
VARIANTS = {"german": "German", "back": "Translated back to English"}  # also the columns of queries.parquet
FIRST = (hybrid.KEYWORD, hybrid.DENSE, hybrid.METHOD)  # in this order, because hybrid needs the other two
RERANKERS = ("bge_rerank", "bge_rerank_ft")
METHODS = (*FIRST, *RERANKERS)
# The setups compared for German, chosen on dev before scoring test, with rules fixed before any German score:
# BGE-M3 alone finds more in its top 100 than hybrid search (0.330 against 0.312), and the tuned reranker has the
# higher nDCG (0.855 against 0.845, not clear). Translating to English first and then using the English setup is
# clearly better than that (nDCG 0.890, 95% interval of the difference 0.018 to 0.051), so it is the setup for German.
BEST_DIRECT = "bge_m3+bge_rerank_ft"
CHOSEN = ("back", "bge_rerank_ft")


def variant_dir(variant: str, runs_dir: Path) -> Path:
    return runs_dir / "german" / variant


def query_folder(variant: str) -> str:
    """The folder of the query vectors, next to the one of the English queries."""
    return f"queries_{variant}"


def load_queries(data_dir: Path) -> pl.DataFrame:
    path = data_dir / "german" / "queries.parquet"
    if not path.exists():
        raise SystemExit(f"{path} does not exist. Create it with `uv run pipeline/german.py`.")
    return pl.read_parquet(path)


def replace_queries(judgments: pl.DataFrame, queries: pl.DataFrame, variant: str) -> pl.DataFrame:
    """The judgments of the translated queries, with the translation as the query."""
    texts = queries.select("query_id", new=variant)
    return (
        judgments.join(texts, on="query_id", how="inner", maintain_order="left").with_columns(query="new").drop("new")
    )


def load_judgments(variant: str, data_dir: Path, split: str = SPLIT) -> pl.DataFrame:
    judgments = pl.read_parquet(data_dir / "esci" / "judgments.parquet").filter(pl.col("split") == split)
    return replace_queries(judgments, load_queries(data_dir), variant)


def dense_reranked_path(method: str, folder: Path) -> Path:
    """The run of a reranker that sorts the top 50 of BGE-M3 alone, instead of hybrid search."""
    return metrics.retrieval_run_path(f"{hybrid.DENSE}_{method}", SPLIT, folder)


def write_runs(variant: str, split: str, data_dir: Path, runs_dir: Path) -> None:
    """Score and search with every method whose run is missing and whose scores exist."""
    judgments, folder = load_judgments(variant, data_dir, split), variant_dir(variant, runs_dir)
    for method in METHODS:
        if method in RERANKERS and rerankers.missing(judgments, rerankers.folder(method, folder)).height:
            print(f"{variant}: no scores of {method} yet")
            continue
        path = metrics.rerank_run_path(method, split, folder)
        if not path.exists():
            scorer = get_scorer(method, split, data_dir, folder, query_folder(variant))
            metrics.write_run(scorer(judgments), path)
        if split != SPLIT:
            continue
        path = metrics.retrieval_run_path(method, SPLIT, folder)
        if not path.exists():
            run = retrieve.search_run(method, judgments, SPLIT, data_dir, folder, query_folder(variant))
            metrics.write_run(run, path)
        path = dense_reranked_path(method, folder)
        if method in RERANKERS and not path.exists():
            candidates = metrics.read_run(metrics.retrieval_run_path(hybrid.DENSE, SPLIT, folder))
            metrics.write_run(retrieve.rerank_run(method, candidates, folder), path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default=SPLIT, choices=["dev", "test"], help="test: only for the final numbers")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    for variant in VARIANTS:
        write_runs(variant, args.split, args.data_dir, args.runs_dir)
        judgments = load_judgments(variant, args.data_dir, args.split)
        folder = variant_dir(variant, args.runs_dir)
        print(f"{variant}, {judgments['query_id'].n_unique()} {args.split} queries")
        for method in METHODS:
            path = metrics.rerank_run_path(method, args.split, folder)
            if not path.exists():
                continue
            ranking = metrics.rerank_metrics(metrics.read_run(path), judgments)
            values = [ranking["ndcg"], ranking["ndcg@10"]]
            if args.split == SPLIT:
                found = metrics.read_run(metrics.retrieval_run_path(method, SPLIT, folder))
                recall = metrics.retrieval_metrics(found, judgments)
                values += [recall["recall@10"], recall["recall@100"]]
            print(f"  {method:14}", *(f"{value.mean():.3f}" for value in values))


if __name__ == "__main__":
    main()
