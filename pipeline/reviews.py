"""Stream the Amazon Reviews 2023 reviews and keep up to 20 useful ones for each product with a price.

Run with `uv run pipeline/reviews.py`. The raw files (32 GB) are not stored. They are read in byte ranges, a
few at a time, and an interrupted run skips the ranges that are finished. `user_id` is never stored.
"""

import argparse
import hashlib
import html
import json
import multiprocessing
import re
from collections.abc import Callable, Iterable, Iterator, Set
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO

import polars as pl

from pipeline.esci import write
from pipeline.metadata import BASE_URL, REVISION
from pipeline.stream import open_url, stream_lines

SIZES = {"Appliances": 929_451_412, "Home_and_Kitchen": 31_408_889_188}  # bytes
RANGE_BYTES = 512 << 20
CONNECTIONS = 4
MIN_CHARACTERS = 40
MAX_REVIEWS = 20

SCHEMA: dict[str, Any] = {
    "review_id": pl.String,
    "parent_asin": pl.String,
    "rating": pl.Float64,
    "title": pl.String,
    "text": pl.String,
    "helpful_vote": pl.Int64,
    "verified_purchase": pl.Boolean,
    "timestamp": pl.Int64,  # milliseconds, only used to sort; the final table has the year
}
INDEX_COLUMNS = ["review_id", "parent_asin", "rating", "helpful_vote", "timestamp"]
OUTPUT_COLUMNS = [name for name in SCHEMA if name != "timestamp"] + ["year"]
COUNTS = ["reviews read", "for a product with a price", "with enough text"]


def clean_text(text: str) -> str:
    """Remove HTML and Amazon's video and product link markers, and tidy the spaces."""
    text = html.unescape(text)
    text = re.sub(r"\[\[VIDEOID:[^\]]*\]\]", " ", text)
    text = re.sub(r"\[\[ASIN:\w+\s*([^\]]*)\]\]", r"\1", text)  # keep the name of the linked product
    text = re.sub(r"</?[A-Za-z][^<>]*>", " ", text)  # needs a letter, so that "<3" stays
    text = text.encode("utf-8", "replace").decode()  # half of an emoji cannot be saved
    return re.sub(r"\s+", " ", text).strip()


def make_review_id(parent_asin: str, text: str) -> str:
    """The same for repeated texts of a product, ignoring case. It says nothing about the reviewer."""
    return hashlib.sha256(f"{parent_asin}\n{text.casefold()}".encode()).hexdigest()[:16]


def parse_review(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Return the fields to keep, or None if the text is too short."""
    text = clean_text(raw["text"])
    if len(text) < MIN_CHARACTERS:
        return None
    return {
        "review_id": make_review_id(raw["parent_asin"], text),
        "parent_asin": raw["parent_asin"],
        "rating": raw["rating"],
        "title": clean_text(raw["title"]),
        "text": text,
        "helpful_vote": raw["helpful_vote"],
        "verified_purchase": raw["verified_purchase"],
        "timestamp": raw["timestamp"],
    }


def drop_repeats(reviews: pl.DataFrame) -> pl.DataFrame:
    """Keep the best copy of each review, and sort each product by helpful votes, then newest first.

    The other columns only make the order independent of the input order.
    """
    order = ["parent_asin", "helpful_vote", "timestamp", "review_id"]
    rest = [name for name in reviews.columns if name not in order]
    descending = [False, True, True, False] + [False] * len(rest)
    return reviews.sort(order + rest, descending=descending).unique("review_id", keep="first", maintain_order=True)


def select_top(reviews: pl.DataFrame) -> pl.DataFrame:
    return drop_repeats(reviews).group_by("parent_asin", maintain_order=True).head(MAX_REVIEWS).select(reviews.columns)


def range_lines(open_at: Callable[[int], BinaryIO], size: int, start: int, end: int) -> Iterator[bytes]:
    """Yield the lines that begin in the bytes `start` to `end`, so each line belongs to exactly one range."""
    # One byte earlier shows whether `start` is the beginning of a line. That first piece is not ours.
    position = max(start - 1, 0)
    for line, after in stream_lines(open_at, size, position):
        if position >= end:
            return
        if position >= start:
            yield line
        position = after
        if position >= end:
            return


def process_range(
    open_at: Callable[[int], BinaryIO], size: int, start: int, end: int, product_ids: Set[str], target: Path
) -> None:
    """Write the best reviews and an index of all usable reviews. The counts come last and mark it as finished."""
    counts = dict.fromkeys(COUNTS, 0)
    rows = []
    for line in range_lines(open_at, size, start, end):
        raw = json.loads(line)
        counts["reviews read"] += 1
        if raw["parent_asin"] not in product_ids:
            continue
        counts["for a product with a price"] += 1
        if review := parse_review(raw):
            rows.append(review)
    counts["with enough text"] = len(rows)
    reviews = pl.DataFrame(rows, schema=SCHEMA)
    select_top(reviews).write_parquet(target.with_suffix(".top.parquet"))
    reviews.select(INDEX_COLUMNS).write_parquet(target.with_suffix(".index.parquet"))
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(counts))
    temporary.replace(target.with_suffix(".json"))


def collect(categories: Iterable[str], product_ids: Set[str], parts_dir: Path) -> list[Path]:
    """Process all ranges that are not finished, and return the counts file of every range."""
    parts_dir.mkdir(parents=True, exist_ok=True)
    finished, jobs = [], []
    for category in categories:
        size = SIZES[category]
        open_at = partial(open_url, f"{BASE_URL}/raw/review_categories/{category}.jsonl", size=size)
        for start in range(0, size, RANGE_BYTES):
            target = parts_dir / f"{category}-{start:012}"
            finished.append(target.with_suffix(".json"))
            if not finished[-1].exists():
                jobs.append((open_at, size, start, min(start + RANGE_BYTES, size), product_ids, target))
    print(f"{len(finished) - len(jobs)} of {len(finished)} ranges are already finished")
    # Polars has threads, so a forked process could wait forever for a lock. Start new ones instead.
    with ProcessPoolExecutor(CONNECTIONS, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(process_range, *job) for job in jobs]
        try:
            for number, future in enumerate(as_completed(futures), start=1):
                future.result()
                print(f"range {number} of {len(jobs)} finished", flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    return finished


def merge(finished: list[Path]) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, int]]:
    """Combine the ranges into the kept reviews, statistics per product and the counts after each filter."""
    counts = {name: sum(json.loads(path.read_text())[name] for path in finished) for name in COUNTS}
    index = drop_repeats(pl.concat(pl.read_parquet(path.with_suffix(".index.parquet")) for path in finished))
    stats = (
        index.group_by("parent_asin")
        .agg(usable_reviews=pl.len(), usable_mean_rating=pl.col("rating").mean())
        .sort("parent_asin")
    )
    top = select_top(pl.concat(pl.read_parquet(path.with_suffix(".top.parquet")) for path in finished))
    year = pl.from_epoch("timestamp", time_unit="ms").dt.year().alias("year")
    reviews = top.with_columns(year).select(OUTPUT_COLUMNS)
    counts["without repeated texts"] = index.height
    counts[f"kept, at most {MAX_REVIEWS} per product"] = reviews.height
    return reviews, stats, counts


def check(reviews: pl.DataFrame, stats: pl.DataFrame) -> None:
    if reviews.columns != OUTPUT_COLUMNS:
        raise ValueError(f"unexpected columns: {reviews.columns}")
    if reviews["review_id"].n_unique() != reviews.height:
        raise ValueError("a review is in the table twice")
    if not reviews["rating"].is_in([1.0, 2.0, 3.0, 4.0, 5.0]).all():
        raise ValueError("a rating is not 1 to 5 stars")
    if not reviews["year"].is_between(1995, datetime.now(UTC).year).all():
        raise ValueError("a review has an impossible year")
    kept = reviews.group_by("parent_asin").agg(kept=pl.len())
    expected = stats.select("parent_asin", kept=pl.col("usable_reviews").clip(upper_bound=MAX_REVIEWS))
    if not kept.sort("parent_asin").equals(expected.with_columns(pl.col("kept").cast(kept["kept"].dtype))):
        raise ValueError("the number of kept reviews does not match the number of usable reviews")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=list(SIZES), help="read only this category")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    products_dir: Path = args.data_dir / "products"
    metadata = pl.read_parquet(products_dir / "metadata.parquet", columns=["parent_asin", "price"])
    product_ids = set(metadata.filter(pl.col("price").is_not_null())["parent_asin"])
    print(f"products with a price: {len(product_ids):,}")

    # Ranges are only reused for the same source files and the same products.
    key = hashlib.sha256("\n".join([REVISION, str(RANGE_BYTES), *sorted(product_ids)]).encode()).hexdigest()[:8]
    categories = [args.category] if args.category else list(SIZES)
    finished = collect(categories, product_ids, products_dir / "parts" / f"reviews-{key}")
    reviews, stats, counts = merge(finished)
    check(reviews, stats)
    for name, value in counts.items():
        print(f"{name}: {value:,}")
    print(f"products with a usable review: {stats.height:,}")
    if args.category:
        print("reviews.parquet is written only when all categories are read")
        return
    write(reviews, products_dir / "reviews.parquet")
    write(stats, products_dir / "review_stats.parquet")
    (products_dir / "review_counts.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    main()
