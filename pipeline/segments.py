"""Mark the home and kitchen queries of ESCI, using the categories of Amazon Reviews 2023.

Run with `uv run pipeline/segments.py`. It downloads `asin2category.json` (1.2 GB).
"""

import argparse
import re
from collections.abc import Iterator, Set
from pathlib import Path
from typing import BinaryIO

import polars as pl

from pipeline.esci import download, write
from pipeline.metadata import BASE_URL

CATEGORY_FILE = "asin2category.json"
CATEGORY_SHA256 = "a3447e014ccb9228540779e6c2bf0fb0400a90ff07ba10e4d99b10d513b1d080"
SEGMENT_CATEGORIES = ["Home and Kitchen", "Appliances"]
MIN_KNOWN = 3
MIN_TEST_QUERIES = 300

PAIR = re.compile(rb'"([^"\\]*)": "([^"\\]*)"')


def read_pairs(file: BinaryIO, chunk_size: int = 1 << 24) -> Iterator[tuple[str, str]]:
    """Yield the pairs of a flat JSON object of strings, without loading the whole object.

    Fail if anything other than pairs and separators is in the file.
    """
    buffer, first = b"", True
    while chunk := file.read(chunk_size):
        buffer += chunk
        end = 0
        for match in PAIR.finditer(buffer):
            if buffer[end : match.start()] != (b"{" if first else b", "):
                raise ValueError(f"unexpected text before {match[0]!r}")
            first, end = False, match.end()
            yield match[1].decode(), match[2].decode()
        buffer = buffer[end:]
    if buffer.strip() != b"}":
        raise ValueError(f"unexpected end: {buffer[:80]!r}")


def match_categories(file: BinaryIO, product_ids: Set[str]) -> pl.DataFrame:
    rows = [(asin, category) for asin, category in read_pairs(file) if asin in product_ids]
    return pl.DataFrame(rows, schema={"product_id": pl.String, "category": pl.String}, orient="row")


def segment_queries(judgments: pl.DataFrame, categories: pl.DataFrame) -> pl.DataFrame:
    """Label each query by the known categories of its graded products. The grades are not used."""
    known = pl.col("category").is_not_null().sum()
    inside = pl.col("category").is_in(SEGMENT_CATEGORIES).sum()
    return (
        judgments.select("query_id", "product_id")
        .join(categories, on="product_id", how="left", validate="m:1")
        .group_by("query_id")
        .agg(
            segment=pl.when(known < MIN_KNOWN)
            .then(pl.lit("unknown"))
            .when(2 * inside > known)
            .then(pl.lit("home_kitchen"))
            .otherwise(pl.lit("other"))
        )
        .sort("query_id")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    data_dir: Path = parser.parse_args().data_dir

    path = data_dir / "raw" / "amazon_reviews" / CATEGORY_FILE
    download(f"{BASE_URL}/{CATEGORY_FILE}", path, CATEGORY_SHA256)
    product_ids = set(pl.read_parquet(data_dir / "esci" / "products.parquet", columns=["product_id"])["product_id"])
    with path.open("rb") as file:
        categories = match_categories(file, product_ids)
    print(f"products with a category: {categories.height:,} ({categories.height / len(product_ids):.1%})")
    for name in SEGMENT_CATEGORIES:
        print(f"  {name}: {(categories['category'] == name).sum():,}")

    judgments = pl.read_parquet(data_dir / "esci" / "judgments.parquet")
    segments = segment_queries(judgments, categories)
    splits = judgments.select("query_id", "split").unique()
    counts = segments.join(splits, on="query_id").group_by("split", "segment").len().sort("split", "segment")
    for split, segment, number in counts.iter_rows():
        print(f"{split:5} {segment:12} {number:6,}")
    write(segments, data_dir / "esci" / "query_segment.parquet")

    test = counts.filter((pl.col("split") == "test") & (pl.col("segment") == "home_kitchen"))["len"].sum()
    if test < MIN_TEST_QUERIES:
        raise SystemExit(f"only {test} home_kitchen test queries, fewer than {MIN_TEST_QUERIES}: stop and decide")


if __name__ == "__main__":
    main()
