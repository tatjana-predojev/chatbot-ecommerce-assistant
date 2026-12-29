"""Stream the Amazon Reviews 2023 product details and keep the ESCI products.

Run with `uv run pipeline/metadata.py`. The raw files (12 GB) are not stored. An interrupted run continues
where it stopped.
"""

import argparse
import json
import math
import os
import re
from collections.abc import Callable, Set
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO, NamedTuple

import polars as pl

from pipeline.esci import write
from pipeline.stream import open_url, stream_lines

REVISION = "2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e"
BASE_URL = f"https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/{REVISION}"
CHECKPOINT_BYTES = 256 << 20


class Source(NamedTuple):
    size: int  # bytes
    expected: int  # matched products in the published join, see docs/phase1.md


SOURCES = {
    "Appliances": Source(285_298_475, 1_767),
    "Home_and_Kitchen": Source(11_788_767_944, 56_155),
}

SCHEMA: dict[str, Any] = {
    "parent_asin": pl.String,
    "source_category": pl.String,
    "main_category": pl.String,
    "categories": pl.List(pl.String),
    "features": pl.List(pl.String),
    "description": pl.List(pl.String),
    "details": pl.String,  # JSON, because every product has different keys
    "price": pl.Float64,
    "average_rating": pl.Float64,
    "rating_number": pl.Int64,
    "store": pl.String,
}
PRICE_STATUSES = ["ok", "empty", "range", "from", "invalid"]

AMOUNT = r"(?:US)?\s*\$?\s*(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"


def parse_price(value: object) -> tuple[float | None, str]:
    """Return the price and "ok", or None and the reason why there is no usable price."""
    if value is None:
        return None, "empty"
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in {"", "none", "null", "nan", "n/a", "-", "–", "—"}:
            return None, "empty"
        if re.match(r"from\b", text, re.IGNORECASE):
            return None, "from"
        if re.fullmatch(rf"{AMOUNT}\s*(?:-|–|—|to)\s*{AMOUNT}", text, re.IGNORECASE):
            return None, "range"
        if not (match := re.fullmatch(AMOUNT, text)):
            return None, "invalid"
        value = float(match[1].replace(",", ""))
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None, "invalid"
    if math.isnan(value):
        return None, "empty"
    return (float(value), "ok") if 0 < value < math.inf else (None, "invalid")


def parse_product(raw: dict[str, Any], category: str) -> dict[str, Any]:
    price, status = parse_price(raw["price"])
    copied = ("parent_asin", "main_category", "categories", "features", "description")
    return {name: raw[name] for name in copied} | {
        "source_category": category,
        "details": json.dumps(raw["details"], ensure_ascii=False),
        "price": price,
        "price_status": status,
        "average_rating": raw["average_rating"],
        "rating_number": raw["rating_number"],
        "store": raw["store"],
    }


def read_state(path: Path) -> dict[str, int]:
    return json.loads(path.read_text()) if path.exists() else {"offset": 0, "lines": 0, "kept_bytes": 0}


def write_state(path: Path, state: dict[str, int]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(state))
    temporary.replace(path)


def collect(
    category: str,
    size: int,
    product_ids: Set[str],
    parts_dir: Path,
    open_at: Callable[[int], BinaryIO],
    checkpoint_bytes: int = CHECKPOINT_BYTES,
) -> Path:
    """Write the matching products to a JSON Lines file, one checkpoint at a time, and return its path.

    The state file says how far the source was read and how long the output was then. Output written after the
    last checkpoint is cut off on the next start, so no product is lost or kept twice.
    """
    parts_dir.mkdir(parents=True, exist_ok=True)
    output, state_path = parts_dir / f"{category}.jsonl", parts_dir / f"{category}.state.json"
    state = read_state(state_path)
    if state["offset"] == size:
        print(f"{category}: already read")
        return output

    output.touch()
    if output.stat().st_size < state["kept_bytes"]:
        raise ValueError(f"{output} is shorter than its checkpoint. Delete it and {state_path}.")
    with output.open("r+b") as file:
        file.truncate(state["kept_bytes"])
        file.seek(state["kept_bytes"])
        print(f"{category}: reading from byte {state['offset']:,} of {size:,}")
        for line, offset in stream_lines(open_at, size, state["offset"]):
            raw = json.loads(line)
            if raw["parent_asin"] in product_ids:
                file.write(json.dumps(parse_product(raw, category), ensure_ascii=False).encode() + b"\n")
            state["lines"] += 1
            if offset - state["offset"] >= checkpoint_bytes or offset == size:
                file.flush()
                os.fsync(file.fileno())
                state |= {"offset": offset, "kept_bytes": file.tell()}
                write_state(state_path, state)
                print(f"{category}: {offset / size:.0%}, {state['lines']:,} products read", flush=True)
    return output


def read_part(path: Path) -> pl.DataFrame:
    return pl.read_ndjson(path, schema=SCHEMA | {"price_status": pl.String})


def drop_duplicates(products: pl.DataFrame) -> pl.DataFrame:
    """Keep the first row of each `parent_asin`."""
    return products.unique("parent_asin", keep="first", maintain_order=True)


def report(category: str, products: pl.DataFrame) -> None:
    """Print the counts, and the difference from the published join."""
    unique = drop_duplicates(products)
    expected = SOURCES[category].expected
    difference = unique.height / expected - 1
    print(f"\n{category}: {unique.height:,} matched products, expected {expected:,} ({difference:+.1%})")
    if abs(difference) > 0.02:
        print("  WARNING: more than 2% from the expected count")
    print(f"  repeated rows: {products.height - unique.height:,}")
    for status in PRICE_STATUSES:
        number = (unique["price_status"] == status).sum()
        print(f"  price {status:8} {number:7,}  {number / max(unique.height, 1):.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=list(SOURCES), help="read only this category")
    parser.add_argument("--show", type=int, default=0, help="print this many parsed rows per category")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    ids = pl.read_parquet(args.data_dir / "esci" / "products.parquet", columns=["product_id"])
    product_ids = set(ids["product_id"])
    parts = []
    for category in [args.category] if args.category else SOURCES:
        size = SOURCES[category].size
        url = f"{BASE_URL}/raw/meta_categories/meta_{category}.jsonl"
        open_at = partial(open_url, url, size=size)
        part = read_part(collect(category, size, product_ids, args.data_dir / "products" / "parts", open_at))
        report(category, part)
        for row in part.head(args.show).iter_rows(named=True):
            print()
            for name, value in row.items():
                print(f"  {name}: {str(value)[:150]}")
        parts.append(part)

    if args.category:
        print("\nmetadata.parquet is written only when all categories are read")
        return
    rows = pl.concat(parts)
    products = drop_duplicates(rows)
    usable = products["price"].is_not_null().sum()
    print(f"\nboth categories: {products.height:,} products, {rows.height - products.height:,} repeated rows dropped")
    print(f"usable price: {usable:,} ({usable / products.height:.1%})")
    write(products.select(list(SCHEMA)), args.data_dir / "products" / "metadata.parquet")


if __name__ == "__main__":
    main()
