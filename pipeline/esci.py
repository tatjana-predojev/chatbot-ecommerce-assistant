"""Download Amazon ESCI and write the US judgments and products.

Run with `uv run pipeline/esci.py`.
"""

import argparse
import hashlib
import random
import urllib.error
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

BASE_URL = "https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset"
EXAMPLES_FILE = "shopping_queries_dataset_examples.parquet"
PRODUCTS_FILE = "shopping_queries_dataset_products.parquet"
SHA256 = {
    EXAMPLES_FILE: "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a",
    PRODUCTS_FILE: "25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265",
}

LOCALE = "us"
SEED = 0
DEV_SHARE = 0.1
GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
PRODUCT_COLUMNS = {
    "product_title": "title",
    "product_brand": "brand",
    "product_color": "color",
    "product_bullet_point": "bullets",
    "product_description": "description",
}

# Checked on 28 December 2026, see docs/phase1.md. Percentages are rounded as in the spec.
EXPECTED: dict[str, float] = {
    "train + dev queries": 20_888,
    "train + dev judgments": 419_653,
    "test queries": 8_956,
    "test judgments": 181_701,
    "products": 1_215_854,
    "% products without description": 47,
    "% products without bullets": 15,
    "% test grade E": 43.9,
    "% test grade S": 35.0,
    "% test grade C": 4.5,
    "% test grade I": 16.7,
}


def sha256_of(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(url: str, target: Path, sha256: str) -> None:
    """Download `url` to `target`, resuming a partial download. Skip it if `target` is already correct."""
    if target.exists():
        if sha256_of(target) != sha256:
            raise ValueError(f"{target} has the wrong SHA-256. Delete it and run this again.")
        print(f"{target.name}: already downloaded")
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    start = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
    print(f"{target.name}: downloading" + (f" from byte {start:,}" if start else ""))
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            resumed = response.status == 206
            with part.open("ab" if resumed else "wb") as file:
                while chunk := response.read(1 << 20):
                    file.write(chunk)
    except urllib.error.HTTPError as error:
        # 416: nothing is left to download, so the checksum below decides.
        if error.code != 416 or not start:
            raise

    if (actual := sha256_of(part)) != sha256:
        part.unlink()
        raise ValueError(f"{target.name}: SHA-256 is {actual}, expected {sha256}. Run this again.")
    part.replace(target)


def pick_dev_queries(train_query_ids: Iterable[int]) -> list[int]:
    """Sample the dev queries. The order of the input does not change the result."""
    query_ids = sorted(set(train_query_ids))
    return sorted(random.Random(SEED).sample(query_ids, round(DEV_SHARE * len(query_ids))))


def build_judgments(examples: pl.DataFrame) -> pl.DataFrame:
    """Keep the US rows of the small version, and add the gain and the train / dev / test split."""
    rows = examples.filter((pl.col("product_locale") == LOCALE) & (pl.col("small_version") == 1))
    if unknown := set(rows["esci_label"].unique()) - set(GAINS):
        raise ValueError(f"unknown labels: {unknown}")
    if unknown := set(rows["split"].unique()) - {"train", "test"}:
        raise ValueError(f"unknown splits: {unknown}")

    dev = pick_dev_queries(rows.filter(pl.col("split") == "train")["query_id"].to_list())
    is_dev = (pl.col("split") == "train") & pl.col("query_id").is_in(dev)
    return rows.select(
        "query_id",
        "query",
        "product_id",
        pl.col("esci_label").alias("label"),
        pl.col("esci_label").replace_strict(GAINS, return_dtype=pl.Float64).alias("gain"),
        pl.when(is_dev).then(pl.lit("dev")).otherwise(pl.col("split")).alias("split"),
    )


def build_products(products: pl.DataFrame) -> pl.DataFrame:
    """Keep the US products, with missing text as an empty string."""
    return products.filter(pl.col("product_locale") == LOCALE).select(
        "product_id",
        *(pl.col(old).fill_null("").alias(new) for old, new in PRODUCT_COLUMNS.items()),
    )


def count(judgments: pl.DataFrame, products: pl.DataFrame) -> dict[str, float]:
    """Compute the numbers listed in `EXPECTED`."""
    test = judgments.filter(pl.col("split") == "test")
    official_train = judgments.filter(pl.col("split") != "test")

    def empty_percent(column: str) -> float:
        return 100 * (products[column] == "").sum() / products.height

    counts: dict[str, float] = {
        "train + dev queries": official_train["query_id"].n_unique(),
        "train + dev judgments": official_train.height,
        "test queries": test["query_id"].n_unique(),
        "test judgments": test.height,
        "products": products.height,
        "% products without description": round(empty_percent("description")),
        "% products without bullets": round(empty_percent("bullets")),
    }
    for label in GAINS:
        counts[f"% test grade {label}"] = round(100 * (test["label"] == label).sum() / test.height, 1)
    return counts


def check_counts(counts: dict[str, float], expected: dict[str, float]) -> None:
    wrong = [f"{name}: {counts[name]:,}, expected {value:,}" for name, value in expected.items() if counts[name] != value]
    if wrong:
        raise ValueError("counts differ from the spec:\n" + "\n".join(wrong))


def check_tables(judgments: pl.DataFrame, products: pl.DataFrame) -> None:
    """Check that the keys are unique, the splits do not overlap and every judged product exists."""
    if products["product_id"].n_unique() != products.height:
        raise ValueError("duplicate product_id in the products")
    if judgments.select("query_id", "product_id").n_unique() != judgments.height:
        raise ValueError("a query grades the same product twice")
    if judgments.select("query_id", "split").n_unique() != judgments["query_id"].n_unique():
        raise ValueError("a query is in two splits")
    if missing := judgments.join(products, on="product_id", how="anti").height:
        raise ValueError(f"{missing:,} judgments have a product that is not in the products")


def shared_query_texts(judgments: pl.DataFrame) -> int:
    """Count the test queries whose text, ignoring case and outer spaces, is also a train or dev query."""
    queries = judgments.select(
        "query_id", pl.col("query").str.strip_chars().str.to_lowercase(), is_test=pl.col("split") == "test"
    ).unique()
    test, rest = queries.filter(pl.col("is_test")), queries.filter(~pl.col("is_test"))
    return test.join(rest, on="query", how="semi").height


def write(table: pl.DataFrame, path: Path) -> None:
    """Write through a temporary file, so that an interrupted run leaves no broken table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    table.write_parquet(temporary)
    temporary.replace(path)
    print(f"wrote {path} ({table.height:,} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    data_dir: Path = parser.parse_args().data_dir
    raw_dir = data_dir / "raw" / "esci"

    with ThreadPoolExecutor() as pool:
        jobs = [pool.submit(download, f"{BASE_URL}/{name}", raw_dir / name, sha) for name, sha in SHA256.items()]
    for job in jobs:
        job.result()

    judgments = build_judgments(pl.read_parquet(raw_dir / EXAMPLES_FILE))
    products = build_products(
        pl.scan_parquet(raw_dir / PRODUCTS_FILE).filter(pl.col("product_locale") == LOCALE).collect()
    )

    counts = count(judgments, products)
    for name, value in counts.items():
        print(f"{name}: {value:,}")
    for split in ("train", "dev"):
        rows = judgments.filter(pl.col("split") == split)
        print(f"{split}: {rows['query_id'].n_unique():,} queries, {rows.height:,} judgments")
    print(f"test queries whose text is also in train or dev: {shared_query_texts(judgments):,}")

    check_counts(counts, EXPECTED)
    check_tables(judgments, products)
    write(judgments, data_dir / "esci" / "judgments.parquet")
    write(products, data_dir / "esci" / "products.parquet")


if __name__ == "__main__":
    main()
