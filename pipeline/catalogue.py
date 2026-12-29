"""Build the demo catalogue from the product details and reviews, and report its numbers.

Run with `uv run pipeline/catalogue.py`, after `metadata.py` and `reviews.py`.
"""

import argparse
import json
import random
from collections.abc import Iterable
from pathlib import Path

import polars as pl

from pipeline.esci import SEED, write
from pipeline.reviews import MAX_REVIEWS, MIN_CHARACTERS

MIN_REVIEWS = 5
MAX_PRODUCTS = 20_000
MIN_PRODUCTS = 5_000


def eligible_products(metadata: pl.DataFrame, reviews: pl.DataFrame) -> list[str]:
    """Products with a price and enough usable reviews."""
    enough = reviews.group_by("parent_asin").len().filter(pl.col("len") >= MIN_REVIEWS)
    priced = metadata.filter(pl.col("price").is_not_null())
    return sorted(priced.join(enough, on="parent_asin", how="semi")["parent_asin"])


def sample_products(product_ids: Iterable[str], limit: int = MAX_PRODUCTS) -> list[str]:
    """Sample up to `limit` products. The order of the input does not change the result."""
    ids = sorted(product_ids)
    return ids if len(ids) <= limit else sorted(random.Random(SEED).sample(ids, limit))


def build_catalogue(
    metadata: pl.DataFrame, reviews: pl.DataFrame, esci: pl.DataFrame, chosen: list[str]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The chosen products with their ESCI title, brand and color, and their reviews."""
    ids = pl.DataFrame({"parent_asin": chosen}, schema={"parent_asin": pl.String})
    names = esci.select(pl.col("product_id").alias("parent_asin"), "title", "brand", "color")
    products = (
        ids.join(names, on="parent_asin", how="left", validate="1:1")
        .join(metadata, on="parent_asin", how="left", validate="1:1")
        .sort("parent_asin")
    )
    kept = reviews.join(ids, on="parent_asin", how="semi")
    return products, kept.sort(
        ["parent_asin", "helpful_vote", "year", "review_id"], descending=[False, True, True, False]
    )


def check(products: pl.DataFrame, reviews: pl.DataFrame) -> None:
    """Check the price and review rules for every product."""
    if products["parent_asin"].n_unique() != products.height or products.height > MAX_PRODUCTS:
        raise ValueError("the catalogue has repeated or too many products")
    if not (products["price"].fill_null(0) > 0).all():
        raise ValueError("a product has no price")
    if not (products["title"].fill_null("") != "").all():
        raise ValueError("a product has no title")
    counts = products.select("parent_asin").join(reviews.group_by("parent_asin").len(), on="parent_asin", how="left")
    if not counts["len"].fill_null(0).is_between(MIN_REVIEWS, MAX_REVIEWS).all():
        raise ValueError("a product has too few or too many reviews")
    if reviews.join(products, on="parent_asin", how="anti").height:
        raise ValueError("a review has no product")
    if reviews["text"].str.len_chars().min() < MIN_CHARACTERS:  # type: ignore[operator]
        raise ValueError("a review is too short")
    if "user_id" in reviews.columns:
        raise ValueError("the reviews contain user_id")


def table(header: tuple[str, ...], rows: Iterable[tuple[object, ...]]) -> str:
    lines = [header, ("---",) * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def report(
    products: pl.DataFrame,
    reviews: pl.DataFrame,
    stats: pl.DataFrame,
    product_counts: dict[str, int],
    review_counts: dict[str, int],
) -> str:
    """The text of `results/data.md`: numbers only, no product or review text."""
    price = products["price"]
    per_product = reviews.group_by("parent_asin").agg(number=pl.len(), kept=pl.col("rating").mean())
    number = per_product["number"]
    ratings = products.join(per_product, on="parent_asin").join(stats, on="parent_asin")
    amazon, usable, kept = (ratings[c].mean() for c in ("average_rating", "usable_mean_rating", "kept"))
    difference = ratings["kept"] - ratings["average_rating"]
    subcategory = pl.col("categories").list.get(1, null_on_oob=True)
    without = products.select(subcategory.is_null().sum()).item()
    largest = products.filter(subcategory.is_not_null()).group_by(subcategory.alias("name")).len().sort(["len", "name"], descending=[True, False])
    stars = [(reviews["rating"] == star).sum() for star in range(5, 0, -1)]

    return f"""# Demo catalogue in numbers

Written by `uv run pipeline/catalogue.py`. The data is Amazon Reviews 2023, categories Home and Kitchen and
Appliances, joined with the US products of Amazon ESCI.

## Products after each filter

{table(("Filter", "Products"), ((name, f"{value:,}") for name, value in product_counts.items()))}

## Reviews after each filter

A review has enough text if at least {MIN_CHARACTERS} characters remain after removing HTML and video markers.

{table(("Filter", "Reviews"), ((name, f"{value:,}") for name, value in review_counts.items()))}

The sections below describe the {products.height:,} products and {reviews.height:,} reviews of the catalogue.

## Price

{table(("5th percentile", "Median", "95th percentile"), [tuple(f"${price.quantile(q, 'linear'):,.2f}" for q in (0.05, 0.5, 0.95))])}

## Reviews per product

{table(("Mean", "Median", "Lowest", "Highest", f"Products with {MAX_REVIEWS}"), [(f"{number.mean():.1f}", f"{number.median():.0f}", number.min(), number.max(), f"{(number == MAX_REVIEWS).mean():.1%}")])}

## Star ratings of the kept reviews

{table(("Stars", "Reviews", "Share"), ((star, f"{n:,}", f"{n / reviews.height:.1%}") for star, n in zip(range(5, 0, -1), stars, strict=True)))}

## The kept reviews are not a neutral sample

At most {MAX_REVIEWS} reviews per product are kept, those with the most helpful votes first and then the newest. The table
shows the average rating per product, averaged over the products.

{table(("Ratings", "Average"), [("Amazon's `average_rating` (all ratings, also without text)", f"{amazon:.2f}"), ("All usable reviews", f"{usable:.2f}"), ("Kept reviews", f"{kept:.2f}")])}

The kept reviews differ from `average_rating` by {difference.mean():+.2f} stars on average, and are lower for {(difference < 0).mean():.0%} of the
products. Of this difference, {usable - amazon:+.2f} is already there in all usable reviews, before choosing, and {kept - usable:+.2f} comes
from choosing the most helpful and newest ones. Use `average_rating` for a product's rating, and the reviews only for what people say about it.

## Ten largest subcategories

The second level of Amazon's category path. {without:,} products have none.

{table(("Subcategory", "Products", "Share"), ((name, f"{n:,}", f"{n / products.height:.1%}") for name, n in largest.head(10).iter_rows()))}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    source: Path = args.data_dir / "products"
    metadata = pl.read_parquet(source / "metadata.parquet")
    all_reviews = pl.read_parquet(source / "reviews.parquet")
    stats = pl.read_parquet(source / "review_stats.parquet")
    esci = pl.read_parquet(args.data_dir / "esci" / "products.parquet", columns=["product_id", "title", "brand", "color"])

    eligible = eligible_products(metadata, all_reviews)
    if len(eligible) < MIN_PRODUCTS:
        raise SystemExit(f"only {len(eligible):,} products remain, fewer than {MIN_PRODUCTS:,}: stop and decide")
    products, reviews = build_catalogue(metadata, all_reviews, esci, sample_products(eligible))
    check(products, reviews)

    product_counts = {
        "US products in ESCI": esci.height,
        "in Home and Kitchen or Appliances": metadata.height,
        "with a usable price": metadata["price"].is_not_null().sum(),
        "with at least 1 usable review": stats.height,
        f"with at least {MIN_REVIEWS} usable reviews": len(eligible),
        f"in the catalogue (at most {MAX_PRODUCTS:,}, seed {SEED})": products.height,
    }
    for name, value in product_counts.items():
        print(f"{name}: {value:,}")
    review_counts = json.loads((source / "review_counts.json").read_text()) | {"in the catalogue": reviews.height}
    write(products, args.data_dir / "catalogue" / "products.parquet")
    write(reviews, args.data_dir / "catalogue" / "reviews.parquet")
    path: Path = args.results_dir / "data.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report(products, reviews, stats, product_counts, review_counts))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
