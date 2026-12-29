import polars as pl
import pytest

from pipeline import catalogue

TEXT = "An invented review that is long enough to be usable."


def make_metadata(prices: dict[str, float | None]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "parent_asin": list(prices),
            "price": list(prices.values()),
            "average_rating": [4.0] * len(prices),
            "categories": [["Home & Kitchen", "Bath"]] * len(prices),
        },
        schema_overrides={"price": pl.Float64},
    )


def make_reviews(numbers: dict[str, int]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "review_id": f"{asin}-{i}",
                "parent_asin": asin,
                "rating": 5.0 if i else 1.0,
                "text": TEXT,
                "helpful_vote": i,
                "year": 2020,
            }
            for asin, number in numbers.items()
            for i in range(number)
        ]
    )


def make_esci(asins: str) -> pl.DataFrame:
    return pl.DataFrame({"product_id": list(asins), "title": ["SECRET_TITLE"] * len(asins), "brand": "", "color": ""})


def test_eligible_products_need_a_price_and_five_reviews() -> None:
    metadata = make_metadata({"d": 1.0, "a": 9.5, "b": None, "c": 3.0})
    reviews = make_reviews({"a": 5, "b": 9, "c": 4, "d": 20})
    assert catalogue.eligible_products(metadata, reviews) == ["a", "d"]


def test_sample_is_the_same_for_any_order() -> None:
    ids = [f"p{i}" for i in range(100)]
    sample = catalogue.sample_products(ids, 10)
    assert len(set(sample)) == 10
    assert sample != ids[:10]
    assert catalogue.sample_products(reversed(ids), 10) == sample
    assert catalogue.sample_products(ids, 100) == sorted(ids)


def test_catalogue_is_the_same_for_shuffled_input() -> None:
    metadata, reviews = make_metadata({"a": 1.0, "b": 2.0, "c": 3.0}), make_reviews({"a": 5, "b": 6, "c": 7})
    products, kept = catalogue.build_catalogue(metadata, reviews, make_esci("abcd"), ["a", "c"])
    catalogue.check(products, kept)
    assert products["parent_asin"].to_list() == ["a", "c"]
    assert kept.height == 12
    shuffled = [t.sample(fraction=1.0, shuffle=True, seed=1) for t in (metadata, reviews, make_esci("abcd"))]
    again = catalogue.build_catalogue(shuffled[0], shuffled[1], shuffled[2], ["a", "c"])
    assert again[0].equals(products)
    assert again[1].equals(kept)


@pytest.mark.parametrize(
    ("price", "number", "message"), [(None, 5, "no price"), (1.0, 4, "too few"), (1.0, 21, "too many")]
)
def test_check_finds_broken_rules(price: float | None, number: int, message: str) -> None:
    products, kept = catalogue.build_catalogue(
        make_metadata({"a": price}), make_reviews({"a": number}), make_esci("a"), ["a"]
    )
    with pytest.raises(ValueError, match=message):
        catalogue.check(products, kept)


def test_report_has_numbers_and_no_product_or_review_text() -> None:
    products, kept = catalogue.build_catalogue(make_metadata({"a": 10.0}), make_reviews({"a": 5}), make_esci("a"), ["a"])
    stats = pl.DataFrame({"parent_asin": ["a"], "usable_reviews": [5], "usable_mean_rating": [4.2]})
    text = catalogue.report(products, kept, stats, {"all": 1}, {"read": 5})
    assert "| 5 | 4 | 80.0% |" in text
    assert "| 1 | 1 | 20.0% |" in text
    assert "| Bath | 1 | 100.0% |" in text
    assert "by +0.20 stars" in text
    assert TEXT not in text
    assert "SECRET_TITLE" not in text
