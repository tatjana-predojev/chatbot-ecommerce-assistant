import hashlib
from pathlib import Path

import polars as pl
import pytest

from pipeline import esci


def example(query_id: int, product_id: str = "p1", **changes: object) -> dict[str, object]:
    row: dict[str, object] = {
        "query_id": query_id,
        "query": f"query {query_id}",
        "product_id": product_id,
        "product_locale": "us",
        "esci_label": "E",
        "small_version": 1,
        "split": "train",
    }
    return row | changes


def many_examples() -> pl.DataFrame:
    return pl.DataFrame(
        [example(q, p, split="test" if q >= 100 else "train") for q in range(130) for p in ("p1", "p2")]
    )


def test_keeps_only_us_rows_of_the_small_version() -> None:
    rows = [example(1), example(2, product_locale="es"), example(3, small_version=0)]
    assert esci.build_judgments(pl.DataFrame(rows))["query_id"].to_list() == [1]


def test_maps_labels_to_gains() -> None:
    rows = [example(1, label, esci_label=label) for label in "ESCI"]
    judgments = esci.build_judgments(pl.DataFrame(rows))
    assert judgments.columns == ["query_id", "query", "product_id", "label", "gain", "split"]
    assert dict(judgments.select("label", "gain").iter_rows()) == {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}


def test_rejects_an_unknown_label() -> None:
    with pytest.raises(ValueError, match="unknown labels"):
        esci.build_judgments(pl.DataFrame([example(1, esci_label="X")]))


def test_no_query_is_in_two_splits() -> None:
    judgments = esci.build_judgments(many_examples())
    queries = {split: set(judgments.filter(pl.col("split") == split)["query_id"]) for split in ("train", "dev", "test")}
    assert len(queries["dev"]) == 10
    assert len(queries["train"]) == 90
    assert not queries["train"] & queries["dev"]
    assert queries["test"] == set(range(100, 130))


def test_row_order_does_not_change_the_split() -> None:
    examples = many_examples()
    key = ["query_id", "product_id"]
    shuffled = examples.sample(fraction=1.0, shuffle=True, seed=1)
    assert not shuffled.equals(examples)
    assert esci.build_judgments(shuffled).sort(key).equals(esci.build_judgments(examples).sort(key))


def raw_product(product_id: str, locale: str = "us") -> dict[str, str | None]:
    return {
        "product_id": product_id,
        "product_title": "Lamp",
        "product_description": None,
        "product_bullet_point": "Bright",
        "product_brand": None,
        "product_color": "Red",
        "product_locale": locale,
    }


def test_products_are_us_only_with_missing_text_empty() -> None:
    products = esci.build_products(pl.DataFrame([raw_product("p1"), raw_product("p2", "jp")]))
    assert products.to_dicts() == [
        {"product_id": "p1", "title": "Lamp", "brand": "", "color": "Red", "bullets": "Bright", "description": ""}
    ]


def test_counts_and_wrong_counts() -> None:
    judgments = esci.build_judgments(many_examples())
    products = esci.build_products(pl.DataFrame([raw_product("p1"), raw_product("p2")]))
    counts = esci.count(judgments, products)
    assert counts["train + dev queries"] == 100
    assert counts["test judgments"] == 60
    assert counts["% products without description"] == 100
    assert counts["% test grade E"] == 100
    esci.check_counts(counts, counts)
    with pytest.raises(ValueError, match="products: 2, expected 3"):
        esci.check_counts(counts, counts | {"products": 3})


def test_check_tables() -> None:
    judgments = esci.build_judgments(many_examples())
    products = esci.build_products(pl.DataFrame([raw_product("p1"), raw_product("p2")]))
    esci.check_tables(judgments, products)
    with pytest.raises(ValueError, match="not in the products"):
        esci.check_tables(judgments, products.head(1))
    with pytest.raises(ValueError, match="duplicate product_id"):
        esci.check_tables(judgments, pl.concat([products, products]))
    with pytest.raises(ValueError, match="two splits"):
        moved = pl.when(pl.col("product_id") == "p1").then(pl.lit("test")).otherwise(pl.lit("train"))
        esci.check_tables(judgments.with_columns(split=moved), products)


def test_shared_query_texts_ignores_case() -> None:
    rows = [example(1, query="Red Lamp"), example(2, query="red lamp ", split="test"), example(3, split="test")]
    assert esci.shared_query_texts(esci.build_judgments(pl.DataFrame(rows))) == 1


def test_download_checks_the_sha256(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.write_bytes(b"invented")
    good = hashlib.sha256(b"invented").hexdigest()

    target = tmp_path / "out" / "file"
    with pytest.raises(ValueError, match="SHA-256"):
        esci.download(source.as_uri(), target, "0" * 64)
    assert list(target.parent.iterdir()) == []

    esci.download(source.as_uri(), target, good)
    assert target.read_bytes() == b"invented"

    source.unlink()  # a second call must not need the source
    esci.download(source.as_uri(), target, good)
    target.write_bytes(b"broken")
    with pytest.raises(ValueError, match="wrong SHA-256"):
        esci.download(source.as_uri(), target, good)
