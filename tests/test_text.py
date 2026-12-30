import polars as pl

from search import bm25, text


def test_product_text_is_the_text_of_bm25_full() -> None:
    products = pl.DataFrame(
        {
            "product_id": ["p1", "p2"],
            "title": ["Red lamp", "Chair"],
            "brand": ["Lumo", ""],
            "color": ["Red", "Blue"],
            "bullets": ["Bright\nSmall", "Soft"],
            "description": ["not used", "not used"],
        }
    )
    assert text.product_texts(products) == ["Red lamp Lumo Red Bright\nSmall", "Chair  Blue Soft"]
    assert text.product_texts(products) == bm25.join_columns(products, bm25.INPUTS["bm25_full"])
