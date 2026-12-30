"""The product text that every embedding model and reranker reads."""

import polars as pl

from search import bm25

COLUMNS = bm25.INPUTS["bm25_full"]
# Tokens, counted by the tokenizer of each model, which also does the cutting.
MAX_LENGTH = 256


def product_texts(products: pl.DataFrame) -> list[str]:
    """Title, brand, color and bullets of each product, joined as in `bm25_full`."""
    return bm25.join_columns(products, COLUMNS)
