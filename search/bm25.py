"""BM25 keyword search over all US products."""

import json
import shutil
from collections.abc import Sequence
from pathlib import Path

import bm25s
import numpy as np
import polars as pl

# Method name -> the product columns that are searched. `bm25_full` was chosen on dev, before scoring test:
# its nDCG is 0.8146 against 0.8127, but the 95% interval of the difference includes 0 (-0.002 to 0.006).
INPUTS = {
    "bm25_title": ["title"],
    "bm25_full": ["title", "brand", "color", "bullets"],
}
K1 = 1.2
B = 0.75


def tokenize(texts: Sequence[str]) -> list[list[str]]:
    """Lowercased words of two or more characters, with no stemming and no stop words."""
    return bm25s.tokenize(list(texts), stopwords=None, return_ids=False, show_progress=False)


def join_columns(products: pl.DataFrame, columns: Sequence[str]) -> list[str]:
    return products.select(pl.concat_str(columns, separator=" ")).to_series().to_list()


class BM25Index:
    """A BM25 index together with the product ID of every row."""

    def __init__(self, bm25: bm25s.BM25, product_ids: Sequence[str]) -> None:
        self.bm25 = bm25
        self.product_ids = np.asarray(product_ids, dtype=object)
        self._row = {product_id: row for row, product_id in enumerate(product_ids)}

    @classmethod
    def build(cls, texts: Sequence[str], product_ids: Sequence[str]) -> "BM25Index":
        # Token IDs instead of words keep the memory small.
        tokens = bm25s.tokenize(list(texts), stopwords=None, show_progress=False)
        bm25 = bm25s.BM25(k1=K1, b=B, method="lucene")
        bm25.index(tokens, show_progress=False)
        return cls(bm25, product_ids)

    def _scores(self, query: str) -> np.ndarray:
        """The score of every product in the catalogue."""
        known = [token for token in tokenize([query])[0] if token in self.bm25.vocab_dict]
        if not known:
            return np.zeros(len(self.product_ids), dtype=np.float32)
        return self.bm25.get_scores(known)

    def score(self, query: str, product_ids: Sequence[str]) -> list[float]:
        """The scores of the given products, in the same order."""
        rows = [self._row[product_id] for product_id in product_ids]
        return self._scores(query)[rows].tolist()

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """The best `k` products, best first. Products that share no word with the query are left out."""
        scores = self._scores(query)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(self.product_ids[row], float(scores[row])) for row in top if scores[row] > 0]


def settings(method: str, product_count: int) -> dict[str, object]:
    return {
        "columns": INPUTS[method],
        "k1": K1,
        "b": B,
        "products": product_count,
        "bm25s": bm25s.__version__,
    }


def load_index(method: str, products_path: Path, index_dir: Path) -> BM25Index:
    """Load the saved index of a method, or build and save it the first time."""
    folder = index_dir / method
    product_count = pl.scan_parquet(products_path).select(pl.len()).collect().item()
    expected = settings(method, product_count)

    if not folder.exists():
        print(f"{method}: building the index over {product_count:,} products")
        products = pl.read_parquet(products_path, columns=["product_id", *INPUTS[method]])
        index = BM25Index.build(join_columns(products, INPUTS[method]), products["product_id"].to_list())
        # Save to a temporary folder first, so that an interrupted run leaves no broken index.
        temporary = index_dir / f"{method}.tmp"
        shutil.rmtree(temporary, ignore_errors=True)
        temporary.mkdir(parents=True)
        index.bm25.save(temporary, show_progress=False)
        products.select("product_id").write_parquet(temporary / "product_ids.parquet")
        (temporary / "settings.json").write_text(json.dumps(expected))
        temporary.rename(folder)

    if (saved := json.loads((folder / "settings.json").read_text())) != expected:
        raise ValueError(f"{folder} was built with {saved}, expected {expected}. Delete it to build it again.")
    bm25 = bm25s.BM25.load(folder, mmap=True, show_progress=False)
    return BM25Index(bm25, pl.read_parquet(folder / "product_ids.parquet")["product_id"].to_list())
