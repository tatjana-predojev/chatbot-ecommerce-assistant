"""BM25 as sparse vectors for Qdrant, with the same scores as `search/bm25.py`.

A document vector holds the term weights. Qdrant adds the IDF when it searches, and a query vector only counts
the words. The word numbers come from the saved BM25 index, so two words never share a number.
"""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from search import bm25

VOCABULARY_PATH = Path("index") / "bm25_full" / "vocab.index.json"  # in the data folder


class SparseVector(NamedTuple):
    indices: list[int]
    values: list[float]


def load_vocabulary(data_dir: Path) -> dict[str, int]:
    path = data_dir / VOCABULARY_PATH
    if not path.exists():
        raise SystemExit(f"{path} does not exist. Create it with `uv run eval/retrieve.py --method bm25_full`.")
    return json.loads(path.read_text())


def document_vector(tokens: Sequence[str], vocabulary: Mapping[str, int], average_length: float) -> SparseVector:
    norm = bm25.K1 * (1 - bm25.B + bm25.B * len(tokens) / average_length)
    counts = Counter(tokens)
    return SparseVector([vocabulary[word] for word in counts], [tf / (tf + norm) for tf in counts.values()])


def query_vector(query: str, vocabulary: Mapping[str, int]) -> SparseVector:
    """How often each word occurs. Words that no product contains are left out."""
    counts = Counter(word for word in bm25.tokenize([query])[0] if word in vocabulary)
    return SparseVector([vocabulary[word] for word in counts], [float(count) for count in counts.values()])
