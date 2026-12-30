"""The embedding models, and the store that keeps their vectors on disk.

`data/vectors/<model>/` has a folder `products` and a folder `queries`. Each holds numbered parts, and a part
has IDs and their vectors. New parts are only ever added, so an interrupted job continues where it stopped.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from search import text


class Model(NamedTuple):
    repo: str
    revision: str  # empty for OpenAI, which has no revisions
    dimensions: int
    query_instruction: str = ""  # only for queries, never for products
    padding_side: str = "right"


MODELS = {
    "bge_m3": Model("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", 1024),
    "qwen3_emb": Model(
        "Qwen/Qwen3-Embedding-0.6B",
        "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        1024,
        "Instruct: Given a shopping search query, retrieve products that match the query\nQuery:",
        "left",
    ),
    "openai_small": Model("text-embedding-3-small", "", 1536),
}
# The model used for search, chosen on dev, before scoring test: its nDCG is 0.8449 against 0.8374 for
# `qwen3_emb` (95% interval of the difference: 0.003 to 0.012), and it is about 2.5 times faster on the L4.
# `openai_small` is slightly better (0.8505, interval 0.001 to 0.010) but not on home and kitchen queries, and
# it would need a paid API call for every search.
BEST_OPEN = "bge_m3"


def settings(name: str) -> dict[str, object]:
    """Everything that changes the vectors. Vectors made with other settings must not be mixed."""
    return {**MODELS[name]._asdict(), "columns": text.COLUMNS, "max_length": text.MAX_LENGTH}


def check_settings(folder: Path, expected: dict[str, object]) -> None:
    """Save the settings the first time. After that, stop if the stored vectors were made with others."""
    path = folder / "settings.json"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(expected, indent=2))
    if (saved := json.loads(path.read_text())) != expected:
        raise ValueError(f"{folder} was built with {saved}, expected {expected}. Delete it to build it again.")


def normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not (np.isfinite(lengths).all() and (lengths > 0).all()):
        raise ValueError("a vector is zero or not finite")
    return vectors / lengths


def _parts(folder: Path) -> list[Path]:
    return sorted(folder.glob("part-*.npz"))


def save_part(folder: Path, ids: Sequence[str], vectors: np.ndarray) -> None:
    """Add one part, through a temporary file, so that an interrupted run leaves no broken part."""
    if len(ids) != len(vectors):
        raise ValueError(f"{len(ids)} IDs but {len(vectors)} vectors")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"part-{len(_parts(folder)):05}.npz"
    temporary = folder / "tmp.npz"
    np.savez(temporary, ids=np.asarray(ids, dtype=str), vectors=normalise(vectors).astype(np.float16))
    temporary.replace(path)


def stored_ids(folder: Path) -> list[str]:
    ids: list[str] = []
    for path in _parts(folder):
        with np.load(path) as part:
            ids.extend(part["ids"].tolist())
    return ids


def load(folder: Path, ids: Sequence[str]) -> np.ndarray:
    """The `float16` vectors of the given IDs, in the same order."""
    wanted: dict[str, list[int]] = {}
    for row, key in enumerate(ids):
        wanted.setdefault(key, []).append(row)
    result: np.ndarray | None = None
    found: set[str] = set()
    for path in _parts(folder):
        with np.load(path) as part:
            pairs = [(row, source) for source, key in enumerate(part["ids"].tolist()) for row in wanted.get(key, ())]
            if not pairs:
                continue
            vectors = part["vectors"]
        if result is None:
            result = np.empty((len(ids), vectors.shape[1]), dtype=np.float16)
        rows, sources = map(list, zip(*pairs, strict=True))
        result[rows] = vectors[sources]
        found.update(ids[row] for row in rows)
    if missing := len(wanted) - len(found):
        raise ValueError(f"{missing:,} of {len(wanted):,} IDs have no vector in {folder}")
    if result is None:
        raise ValueError("no IDs were given")
    return result


def search_exact(folder: Path, queries: np.ndarray, k: int) -> list[list[tuple[str, float]]]:
    """The `k` stored products with the highest cosine similarity to each query, best first.

    Compares every query with every product, one part at a time, so that memory stays small.
    """
    queries = normalise(queries)
    rows = np.arange(len(queries))[:, None]
    best_scores = np.empty((len(queries), 0), dtype=np.float32)
    best_ids = np.empty((len(queries), 0), dtype=object)
    for path in _parts(folder):
        with np.load(path) as part:
            ids, vectors = part["ids"].astype(object), normalise(part["vectors"])
        scores = queries @ vectors.T
        top = np.argpartition(-scores, min(k, len(ids)) - 1, axis=1)[:, :k]
        best_scores = np.hstack([best_scores, scores[rows, top]])
        best_ids = np.hstack([best_ids, ids[top]])
        order = np.argsort(-best_scores, axis=1, kind="stable")[:, :k]
        best_scores, best_ids = best_scores[rows, order], best_ids[rows, order]
    return [list(zip(i, s, strict=True)) for i, s in zip(best_ids.tolist(), best_scores.tolist(), strict=True)]
