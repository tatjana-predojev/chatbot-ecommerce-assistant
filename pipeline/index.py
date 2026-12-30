"""Load the products into Qdrant: the demo catalogue and all US products.

Start Qdrant with `docker compose up -d`, then run `uv run pipeline/index.py`. A finished collection is skipped,
and an interrupted load continues where it stopped.
"""

import argparse
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import polars as pl
from qdrant_client import QdrantClient, models

from search import bm25, embeddings, qdrant, sparse, text

CATALOGUE, ALL_PRODUCTS = "catalogue", "all_products"
PART_SIZE = 10_000
BATCH_SIZE = 200
PARALLEL = 4
MAX_MINUTES = 120
INDEXING_THRESHOLD_KB = 10_000


def create_collection(client: QdrantClient, name: str, dimensions: int, large: bool) -> None:
    """A large collection keeps the original vectors on disk and an int8 copy in memory."""
    quantization = models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, quantile=0.99, memory=models.Memory.PINNED)
    )
    dense = models.VectorParams(
        size=dimensions,
        distance=models.Distance.COSINE,
        datatype=models.Datatype.FLOAT16,
        memory=models.Memory.COLD if large else None,
        quantization_config=quantization if large else None,
    )
    client.create_collection(
        name,
        vectors_config={qdrant.DENSE: dense},
        sparse_vectors_config={qdrant.SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        # The graph is built once, after loading.
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),
    )
    client.create_payload_index(name, "price", models.PayloadSchemaType.FLOAT)


def load_table(data_dir: Path, name: str) -> pl.DataFrame:
    """Product IDs, the columns of the product text, and the payload, in a fixed order."""
    products = pl.read_parquet(data_dir / "esci" / "products.parquet", columns=["product_id", *text.COLUMNS])
    if name == CATALOGUE:
        payload = pl.scan_parquet(data_dir / "catalogue" / "products.parquet").select(
            product_id="parent_asin",
            price="price",
            rating="average_rating",
            subcategory=pl.col("categories").list.get(1, null_on_oob=True),
        )
        products = products.join(payload.collect(), on="product_id", how="inner", validate="1:1")
    return products.sort("product_id")


def payloads(part: pl.DataFrame) -> list[dict[str, object]]:
    """The stored fields of each product, without empty ones. All products have no price, only their ID."""
    columns = ["product_id"]
    if "price" in part.columns:
        columns += ["price", "brand", "rating", "subcategory"]
    rows = part.select(columns).iter_rows(named=True)
    return [{key: value for key, value in row.items() if value not in (None, "")} for row in rows]


def average_length(table: pl.DataFrame) -> float:
    """The mean number of words of a product text."""
    parts = table.iter_slices(50_000)
    return sum(len(tokens) for part in parts for tokens in bm25.tokenize(text.product_texts(part))) / table.height


def points(
    part: pl.DataFrame, first_id: int, vectors: np.ndarray, vocabulary: dict[str, int], average: float
) -> Iterator[models.PointStruct]:
    documents = bm25.tokenize(text.product_texts(part))
    rows = zip(payloads(part), vectors, documents, strict=True)
    for row, (payload, vector, tokens) in enumerate(rows):
        words = sparse.document_vector(tokens, vocabulary, average)
        yield models.PointStruct(
            id=first_id + row,
            vector={
                qdrant.DENSE: vector.tolist(),
                qdrant.SPARSE: models.SparseVector(indices=words.indices, values=words.values),
            },
            payload=payload,
        )


def wait_until_indexed(client: QdrantClient, name: str, deadline: float) -> None:
    """Build the search graph and wait until Qdrant reports no more work, three times in a row."""
    client.update_collection(
        name, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=INDEXING_THRESHOLD_KB)
    )
    quiet = 0
    while quiet < 3:
        if time.monotonic() > deadline:
            raise SystemExit(f"{name}: indexing takes longer than {MAX_MINUTES} minutes in total")
        time.sleep(3)
        quiet = quiet + 1 if client.get_collection(name).status == models.CollectionStatus.GREEN else 0


def fill(client: QdrantClient, name: str, data_dir: Path) -> None:
    table = load_table(data_dir, name)
    stored = client.count(name).count if client.collection_exists(name) else 0
    if stored == table.height and client.get_collection(name).config.optimizer_config.indexing_threshold:
        print(f"{name}: all {stored:,} products are already loaded")
        return

    start = time.monotonic()
    deadline = start + MAX_MINUTES * 60
    model = embeddings.MODELS[embeddings.BEST_OPEN]
    if not client.collection_exists(name):
        create_collection(client, name, model.dimensions, large=name == ALL_PRODUCTS)
    vocabulary, average = sparse.load_vocabulary(data_dir), average_length(table)
    vectors = embeddings.load(data_dir / "vectors" / embeddings.BEST_OPEN / "products", table["product_id"].to_list())
    print(f"{name}: {average:.1f} words per product, ready after {time.monotonic() - start:.0f} s", flush=True)

    # Products are loaded in order, so the number of stored ones shows where to continue.
    first = stored // PART_SIZE * PART_SIZE
    loading = time.monotonic()
    for offset in range(first, table.height, PART_SIZE):
        part = table.slice(offset, PART_SIZE)
        batch = points(part, offset, vectors[offset : offset + part.height], vocabulary, average)
        client.upload_points(name, batch, batch_size=BATCH_SIZE, parallel=PARALLEL, wait=True)
        done = offset + part.height
        minutes = (time.monotonic() - loading) / 60
        left = minutes / (done - first) * (table.height - done)
        print(f"{name}: {done:,} of {table.height:,}, {minutes:.1f} min, about {left:.0f} min left", flush=True)
        if time.monotonic() > deadline:
            raise SystemExit(f"{name}: loading takes longer than {MAX_MINUTES} minutes")

    wait_until_indexed(client, name, deadline)
    info = client.get_collection(name)
    if (count := client.count(name).count) != table.height:
        raise SystemExit(f"{name} has {count:,} products, expected {table.height:,}")
    print(
        f"{name}: finished after {(time.monotonic() - start) / 60:.1f} min, "
        f"{info.indexed_vectors_count:,} indexed vectors in {info.segments_count} segments"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", choices=[CATALOGUE, ALL_PRODUCTS], help="load only this one")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    client = qdrant.connect()
    for name in [args.collection] if args.collection else [CATALOGUE, ALL_PRODUCTS]:
        fill(client, name, args.data_dir)


if __name__ == "__main__":
    main()
