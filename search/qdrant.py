"""Hybrid and dense search in Qdrant."""

import time
from collections.abc import Sequence

from grpc import RpcError
from qdrant_client import QdrantClient, models

from search import fusion
from search.sparse import SparseVector

DENSE, SPARSE = "dense", "bm25"
PREFETCH = 100
# The int8 vectors find this many times more candidates than needed, and the original vectors sort them again.
OVERSAMPLING = 3.0
# Candidates kept while following the graph. Chosen on dev over all US products: the smallest of 64, 128 and 256
# that finds at least 95% of the exact top 10 (95.8%, against 92.6% for 128). It takes 2 ms longer than 64.
HNSW_EF = 256


def connect(host: str = "localhost", wait_seconds: float = 60) -> QdrantClient:
    """Connect, and wait for Qdrant if it is still starting."""
    client = QdrantClient(host=host, prefer_grpc=True, timeout=120)
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            client.get_collections()
            return client
        except RpcError as error:
            if time.monotonic() > deadline:
                raise SystemExit("Qdrant does not answer. Start it with `docker compose up -d`.") from error
            time.sleep(1)


def _params(hnsw_ef: int) -> models.SearchParams:
    quantization = models.QuantizationSearchParams(rescore=True, oversampling=OVERSAMPLING)
    return models.SearchParams(hnsw_ef=hnsw_ef, quantization=quantization)


def _results(response: models.QueryResponse) -> list[tuple[str, float]]:
    return [(point.payload["product_id"], point.score) for point in response.points]


def dense_search(
    client: QdrantClient, collection: str, dense: Sequence[float], limit: int, hnsw_ef: int = HNSW_EF
) -> list[tuple[str, float]]:
    response = client.query_points(
        collection,
        query=list(dense),
        using=DENSE,
        limit=limit,
        search_params=_params(hnsw_ef),
        with_payload=["product_id"],
    )
    return _results(response)


def sparse_search(client: QdrantClient, collection: str, sparse: SparseVector, limit: int) -> list[tuple[str, float]]:
    """BM25 search."""
    query = models.SparseVector(indices=sparse.indices, values=sparse.values)
    return _results(
        client.query_points(collection, query=query, using=SPARSE, limit=limit, with_payload=["product_id"])
    )


def hybrid_search(
    client: QdrantClient,
    collection: str,
    dense: Sequence[float],
    sparse: SparseVector,
    limit: int,
    max_price: float | None = None,
    hnsw_ef: int = HNSW_EF,
    k: int = fusion.K,
    weights: tuple[float, float] = (fusion.BM25_WEIGHT, fusion.EMBEDDING_WEIGHT),
) -> list[tuple[str, float]]:
    """The product IDs and fused scores, best first. `weights` are for BM25 and the embeddings, in this order."""
    query_filter = None
    if max_price is not None:
        # Qdrant applies the filter of the main query to both prefetches as well.
        query_filter = models.Filter(must=[models.FieldCondition(key="price", range=models.Range(lte=max_price))])
    response = client.query_points(
        collection,
        prefetch=[
            models.Prefetch(
                query=models.SparseVector(indices=sparse.indices, values=sparse.values), using=SPARSE, limit=PREFETCH
            ),
            models.Prefetch(query=list(dense), using=DENSE, limit=PREFETCH, params=_params(hnsw_ef)),
        ],
        query=models.RrfQuery(rrf=models.Rrf(k=k, weights=list(weights))),
        query_filter=query_filter,
        limit=limit,
        with_payload=["product_id"],
    )
    return _results(response)
