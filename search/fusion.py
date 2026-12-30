"""Weighted reciprocal rank fusion (RRF): merges several rankings into one."""

from collections.abc import Sequence

# Chosen on dev by nDCG, before scoring test, from k 10 and 60 and embedding weights 1, 2, 3 and 5. On the graded
# products the best hybrid is worse than BGE-M3 alone (nDCG 0.8340 against 0.8449), but over the whole catalogue it
# finds more: Recall@100 is 0.536 against 0.490. So it is a way to find candidates, not to sort them.
K = 10
BM25_WEIGHT = 1
EMBEDDING_WEIGHT = 1


def rrf(rankings: Sequence[Sequence[str]], weights: Sequence[float], k: int) -> dict[str, float]:
    """The fused score of every product that is in at least one ranking. The rankings are best first.

    This is the formula of Qdrant, with ranks starting at 1, and not the textbook form `weight / (k + rank)`.
    A higher weight makes the scores of a ranking fall more slowly. This favours products that only this ranking
    found, but among products that are in all rankings its order counts less.
    """
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, product_id in enumerate(ranking, start=1):
            scores[product_id] = scores.get(product_id, 0.0) + 1 / (k - 1 + rank / weight)
    return scores
