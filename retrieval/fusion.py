"""Hybrid Dense + Sparse Reciprocal Rank Fusion (RRF) search."""

from __future__ import annotations

from typing import Any

from rag.config import DEFAULT_ALPHA, DEFAULT_RETRIEVAL_TOP_K
from rag.security import MAX_TOP_K, validate_alpha, validate_query, validate_top_k
from retrieval.dense import dense_search
from retrieval.sparse import sparse_search

DEFAULT_TOP_K = DEFAULT_RETRIEVAL_TOP_K
RRF_K = 60


def hybrid_search(
    query: str,
    alpha: float = DEFAULT_ALPHA,
    top_k: int = DEFAULT_TOP_K,
    return_results: bool = False,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    """Fuse dense FAISS and sparse BM25 rankings using weighted RRF."""
    validated_query = validate_query(query)
    validated_alpha = validate_alpha(alpha)
    validated_k = validate_top_k(top_k)

    candidate_k = min(max(validated_k * 2, 20), MAX_TOP_K)

    dense_results = dense_search(validated_query, top_k=candidate_k, return_results=True)
    sparse_results = sparse_search(validated_query, top_k=candidate_k, return_results=True)

    fusion_scores: dict[str, float] = {}

    for rank, item in enumerate(dense_results, start=1):
        chunk_id = str(item["chunk_id"])
        fusion_scores[chunk_id] = fusion_scores.get(chunk_id, 0.0) + validated_alpha * (
            1 / (RRF_K + rank)
        )

    for rank, item in enumerate(sparse_results, start=1):
        chunk_id = str(item["chunk_id"])
        fusion_scores[chunk_id] = fusion_scores.get(chunk_id, 0.0) + (1 - validated_alpha) * (
            1 / (RRF_K + rank)
        )

    ranked_chunk_ids = sorted(
        fusion_scores.items(),
        key=lambda x: x[1],
        reverse=True,
    )[:validated_k]

    final_results: list[dict[str, Any]] = []
    dense_lookup = {str(r["chunk_id"]): r for r in dense_results}
    sparse_lookup = {str(r["chunk_id"]): r for r in sparse_results}

    for rank, (chunk_id, fusion_score) in enumerate(ranked_chunk_ids, start=1):
        base = dense_lookup[chunk_id] if chunk_id in dense_lookup else sparse_lookup[chunk_id]
        final_results.append(
            {
                "rank": rank,
                "chunk_id": chunk_id,
                "chapter_number": base["chapter_number"],
                "chapter_title": base["chapter_title"],
                "content": base["content"],
                "score": float(fusion_score),
            }
        )

    if verbose:
        print(
            f"Hybrid search retrieved {len(final_results)} chunks "
            f"(dense={len(dense_results)}, sparse={len(sparse_results)}, alpha={validated_alpha})."
        )

    if return_results:
        return final_results

    print("\n🔎 Query:", validated_query)
    print("=" * 70)
    for r in final_results:
        preview = str(r["content"])[:300].replace("\n", " ")
        print(f"\nRank {r['rank']}")
        print(f"Fusion Score: {r['score']:.6f}")
        print(f"Chapter: {r['chapter_number']} - {r['chapter_title']}")
        print(f"Preview: {preview}...")

    return final_results
