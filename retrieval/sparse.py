"""Sparse BM25 lexical retrieval over Merck Manual chunks."""

from __future__ import annotations

import json
import logging
import re
import threading
from typing import Any

import nltk
import numpy as np
from nltk.corpus import stopwords
from rank_bm25 import BM25Okapi

from rag.config import CHUNKS_PATH, DEFAULT_RETRIEVAL_TOP_K
from rag.security import (
    MAX_TEXT_BYTES,
    PROJECT_ROOT,
    ArtifactValidationError,
    resolve_safe_path,
    validate_query,
    validate_top_k,
)

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = DEFAULT_RETRIEVAL_TOP_K

_FALLBACK_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)

_LOCK = threading.Lock()
_STOPWORDS: set[str] | None = None
_STATE: dict[str, Any] | None = None


def _get_stopwords() -> set[str]:
    """Load English stopwords cleanly, downloading or falling back safely if absent."""
    global _STOPWORDS
    if _STOPWORDS is not None:
        return _STOPWORDS

    try:
        _STOPWORDS = set(stopwords.words("english"))
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
            _STOPWORDS = set(stopwords.words("english"))
        except (LookupError, OSError) as exc:
            logger.warning("Failed to load NLTK stopwords (%s); using fallback set.", exc)
            _STOPWORDS = set(_FALLBACK_STOPWORDS)
    return _STOPWORDS


def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, and filter English stopwords."""
    sw = _get_stopwords()
    cleaned = text.lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    tokens = cleaned.split()
    return [t for t in tokens if t not in sw]


def validate_sparse_chunks(chunks: Any) -> list[dict[str, Any]]:
    """Validate structure of loaded chunks before building BM25 index."""
    if not isinstance(chunks, list) or not chunks:
        raise ArtifactValidationError("Chunks JSON must be a non-empty list.")
    required_keys = {"chunk_id", "chapter_number", "chapter_title", "content"}
    for idx, chunk in enumerate(chunks):
        if not isinstance(chunk, dict) or not required_keys.issubset(chunk.keys()):
            raise ArtifactValidationError(f"Chunk at index {idx} is missing required fields.")
    return chunks


def _load_sparse_state() -> dict[str, Any]:
    """Load chunks safely and construct BM25 index once."""
    global _STATE
    if _STATE is not None:
        return _STATE

    with _LOCK:
        if _STATE is not None:
            return _STATE

        safe_chunks_path = resolve_safe_path(
            CHUNKS_PATH,
            PROJECT_ROOT,
            must_exist=True,
            max_bytes=MAX_TEXT_BYTES,
            expected_suffixes=(".json",),
        )

        print("📄 Loading chunks...")
        raw_chunks = json.loads(safe_chunks_path.read_text(encoding="utf-8"))
        chunks = validate_sparse_chunks(raw_chunks)
        documents = [str(chunk["content"]) for chunk in chunks]

        print("🧠 Tokenizing corpus...")
        tokenized_corpus = [tokenize(doc) for doc in documents]

        print("🏗 Building BM25 index...")
        bm25 = BM25Okapi(tokenized_corpus)
        print("✅ BM25 ready.")

        _STATE = {"chunks": chunks, "bm25": bm25}
        return _STATE


def sparse_search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    return_results: bool = False,
) -> list[dict[str, Any]]:
    """Run sparse BM25 retrieval for a validated query."""
    validated_query = validate_query(query)
    validated_k = validate_top_k(top_k)

    tokenized_query = tokenize(validated_query)
    if not tokenized_query:
        return []

    state = _load_sparse_state()
    chunks: list[dict[str, Any]] = state["chunks"]
    bm25: BM25Okapi = state["bm25"]

    scores = bm25.get_scores(tokenized_query)
    effective_k = min(validated_k, len(chunks))
    top_indices = np.argsort(scores)[::-1][:effective_k]

    results: list[dict[str, Any]] = []
    for rank, idx in enumerate(top_indices, start=1):
        chunk = chunks[int(idx)]
        results.append(
            {
                "rank": rank,
                "chunk_id": chunk["chunk_id"],
                "chapter_number": chunk["chapter_number"],
                "chapter_title": chunk["chapter_title"],
                "content": chunk["content"],
                "score": float(scores[idx]),
            }
        )

    if return_results:
        return results

    print("\n🔎 Query:", validated_query)
    print("=" * 70)
    for r in results:
        preview = str(r["content"])[:300].replace("\n", " ")
        print(f"\nRank {r['rank']}")
        print(f"Score: {r['score']:.4f}")
        print(f"Chapter: {r['chapter_number']} - {r['chapter_title']}")
        print(f"Preview: {preview}...")

    return results
