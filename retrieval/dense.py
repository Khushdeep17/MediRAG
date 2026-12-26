"""Dense FAISS semantic retrieval and artifact integrity checks."""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Any

import faiss
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from rag.config import (
    BGE_QUERY_INSTRUCTION,
    CHUNKS_PATH,
    DEFAULT_RETRIEVAL_TOP_K,
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    IDS_PATH,
    MANIFEST_PATH,
    MAX_EMBED_TOKENS,
    POOLING,
)
from rag.security import (
    MAX_INDEX_BYTES,
    MAX_TEXT_BYTES,
    PROJECT_ROOT,
    ArtifactValidationError,
    resolve_safe_path,
    validate_query,
    validate_top_k,
)

# ===================================================
# CONFIG
# ===================================================

MODEL_NAME = EMBEDDING_MODEL
INDEX_PATH = FAISS_INDEX_PATH
DEFAULT_TOP_K = DEFAULT_RETRIEVAL_TOP_K

_LOCK = threading.Lock()
_STATE: dict[str, Any] | None = None


def _hash_ids(id_map: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(str(cid) for cid in id_map)).encode("utf-8")).hexdigest()


def validate_dense_artifacts(
    index: Any,
    chunks: Any,
    id_map: Any,
    manifest: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Validate structural integrity and alignment across FAISS index, id_map, chunks, and manifest."""
    if not isinstance(chunks, list) or not chunks:
        raise ArtifactValidationError("Chunks JSON must be a non-empty list.")
    if not isinstance(id_map, list) or not id_map:
        raise ArtifactValidationError("ID mapping JSON must be a non-empty list.")

    ntotal = getattr(index, "ntotal", 0)
    dim = getattr(index, "d", 0)
    if ntotal <= 0 or dim <= 0:
        raise ArtifactValidationError(f"Invalid FAISS index dimensions: ntotal={ntotal}, d={dim}.")
    if ntotal != len(id_map):
        raise ArtifactValidationError(
            f"FAISS index count ({ntotal}) does not match id_map length ({len(id_map)})."
        )

    chunk_lookup: dict[str, dict[str, Any]] = {}
    required_keys = {"chunk_id", "chapter_number", "chapter_title", "content"}
    for idx, chunk in enumerate(chunks):
        if not isinstance(chunk, dict) or not required_keys.issubset(chunk.keys()):
            raise ArtifactValidationError(f"Chunk at index {idx} is missing required fields.")
        cid = str(chunk["chunk_id"])
        if cid in chunk_lookup:
            raise ArtifactValidationError(
                f"Duplicate chunk_id '{cid}' detected in chunks JSON. Rebuild index via Kaggle."
            )
        chunk_lookup[cid] = chunk

    if len(id_map) != len({str(cid) for cid in id_map}):
        raise ArtifactValidationError("Duplicate IDs detected in id_map JSON.")

    missing_ids = [cid for cid in id_map if str(cid) not in chunk_lookup]
    if missing_ids:
        raise ArtifactValidationError(
            f"{len(missing_ids)} indexed IDs are missing from chunk metadata."
        )

    if manifest is not None:
        expected_count = int(manifest.get("chunk_count", -1))
        expected_dim = int(manifest.get("embedding_dim", -1))
        expected_hash = str(manifest.get("chunk_ids_hash", ""))
        if expected_count != ntotal:
            raise ArtifactValidationError(
                f"Manifest chunk_count ({expected_count}) != FAISS ntotal ({ntotal})."
            )
        if expected_dim > 0 and expected_dim != dim:
            raise ArtifactValidationError(
                f"Manifest embedding_dim ({expected_dim}) != FAISS dim ({dim})."
            )
        actual_hash = _hash_ids([str(cid) for cid in id_map])
        if expected_hash and expected_hash != actual_hash:
            raise ArtifactValidationError(
                "Manifest chunk_ids_hash mismatch. Re-extract index zip or rebuild index."
            )
        manifest_pooling = manifest.get("pooling")
        if manifest_pooling is not None and str(manifest_pooling) != POOLING:
            raise ArtifactValidationError(
                f"Manifest pooling '{manifest_pooling}' does not match runtime pooling '{POOLING}'. "
                "Rebuild index via Kaggle notebook."
            )

    return chunk_lookup


def artifacts_present() -> bool:
    """Return True if core FAISS, chunks, and id_map files exist on disk."""
    return INDEX_PATH.is_file() and CHUNKS_PATH.is_file() and IDS_PATH.is_file()


def verify_local_artifacts() -> dict[str, Any]:
    """Validate local index/chunks/ids/manifest artifacts without loading the transformer model."""
    safe_index_path = resolve_safe_path(
        INDEX_PATH,
        PROJECT_ROOT,
        must_exist=True,
        max_bytes=MAX_INDEX_BYTES,
        expected_suffixes=(".index",),
    )
    safe_chunks_path = resolve_safe_path(
        CHUNKS_PATH,
        PROJECT_ROOT,
        must_exist=True,
        max_bytes=MAX_TEXT_BYTES,
        expected_suffixes=(".json",),
    )
    safe_ids_path = resolve_safe_path(
        IDS_PATH,
        PROJECT_ROOT,
        must_exist=True,
        max_bytes=MAX_TEXT_BYTES,
        expected_suffixes=(".json",),
    )

    manifest: dict[str, Any] | None = None
    if MANIFEST_PATH.exists():
        safe_manifest_path = resolve_safe_path(
            MANIFEST_PATH,
            PROJECT_ROOT,
            must_exist=True,
            max_bytes=MAX_TEXT_BYTES,
            expected_suffixes=(".json",),
        )
        manifest = json.loads(safe_manifest_path.read_text(encoding="utf-8"))

    index = faiss.read_index(str(safe_index_path))
    chunks = json.loads(safe_chunks_path.read_text(encoding="utf-8"))
    id_map = json.loads(safe_ids_path.read_text(encoding="utf-8"))

    validate_dense_artifacts(index, chunks, id_map, manifest=manifest)
    return {
        "ntotal": int(index.ntotal),
        "dim": int(index.d),
        "chunks": len(chunks),
        "ids": len(id_map),
        "manifest_verified": manifest is not None,
    }


def _load_dense_state() -> dict[str, Any]:
    """Load and validate tokenizer, transformer model, FAISS index, and chunk metadata."""
    global _STATE
    if _STATE is not None:
        return _STATE

    with _LOCK:
        if _STATE is not None:
            return _STATE

        safe_index_path = resolve_safe_path(
            INDEX_PATH,
            PROJECT_ROOT,
            must_exist=True,
            max_bytes=MAX_INDEX_BYTES,
            expected_suffixes=(".index",),
        )
        safe_chunks_path = resolve_safe_path(
            CHUNKS_PATH,
            PROJECT_ROOT,
            must_exist=True,
            max_bytes=MAX_TEXT_BYTES,
            expected_suffixes=(".json",),
        )
        safe_ids_path = resolve_safe_path(
            IDS_PATH,
            PROJECT_ROOT,
            must_exist=True,
            max_bytes=MAX_TEXT_BYTES,
            expected_suffixes=(".json",),
        )

        manifest: dict[str, Any] | None = None
        if MANIFEST_PATH.exists():
            safe_manifest_path = resolve_safe_path(
                MANIFEST_PATH,
                PROJECT_ROOT,
                must_exist=True,
                max_bytes=MAX_TEXT_BYTES,
                expected_suffixes=(".json",),
            )
            manifest = json.loads(safe_manifest_path.read_text(encoding="utf-8"))

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🔍 Loading dense model [{MODEL_NAME}] on {device}...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=False)
        model = AutoModel.from_pretrained(
            MODEL_NAME,
            dtype=torch.float32,
            trust_remote_code=False,
        )
        model.to(device)
        model.eval()
        print("✅ Dense model loaded.")

        print("📦 Loading FAISS index...")
        index = faiss.read_index(str(safe_index_path))

        print("📄 Loading chunks + id mapping...")
        chunks = json.loads(safe_chunks_path.read_text(encoding="utf-8"))
        id_map = json.loads(safe_ids_path.read_text(encoding="utf-8"))

        chunk_lookup = validate_dense_artifacts(index, chunks, id_map, manifest=manifest)
        print(f"📊 Total indexed vectors: {index.ntotal}")

        _STATE = {
            "tokenizer": tokenizer,
            "model": model,
            "device": device,
            "index": index,
            "id_map": [str(cid) for cid in id_map],
            "chunk_lookup": chunk_lookup,
        }
        return _STATE


# ===================================================
# EMBEDDING UTILITIES
# ===================================================


def cls_pooling(model_output: Any) -> torch.Tensor:
    """Extract the [CLS] token embedding (official pooling for BAAI/bge-*-en-v1.5)."""
    return model_output.last_hidden_state[:, 0]


def encode_query(query: str) -> np.ndarray:
    """Encode a validated query string into an L2-normalized BGE embedding vector."""
    validated_query = validate_query(query)
    state = _load_dense_state()
    tokenizer = state["tokenizer"]
    model = state["model"]
    device = state["device"]

    prefixed = BGE_QUERY_INSTRUCTION + validated_query

    inputs = tokenizer(
        prefixed,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_EMBED_TOKENS,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        embeddings = cls_pooling(outputs)

    vec = embeddings.cpu().numpy().astype("float32")
    faiss.normalize_L2(vec)
    return vec


# ===================================================
# DENSE SEARCH
# ===================================================


def dense_search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    return_results: bool = False,
) -> list[dict[str, Any]]:
    """Run dense FAISS retrieval for a validated query."""
    validated_query = validate_query(query)
    validated_k = validate_top_k(top_k)

    state = _load_dense_state()
    index = state["index"]
    id_map: list[str] = state["id_map"]
    chunk_lookup: dict[str, dict[str, Any]] = state["chunk_lookup"]

    effective_k = min(validated_k, index.ntotal)
    query_vec = encode_query(validated_query)
    scores, indices = index.search(query_vec, effective_k)

    results: list[dict[str, Any]] = []
    for faiss_idx, score in zip(indices[0], scores[0], strict=True):
        idx_int = int(faiss_idx)
        # FAISS returns -1 when fewer than k neighbors exist; never index id_map[-1].
        if idx_int < 0 or idx_int >= len(id_map):
            continue

        chunk_id = id_map[idx_int]
        chunk = chunk_lookup[chunk_id]

        results.append(
            {
                "rank": len(results) + 1,
                "chunk_id": chunk_id,
                "chapter_number": chunk["chapter_number"],
                "chapter_title": chunk["chapter_title"],
                "content": chunk["content"],
                "score": float(score),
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
