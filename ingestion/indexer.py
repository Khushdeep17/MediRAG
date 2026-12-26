"""Build L2-normalized BGE dense embeddings, FAISS IndexFlatIP, and manifest."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from rag.config import (
    BGE_QUERY_INSTRUCTION,
    CHUNK_SIZE,
    CHUNKS_PATH,
    EMBEDDING_MODEL,
    EMBEDDINGS_DIR,
    EMBEDDINGS_PATH,
    FAISS_INDEX_PATH,
    IDS_PATH,
    INDEX_DIR,
    MANIFEST_PATH,
    MAX_EMBED_TOKENS,
    OVERLAP,
    PASSAGE_PREFIX,
    POOLING,
)
from rag.security import (
    MAX_TEXT_BYTES,
    PROJECT_ROOT,
    ArtifactValidationError,
    resolve_safe_path,
)
from retrieval.dense import cls_pooling

MODEL_NAME = EMBEDDING_MODEL

__all__ = [
    "CHUNKS_PATH",
    "EMBEDDINGS_DIR",
    "EMBEDDINGS_PATH",
    "FAISS_INDEX_PATH",
    "IDS_PATH",
    "INDEX_DIR",
    "MANIFEST_PATH",
    "MODEL_NAME",
    "build_dense_index",
    "compute_chunk_ids_hash",
    "embed_batch",
    "load_model",
]


def load_model(
    model_name: str = MODEL_NAME,
    device: str | None = None,
) -> tuple[Any, Any, str]:
    """Load BGE tokenizer and model with remote code execution disabled."""
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔍 Loading tokenizer and model [{model_name}] on {resolved_device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    model = AutoModel.from_pretrained(
        model_name,
        dtype=torch.float32,
        trust_remote_code=False,
    )
    model.to(resolved_device)
    model.eval()
    print("✅ Model loaded.")
    return tokenizer, model, resolved_device


def embed_batch(
    texts: list[str],
    tokenizer: Any,
    model: Any,
    device: str = "cpu",
) -> tuple[np.ndarray, int]:
    """Encode a batch of passage strings into float32 CLS-pooled embeddings.

    Returns ``(embeddings_array, truncated_count)``.
    """
    untruncated = tokenizer(
        texts,
        padding=False,
        truncation=False,
        add_special_tokens=True,
    )
    truncated_count = sum(
        1 for ids in untruncated["input_ids"] if len(ids) > MAX_EMBED_TOKENS
    )

    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_EMBED_TOKENS,
        return_tensors="pt",
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        output = model(**encoded)

    embeddings = cls_pooling(output)
    return embeddings.cpu().numpy(), truncated_count


def compute_chunk_ids_hash(chunk_ids: list[str]) -> str:
    """Compute a deterministic SHA-256 fingerprint over sorted chunk IDs."""
    return hashlib.sha256("\n".join(sorted(chunk_ids)).encode("utf-8")).hexdigest()


def build_dense_index(
    chunks_path: Path = CHUNKS_PATH,
    embeddings_path: Path = EMBEDDINGS_PATH,
    ids_path: Path = IDS_PATH,
    faiss_index_path: Path = FAISS_INDEX_PATH,
    manifest_path: Path = MANIFEST_PATH,
    model_name: str = MODEL_NAME,
    device: str | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Validate chunks, compute BGE embeddings, and write FAISS + manifest artifacts."""
    safe_chunks = resolve_safe_path(
        chunks_path,
        PROJECT_ROOT,
        must_exist=True,
        max_bytes=MAX_TEXT_BYTES,
        expected_suffixes=(".json",),
    )
    safe_embeddings = resolve_safe_path(embeddings_path, PROJECT_ROOT, expected_suffixes=(".npy",))
    safe_ids = resolve_safe_path(ids_path, PROJECT_ROOT, expected_suffixes=(".json",))
    safe_faiss = resolve_safe_path(faiss_index_path, PROJECT_ROOT, expected_suffixes=(".index",))
    safe_manifest = resolve_safe_path(manifest_path, PROJECT_ROOT, expected_suffixes=(".json",))

    safe_embeddings.parent.mkdir(parents=True, exist_ok=True)
    safe_ids.parent.mkdir(parents=True, exist_ok=True)
    safe_faiss.parent.mkdir(parents=True, exist_ok=True)
    safe_manifest.parent.mkdir(parents=True, exist_ok=True)

    print("📘 Loading chunks...")
    with open(safe_chunks, encoding="utf-8") as f:
        chunks = json.load(f)

    if not isinstance(chunks, list) or not chunks:
        raise ArtifactValidationError("Chunks input must be a non-empty JSON list.")

    raw_ids = [str(c["chunk_id"]) for c in chunks]
    if len(raw_ids) != len(set(raw_ids)):
        raise ArtifactValidationError(
            "Duplicate chunk_id values detected in chunks file. Re-run ingestion cleanly."
        )

    chunks = sorted(chunks, key=lambda x: str(x["chunk_id"]))
    print(f"📄 Total chunks loaded: {len(chunks)}")

    tokenizer, model, resolved_device = load_model(model_name=model_name, device=device)
    resolved_batch_size = batch_size or (64 if resolved_device == "cuda" else 8)

    all_embeddings = []
    id_mapping: list[str] = []
    total_truncated = 0

    print(f"⚡ Generating embeddings (batch_size={resolved_batch_size}, device={resolved_device})...")
    for i in tqdm(range(0, len(chunks), resolved_batch_size), desc="Embedding chunks"):
        batch = chunks[i : i + resolved_batch_size]
        texts = [f"{PASSAGE_PREFIX}{chunk['content']}" for chunk in batch]
        batch_embeddings, batch_truncated = embed_batch(
            texts, tokenizer, model, device=resolved_device
        )
        total_truncated += batch_truncated
        all_embeddings.append(batch_embeddings)
        id_mapping.extend([str(chunk["chunk_id"]) for chunk in batch])

    if total_truncated > 0:
        print(
            f"⚠️  Warning: {total_truncated}/{len(chunks)} chunks exceeded "
            f"{MAX_EMBED_TOKENS} tokens and were truncated."
        )

    embeddings_matrix = np.vstack(all_embeddings).astype("float32")
    if not np.isfinite(embeddings_matrix).all():
        raise ArtifactValidationError("Computed embeddings contain non-finite values.")

    print("📏 Normalizing embeddings (L2)...")
    faiss.normalize_L2(embeddings_matrix)

    np.save(safe_embeddings, embeddings_matrix)
    with open(safe_ids, "w", encoding="utf-8") as f:
        json.dump(id_mapping, f, indent=2)

    dim = int(embeddings_matrix.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings_matrix)
    faiss.write_index(index, str(safe_faiss))

    manifest = {
        "chunk_count": len(chunks),
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
        "embedding_model": model_name,
        "embedding_dim": dim,
        "pooling": POOLING,
        "max_embed_tokens": MAX_EMBED_TOKENS,
        "query_instruction": BGE_QUERY_INSTRUCTION,
        "passage_prefix": PASSAGE_PREFIX,
        "truncated_chunks": total_truncated,
        "chunk_ids_hash": compute_chunk_ids_hash(id_mapping),
        "chunks_file": str(safe_chunks.relative_to(PROJECT_ROOT).as_posix()),
        "index_file": str(safe_faiss.relative_to(PROJECT_ROOT).as_posix()),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    safe_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"✅ Dense indexing complete: {index.ntotal} vectors ({dim}d), manifest saved.")
    return manifest
