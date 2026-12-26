"""Token-aware chunking pipeline using BGE tokenizer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tqdm import tqdm
from transformers import AutoTokenizer

from rag.config import (
    CHUNK_SIZE,
    CHUNKS_PATH,
    EMBEDDING_MODEL,
    MAX_EMBED_TOKENS,
    OVERLAP,
    STRUCTURED_PATH,
)
from rag.security import (
    MAX_TEXT_BYTES,
    PROJECT_ROOT,
    ArtifactValidationError,
    InputValidationError,
    resolve_safe_path,
)

INPUT_PATH = STRUCTURED_PATH
OUTPUT_DIR = CHUNKS_PATH.parent
OUTPUT_PATH = CHUNKS_PATH
MODEL_NAME = EMBEDDING_MODEL

_tokenizer: Any = None


def get_tokenizer(model_name: str = MODEL_NAME) -> Any:
    """Lazily load BGE tokenizer with remote code execution disabled."""
    global _tokenizer
    if _tokenizer is None:
        print("🔍 Loading BGE tokenizer...")
        _tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    return _tokenizer


def chunk_tokens(tokens: list[int], chunk_size: int, overlap: int) -> list[list[int]]:
    """Split token IDs into overlapping fixed-size chunks with bounds validation."""
    if chunk_size <= 0:
        raise InputValidationError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise InputValidationError("overlap must satisfy 0 <= overlap < chunk_size.")

    chunks: list[list[int]] = []
    start = 0
    total_tokens = len(tokens)

    while start < total_tokens:
        end = min(start + chunk_size, total_tokens)
        chunk = tokens[start:end]

        if len(chunk) < 50:  # Avoid tiny trailing chunks
            break

        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def build_chunks(
    chapters: list[dict[str, Any]],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
    model_name: str = MODEL_NAME,
) -> list[dict[str, Any]]:
    """Chunk chapter records into token-bounded passage dictionaries with unique chunk_ids."""
    if chunk_size > MAX_EMBED_TOKENS - 2:
        raise InputValidationError(
            f"chunk_size ({chunk_size}) exceeds embedding token budget "
            f"({MAX_EMBED_TOKENS - 2} content tokens + 2 special tokens)."
        )

    tokenizer = get_tokenizer(model_name)
    all_chunks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # Encode full chapters before slicing into <=512-ready chunks; silence >512 length warning.
    prev_max_len = getattr(tokenizer, "model_max_length", MAX_EMBED_TOKENS)
    tokenizer.model_max_length = 10_000_000
    try:
        for chapter in tqdm(chapters, desc="Chunking chapters"):
            chapter_num = chapter["chapter_number"]
            chapter_title = chapter["chapter_title"]
            content = chapter["content"]

            tokens = tokenizer.encode(content, add_special_tokens=False)
            token_chunks = chunk_tokens(tokens, chunk_size, overlap)

            for idx, token_chunk in enumerate(token_chunks):
                chunk_id = f"{chapter_num}_{idx}"
                if chunk_id in seen_ids:
                    raise ArtifactValidationError(
                        f"Duplicate chunk_id '{chunk_id}' detected; check section_parser output."
                    )
                seen_ids.add(chunk_id)
                text_chunk = tokenizer.decode(token_chunk, skip_special_tokens=True)
                reencoded_len = len(tokenizer.encode(text_chunk, add_special_tokens=True))
                if reencoded_len > MAX_EMBED_TOKENS:
                    raise ArtifactValidationError(
                        f"Chunk '{chunk_id}' re-encodes to {reencoded_len} tokens "
                        f"(> {MAX_EMBED_TOKENS}); lower CHUNK_SIZE."
                    )
                token_len = len(token_chunk)
                all_chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "chapter_number": chapter_num,
                        "chapter_title": chapter_title,
                        "content": text_chunk,
                        "token_length": token_len,
                        "char_length": len(text_chunk),
                    }
                )
    finally:
        tokenizer.model_max_length = prev_max_len
    return all_chunks


def run_chunking_pipeline(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
    model_name: str = MODEL_NAME,
) -> list[dict[str, Any]]:
    """Load structured chapters, create token chunks, and save chunks JSON."""
    safe_input = resolve_safe_path(
        input_path,
        PROJECT_ROOT,
        must_exist=True,
        max_bytes=MAX_TEXT_BYTES,
        expected_suffixes=(".json",),
    )
    safe_output = resolve_safe_path(
        output_path,
        PROJECT_ROOT,
        expected_suffixes=(".json",),
    )
    safe_output.parent.mkdir(parents=True, exist_ok=True)

    print("📘 Loading chapter-level JSON...")
    chapters = json.loads(safe_input.read_text(encoding="utf-8"))
    if not isinstance(chapters, list) or not chapters:
        raise ArtifactValidationError("Structured chapters JSON must be a non-empty list.")

    all_chunks = build_chunks(
        chapters,
        chunk_size=chunk_size,
        overlap=overlap,
        model_name=model_name,
    )
    avg_len = (
        sum(c["token_length"] for c in all_chunks) / len(all_chunks) if all_chunks else 0.0
    )
    print(f"✅ Chunking complete: {len(all_chunks)} chunks (avg {avg_len:.2f} tokens)")

    with open(safe_output, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2)

    print(f"💾 Saved to: {safe_output}")
    return all_chunks
