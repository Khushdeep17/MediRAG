"""Centralized configuration and artifact paths for MediRAG."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# =====================================================
# CHUNKING & EMBEDDING CONFIG (BAAI/bge-large-en-v1.5)
# =====================================================

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
POOLING = "cls"
MAX_EMBED_TOKENS = 512
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
PASSAGE_PREFIX = ""

# 450 tokens leaves 60+ tokens of headroom below BGE's 512-token limit
# after [CLS]/[SEP] special tokens and minor decode/re-encode drift.
CHUNK_SIZE = 450
OVERLAP = 90

# =====================================================
# RETRIEVAL & GENERATION CONFIG
# =====================================================

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_JUDGE_MODEL = os.getenv("GROQ_JUDGE_MODEL", "llama-3.3-70b-versatile")

DEFAULT_ALPHA = 0.7
DEFAULT_TOP_K = 5
DEFAULT_RETRIEVAL_TOP_K = 10
MAX_GEN_TOKENS = 1200

# Even worst-case ~6 chars/token * 450 tokens (~2,700 chars) fits unclipped.
# 24,000 total chars accommodates up to top_k=8 full chunks without clipping.
MAX_CHUNK_CHARS = 4000
MAX_TOTAL_CONTEXT_CHARS = 24000

# =====================================================
# CANONICAL ARTIFACT PATHS
# =====================================================

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EMBEDDINGS_DIR = PROJECT_ROOT / "embeddings"
INDEX_DIR = PROJECT_ROOT / "index"
EVALS_DIR = PROJECT_ROOT / "evals"

DEFAULT_PDF_PATH = DATA_RAW_DIR / "merck_manual.pdf"
CLEANED_PATH = DATA_PROCESSED_DIR / "merck_cleaned.txt"
STRUCTURED_PATH = DATA_PROCESSED_DIR / "merck_structured.json"

CHUNKS_FILENAME = f"merck_chunks_{CHUNK_SIZE}_{OVERLAP}.json"
CHUNKS_PATH = DATA_PROCESSED_DIR / CHUNKS_FILENAME

EMBEDDINGS_PATH = EMBEDDINGS_DIR / "embeddings.npy"
IDS_PATH = EMBEDDINGS_DIR / "ids.json"
FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
MANIFEST_PATH = DATA_PROCESSED_DIR / "index_manifest.json"

EVAL_REPORT_PATH = EVALS_DIR / "generation_eval_report.json"
