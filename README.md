# MediRAG

**Clinical Retrieval-Augmented QA System over the Merck Manual (20th Edition)**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Embeddings: BGE-large](https://img.shields.io/badge/Embeddings-BAAI%2Fbge--large--en--v1.5-2563EB)](#architecture)
[![Vector Store: FAISS](https://img.shields.io/badge/Vector%20Store-FAISS%20IndexFlatIP-0F766E)](#architecture)
[![Generator: GPT-OSS-120B](https://img.shields.io/badge/LLM-GPT--OSS--120B%20via%20Groq-F97316)](#architecture)

MediRAG is a citation-grounded medical question-answering system built over **4,195 overlapping passages** spanning **351 chapters** of the Merck Manual (20th Edition). It fuses semantic dense retrieval (`BAAI/bge-large-en-v1.5` + `FAISS IndexFlatIP`) with lexical matching (`BM25`) via Reciprocal Rank Fusion (RRF), and generates structured, citation-backed clinical answers via `openai/gpt-oss-120b` on Groq.

> **Disclaimer:** MediRAG is an engineering and information-retrieval showcase built on educational medical reference text. It is not a medical device and must not be used for diagnosis or patient care decisions.

---

## Architecture

```text
User Query
   │
   ├──► Dense Retrieval (BAAI/bge-large-en-v1.5, 1024d, FAISS IndexFlatIP)
   │
   ├──► Sparse Retrieval (BM25 lexical scoring)
   │
   ▼
Reciprocal Rank Fusion (default α = 0.7 dense weight) ──► Top-K Chunks (default K = 5)
   │
   ▼
Prompt Builder (<retrieved_context> / <user_question> isolation + grounding instructions)
   │
   ▼
Groq LLM (openai/gpt-oss-120b) ──► Citation-Grounded Answer + Verification Signals
```

### Pipeline Stages
1. **Ingestion (`ingestion/`):** Extracts Merck Manual pages safely from PDF (`clean_text.py`), parses 351 unique chapters (`section_parser.py`), chunks chapters into 800-token passages with 150-token overlap (`chunker.py`), and builds normalized 1024-dimensional FAISS dense indexes plus SHA-256-verified manifests (`indexer.py`).
2. **Kaggle GPU Indexing (`notebooks/kaggle_t4x2_pipeline.ipynb`):** Runs PDF parsing, chunking, and BGE-large GPU embedding on Kaggle without committing raw PDFs, chunks, or binary indexes to Git, exporting a clean `medirag_indexes.zip` bundle for local inference.
3. **Hybrid Retrieval (`retrieval/`):** Combines dense semantic similarity (`dense.py`) and BM25 lexical scoring (`sparse.py`) using tunable Reciprocal Rank Fusion (`fusion.py`).
4. **Generation & Verification (`rag/` + `app.py`):** Synthesizes answers strictly from retrieved passages (`generator.py`, `llm.py`) and presents them in a three-tab clinical workspace (`app.py`): **Clinical Answer**, **Verified Sources**, and **Grounding & Retrieval Details**.

---

## Repository Structure

```text
MediRAG/
├── app.py                              # Streamlit clinical QA workspace
├── main.py                             # Unified CLI (artifact verification & pipeline entrypoints)
├── requirements.txt                    # Single unified dependency specification (Global Python 3.10+)
├── pyproject.toml                      # Linter, typechecker, and pytest configuration
├── .env.example                        # Safe environment variable template (no real secrets)
├── .streamlit/config.toml              # Hardened Streamlit server & theme configuration
├── rag/
│   ├── __init__.py
│   ├── security.py                     # HTML escaping, URI sanitization, path & secret guards
│   ├── llm.py                          # Groq client with fail-fast 401/403 error handling
│   └── generator.py                    # Grounded prompt construction & top-K generation
├── retrieval/
│   ├── dense.py                        # BGE-large query encoding + FAISS IndexFlatIP search
│   ├── sparse.py                       # BM25 lexical retrieval
│   └── fusion.py                       # Weighted Reciprocal Rank Fusion (RRF)
├── ingestion/
│   ├── __init__.py
│   ├── clean_text.py                   # Bounds-checked PDF text extraction & normalization
│   ├── section_parser.py               # Chapter parser (351 Merck Manual chapters)
│   ├── chunker.py                      # Token-aware chunking (800 tokens, 150 overlap)
│   └── indexer.py                      # Dense embedding generation + SHA-256 index manifest
├── notebooks/
│   └── kaggle_t4x2_pipeline.ipynb      # Kaggle T4x2 extraction & indexing -> medirag_indexes.zip
├── evals/
│   ├── figures/                        # Offline retrieval benchmark plots
│   ├── figures_gen/                    # Offline generation & judge plots
│   └── ...                             # Retrieval & LLM-as-Judge evaluation scripts/reports
├── tests/
│   └── test_security_and_pipeline.py   # Security, manifest, AppTest XSS, and retrieval tests
├── data/                               # Local gitignored PDF/chunks/manifest (kept out of Git)
├── embeddings/                         # Local gitignored embedding metadata (kept out of Git)
└── index/                              # Local gitignored FAISS index (kept out of Git)
```

---

## Security & Reliability Hardening

- **XSS & Output Sanitization:** Retrieved chunks, chapter titles, and LLM Markdown outputs pass through HTML escaping and strict link/image URI filtering that strips `javascript:`, `data:`, and untrusted external tracking pixels before rendering (`rag/security.py`, `app.py`).
- **Prompt Hygiene & Fail-Fast Auth:** Retrieved passages and user input are wrapped in explicit delimiters (`<retrieved_context>` / `<user_question>`) to resist indirect prompt injection, while `401`/`403` provider failures raise `LLMAuthenticationError` cleanly without silent fallbacks or secret leakage (`rag/llm.py`, `rag/generator.py`).
- **Artifact & Repository Hygiene:** Path traversal guards, manifest `chunk_ids_hash` SHA-256 validation, hardened `.streamlit/config.toml`, and strict `.gitignore` rules ensure `.env`, raw PDFs, processed JSONs, FAISS indexes, and archive zips are never tracked in Git.

---

## Quickstart

### 1. Install Dependencies
Use your global Python 3.10+ environment (no local virtualenv or secondary dev requirements file needed):

```bash
pip install -r requirements.txt
```

### 2. Configure API Key
Copy `.env.example` to `.env` and add your Groq API key:

```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY=...
```

### 3. Build or Restore Index Artifacts (via Kaggle)
Run `notebooks/kaggle_t4x2_pipeline.ipynb` on Kaggle with the Merck Manual PDF dataset attached, download `medirag_indexes.zip`, and extract its contents into the repository root (`data/processed/`, `embeddings/`, `index/`).

Verify local artifact integrity and manifest hashes:

```bash
python main.py verify-artifacts
```

### 4. Launch the Clinical Workspace

```bash
streamlit run app.py
```

### 5. Run Verification Checks

```bash
python -m pytest -v
ruff check .
mypy main.py app.py rag ingestion retrieval evals tests
```

---

## Evaluation Benchmarks (Offline)

### Retrieval Performance (50-Query, 3-Tier Benchmark)

| Configuration | Recall@5 | Recall@10 | MRR | NDCG@10 | Precision@5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dense Only (`BAAI/bge-large-en-v1.5`) | 0.960 | 1.000 | 0.895 | 0.929 | 0.192 |
| Sparse Only (`BM25`) | 0.860 | 0.920 | 0.695 | 0.754 | 0.172 |
| Hybrid RRF ($\alpha = 0.3$) | 0.920 | 0.960 | 0.851 | 0.880 | 0.184 |
| Hybrid RRF ($\alpha = 0.5$) | 0.940 | 1.000 | 0.872 | 0.908 | 0.188 |
| **Hybrid RRF ($\alpha = 0.7$, Default)** | **0.940** | **1.000** | **0.883** | **0.918** | **0.188** |

**Tier Recall@5 ($\alpha = 0.7$):** Direct queries `0.971` · Indirect queries `0.894` · Hard queries `0.769`

![Retrieval Benchmark](evals/figures/fig1_overall_metrics.png)

### Generation & Grounding Evaluation (20-Query Offline Suite)

| Metric Category | Metric | Score |
| :--- | :--- | :---: |
| **Structural Signals** | Grounded Responses | 80.0% |
| | Citation Accuracy | 80.0% |
| | Hallucination Rate | 20.0% |
| | Lexical Overlap Grounding | 27.7% |
| **LLM-as-Judge (LLaMA 3.3 70B)** | Faithfulness | 3.75 / 5 |
| | Completeness | 3.80 / 5 |
| | Medical Accuracy | 4.60 / 5 |
| | Hallucination Flags | 3 / 20 |
| **Manual Clinical Grading** | Answer Accuracy | 82.5% |
| | Fully Correct Rate | 70.0% |

![Generation Evaluation](evals/figures_gen/fig1_overview.png)
