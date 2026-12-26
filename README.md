# MediRAG

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![Embeddings: BGE-large](https://img.shields.io/badge/Embeddings-bge--large--en--v1.5_(CLS)-0F766E)](#system-architecture--visual-proof)
[![Vector Store: FAISS](https://img.shields.io/badge/Vector%20Store-FAISS%20IndexFlatIP-14B8A6)](#system-architecture--visual-proof)
[![LLM: GPT-OSS-120B](https://img.shields.io/badge/LLM-GPT--OSS--120B_(Groq)-F97316)](#system-architecture--visual-proof)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.69+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Tests](https://img.shields.io/badge/Tests-26_Passed-brightgreen)](tests/)

**MediRAG** is a citation-grounded clinical retrieval-augmented QA system over **The Merck Manual of Diagnosis & Therapy (19th Edition)** — `351` parsed chapters and `7,443` token-bounded passages (`450` tokens, `90`-token overlap). It fuses `BAAI/bge-large-en-v1.5` **CLS-pooled** dense retrieval (`FAISS IndexFlatIP`) with `BM25` lexical search via weighted Reciprocal Rank Fusion (`α = 0.7`), generating inline-cited answers with `openai/gpt-oss-120b` on Groq inside a hardened Streamlit workspace.

---

## System Architecture & Visual Proof

```mermaid
flowchart LR
    PDF["Merck Manual 19th Ed. (351 Chapters)"] --> Ingest["Clean · Parse · 450/90 Token Chunking"]
    Ingest --> Index[("Hybrid Store: FAISS (BGE-large CLS 1024d) + BM25")]
    UI["Streamlit Clinical UI (3 Tabs · XSS-Safe)"] --> RRF["Weighted RRF Fusion (α=0.7 · Top-5)"]
    RRF <--> Index
    RRF --> Gen["Delimited Prompt + Groq GPT-OSS-120B (Inline [1]–[N])"]
    Gen --> UI
```

![MediRAG 4-Stage Clinical Evaluation Dashboard](evals/evaluation_dashboard.png)

---

## Tech Stack

- **Ingestion & Chunking:** `pypdf`, chapter-level parser (`351` unique Merck chapters), token-aware `450/90` chunker (centralized in `rag/config.py`), SHA-256 `index_manifest.json`
- **Embeddings & Retrieval:** `BAAI/bge-large-en-v1.5` (1024-dim, CLS pooling, query instruction prefix), `FAISS IndexFlatIP`, `BM25Okapi` (`rank-bm25`), weighted RRF (`fusion.py`)
- **Generation & Safety:** Groq `openai/gpt-oss-120b` (generator) + `qwen/qwen3.8-27b` (cross-family judge), XML-style untrusted-context delimiters, HTML/Markdown XSS sanitization, fail-fast `401`/`403` auth & `429 Retry-After` handling
- **UI & Indexing:** `Streamlit` (Clinical Answer · Verified Sources · Grounding & Retrieval Details), Kaggle `GPU T4 x2` builder (`notebooks/kaggle_t4x2_pipeline.ipynb`)
- **Evaluation & Quality:** Modular 4-stage resumable suite (`ir_metrics`, `generation_eval`, `auto_metrics`, `manual_grades`, `plot_dashboard`), `pytest` (`26` tests), `ruff`, `mypy`

---

## Key Features

- **Token-Bounded BGE v1.5 Indexing:** Chunks chapters to `450` tokens with `90`-token overlap (`avg 439.72` tokens) inside BGE's 512-token window using CLS pooling and official query instructions, validated against `chunk_ids_hash` and pooling metadata in `index_manifest.json`.
- **Hybrid Weighted RRF Retrieval:** Combines semantic dense vectors (`FAISS`) and lexical scoring (`BM25`) with tunable `α` (`0.7` default); outperforms standalone dense and sparse retrieval on chunk-anchor ranking (`0.7896` MRR, `0.8292` NDCG@10).
- **Grounded Synthesis & Refusal Guardrails:** Isolates retrieved context and user input in XML delimiters, enforces inline `[1]`–`[N]` source citations, and refuses unsupported or out-of-scope clinical queries (`"Not covered in provided context."` — `8/8` unanswerable refused).
- **Security Hardening & Reproducible Evaluation:** Escapes retrieved HTML, blocks unsafe URIs and tracking pixels, redacts API keys, and ships a checkpointed 4-stage benchmark with `provenance` tracking and a single 2×2 dashboard.

---

## Evaluation

Full metrics & provenance: [`evals/generation_eval_report.json`](evals/generation_eval_report.json)

| # | Stage | Measured Result (`48` Queries · `7,443` Chunks · `α = 0.7`, `top_k = 5`) |
| :--- | :--- | :--- |
| **1** | **Hybrid Retrieval (`40` Answerable)** | **Chunk-Anchor:** `0.7896` MRR · `0.8292` NDCG@10 · `0.9000` R@5 · `0.9500` R@10 *(vs Dense `0.7762` / Sparse `0.6469` MRR)* · **Chapter:** `0.9750` R@5 · `0.9750` R@10 |
| **2** | **Citation Grounding & Safety Guardrails** | **`97.50%`** retrieval hit & citation consistency (`0` invalid `[N]`) · **`90.00%`** structural grounded & chapter hit · **`64.22%`** lexical overlap · **`100.0%`** (`8/8`) unanswerable refusal (`2.50%` false refusal) |
| **3** | **Cross-Family LLM Judge (`qwen/qwen3.8-27b`)** | **`4.60 / 5`** Faithfulness · **`4.33 / 5`** Completeness · **`4.75 / 5`** Med Accuracy · **`1 / 40` (`2.50%`)** hallucination flag (`N = 40`) |
| **4** | **Human `0/1/2` Audit & Test Suite** | **`84.38%`** (`Direct 86.67%` · `Indirect 76.67%` · `Hard 80.00%` · `Unanswerable 100.0%` · `r = 0.6882` vs judge) · **`26` passed** |

*Latency & tokens (`48Q` capture): `p50 = 17.7s`, `p95 = 20.7s`, `avg = 17.1s`, `145,682` total tokens.*

---

## Quickstart

```powershell
# 1. Activate uv virtual environment & configure API key
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env   # set GROQ_API_KEY=...

# 2. Build/restore index artifacts: run notebooks/kaggle_t4x2_pipeline.ipynb on Kaggle GPU T4 x2,
#    extract medirag_indexes.zip into the repo root, then verify manifest & hashes:
python main.py verify-artifacts

# 3. Launch the clinical Streamlit workspace
streamlit run app.py

# 4. Run checks or reproducible evaluation stages
pytest -q
ruff check .
mypy main.py app.py rag ingestion retrieval evals tests
# python main.py eval --stage {retrieval|capture|auto|judge|manual-export|manual-import|dashboard}
```

---

## Disclaimer

MediRAG is an educational and information-retrieval showcase built on **The Merck Manual of Diagnosis & Therapy, 19th Edition**. It is **not** a medical device and must **not** be used for diagnosis, prescribing, or clinical care decisions.

---

## Author & Contact

- **Khushdeep Singh** — B.Tech DSAI, IIIT Naya Raipur
- **GitHub:** [Khushdeep17](https://github.com/Khushdeep17) · **LinkedIn:** [Khushdeep Singh](https://www.linkedin.com/in/khushdeep-singh-5560b9252/) · **Google Scholar:** [Profile](https://scholar.google.com/citations?user=V8a3FDAAAAAJ&hl=en)
- **Email:** [khushdeep22102@iiitnr.edu.in](mailto:khushdeep22102@iiitnr.edu.in)
