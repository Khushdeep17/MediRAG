# MediRAG 🏥
### Grounded Hybrid Medical Retrieval-Augmented Generation System

MediRAG is a modular, security-hardened **Hybrid RAG pipeline** built on the Merck Manual medical corpus. It combines dense semantic retrieval (`BAAI/bge-large-en-v1.5` on FAISS), sparse lexical retrieval (BM25), weighted RRF fusion, Groq LLM grounded synthesis with prompt-injection boundaries, a multi-layer evaluation suite, and **Kaggle GPU `T4 x2` cloud indexing** (keeping raw PDFs, chunks, embeddings, and vector indexes out of Git).

---

## System Overview

```text
Merck Manual PDF (private Kaggle Dataset or local gitignored data/raw/)
         │
         ▼
  Text Cleaning & Chapter Parsing (ingestion/clean_text.py, section_parser.py)
         │
         ▼
  Token-Aware BGE Chunking (800 tokens · 150-token overlap · 4,239 chunks)
         │
         ▼
  BGE-Large Embeddings (1024-dim, L2-normalized) + FAISS IndexFlatIP + index_manifest.json
         │
    ┌────┴────┐
    ▼         ▼
  Dense     Sparse
  (FAISS)   (BM25)
    └────┬────┘
         │  Weighted RRF Fusion (α = 0.7)
         ▼
  Top-5 Delimited Context ──► Groq LLM Generation (openai/gpt-oss-120b)
         │
         ▼
  Evaluation (evals/) + Hardened Streamlit UI (app.py)
```

---

## Project Structure

```text
MediRAG/
├── ingestion/
│   ├── clean_text.py                   # PDF extraction & cleaning (data/raw/merck_manual.pdf)
│   ├── section_parser.py               # Chapter parser → data/processed/merck_structured.json
│   ├── chunker.py                      # Token-aware BGE chunker → merck_chunks_800_150.json
│   └── indexer.py                      # GPU/CPU FAISS IndexFlatIP + embeddings + index_manifest.json
├── retrieval/
│   ├── dense.py                        # Lazy FAISS + BGE-large retrieval & manifest verification
│   ├── sparse.py                       # BM25 lexical search over chunks
│   └── fusion.py                       # Weighted RRF hybrid search (α = 0.7)
├── rag/
│   ├── security.py                     # Auth 401/403 fail-fast, secret redaction, XSS/URI sanitizer, safe paths
│   ├── llm.py                          # Groq client wrapper (401/403 fail-fast, 429 retry, timeout)
│   └── generator.py                    # Prompt-delimited grounded answer generation & citation cleanup
├── evals/
│   ├── retrieval_metrics.py            # 50-query ablation (Dense, BM25, Hybrid α sweep)
│   ├── generation_eval.py              # 20-query generation capture
│   ├── auto_metrics.py                 # Structural & lexical grounding scores
│   ├── llm_judge.py                    # Offline LLM-as-Judge (llama-3.3-70b-versatile)
│   ├── manual_grades.py                # Interactive 0/1/2 manual grading + combined report
│   ├── generation_eval_report.json
│   ├── manual_grades.json
│   ├── figures/                        # Retrieval benchmark plots
│   ├── figures_gen/                    # Generation evaluation plots
│   ├── generation_evaluation.ipynb
│   └── retrieval_evaluation_dashboard.ipynb
├── notebooks/
│   └── kaggle_t4x2_pipeline.ipynb      # One-click Kaggle GPU T4 x2 ingest + index → medirag_indexes.zip
├── tests/
│   └── test_security_and_pipeline.py   # Security, XSS, auth fail-fast, manifest & Streamlit AppTest suite
├── .streamlit/
│   └── config.toml                     # Localhost bind, CORS/XSRF, allowedHosts, error suppression
├── app.py                              # Hardened Streamlit Medical QA UI
├── main.py                             # Unified CLI (ingest, index, build-all, verify-artifacts, query, eval)
├── .env.example
├── .gitignore                          # Excludes raw PDFs, chunks, embeddings, FAISS DBs, and zips
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

---

## Quickstart

### 1. Environment Setup
```powershell
pip install -r requirements.txt
copy .env.example .env
```
Populate `.env` with a newly rotated `GROQ_API_KEY`.

### 2. Build Corpus & Index on Kaggle (`GPU T4 x2`) — Zero Local Indexing
1. Upload `merck_manual.pdf` as a **private Kaggle Dataset**.
2. Push your code to GitHub, open [`notebooks/kaggle_t4x2_pipeline.ipynb`](notebooks/kaggle_t4x2_pipeline.ipynb) on Kaggle (`Accelerator: GPU T4 x2`, `Internet: ON`), and attach your dataset via **+ Add Input**.
3. Run all cells — Kaggle extracts, parses, chunks, embeds with `BAAI/bge-large-en-v1.5` on GPU, verifies manifest alignment, and packages `/kaggle/working/medirag_indexes.zip`.
4. Download `medirag_indexes.zip` and extract it into your `MediRAG` root:
```powershell
Expand-Archive -Path "$env:USERPROFILE\Downloads\medirag_indexes.zip" -DestinationPath "." -Force
python main.py verify-artifacts
```

### 3. Run UI, CLI Queries & Tests
```powershell
# Interactive Streamlit UI
streamlit run app.py

# Single live CLI query
python main.py query "How is asthma treated?"

# Evaluations
python main.py eval --stage retrieval
python main.py eval --stage capture
python main.py eval --stage score

# Unit & security tests
pytest -v
```

---

## Retrieval Evaluation
**50 curated queries · 3 tiers** (17 Direct · 18 Indirect · 15 Hard)

| System | Recall@5 | Recall@10 | MRR | NDCG@10 | P@5 |
|--------|----------|-----------|-----|---------|-----|
| Dense (BGE) | 0.960 | 1.000 | 0.895 | 0.929 | 0.192 |
| Sparse (BM25) | 0.860 | 0.920 | 0.695 | 0.754 | 0.172 |
| Hybrid α=0.3 | 0.920 | 0.960 | 0.851 | 0.880 | 0.184 |
| Hybrid α=0.5 | 0.940 | 1.000 | 0.872 | 0.908 | 0.188 |
| **Hybrid α=0.7** | **0.940** | **1.000** | **0.883** | **0.918** | **0.188** |

**Tier-wise Performance (Recall@5)**
| System | Direct | Indirect | Hard |
|--------|--------|----------|------|
| Dense (BGE) | 1.000 | 0.887 | 0.787 |
| Sparse (BM25) | 0.698 | 0.800 | 0.567 |
| Hybrid α=0.7 | **0.971** | **0.894** | **0.769** |

![Retrieval Metrics](evals/figures/fig1_overall_metrics.png)

---

## Generation Evaluation
**20 queries · 3 tiers** (7 Direct · 7 Indirect · 6 Hard)

### Automated Structural Metrics
| Metric | Score |
|--------|-------|
| Structural Grounded Rate | 80.0% |
| Citation Accuracy | 80.0% |
| Hallucination Rate | 20.0% |
| Lexical Grounded | 27.7% |

### LLM-as-Judge (LLaMA 3.3 70B)
| Metric | Score |
|--------|-------|
| Faithfulness | 3.75 / 5 |
| Completeness | 3.80 / 5 |
| Medical Accuracy | **4.60 / 5** |
| Hallucination Flags | 3 / 20 |

### Manual Grading (0–2 scale)
| Metric | Score |
|--------|-------|
| Answer Accuracy | 82.5% |
| Fully Correct | 70.0% |

![Generation Metrics](evals/figures_gen/fig1_overview.png)
