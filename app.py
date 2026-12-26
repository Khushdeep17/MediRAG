"""Streamlit clinical workspace for MediRAG grounded medical QA."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from typing import Any

import streamlit as st

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from rag import generator as rag_generator
from rag.config import (
    CHUNKS_FILENAME,
    DEFAULT_ALPHA,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL,
    EVAL_REPORT_PATH,
    GROQ_MODEL,
    MANIFEST_PATH,
    MAX_CHUNK_CHARS,
)
from rag.security import (
    MAX_QUERY_CHARS,
    ArtifactValidationError,
    InputValidationError,
    LLMAuthenticationError,
    escape_html,
    redact_secrets,
    sanitize_markdown_output,
    validate_query,
)
from retrieval.dense import artifacts_present

logger = logging.getLogger(__name__)

SAMPLE_QUERIES: tuple[str, ...] = (
    "How is asthma treated?",
    "What are the symptoms of Parkinson disease?",
    "How does portal hypertension develop?",
    "What causes iron deficiency anemia?",
    "What is the mechanism behind refeeding syndrome in malnourished patients?",
)


def _silence_transformers_alias_watcher() -> None:
    """Prevent Streamlit's file watcher from probing __path__ on transformers lazy modules."""
    for name, mod in list(sys.modules.items()):
        if name.startswith("transformers.") and "__getattr__" in vars(mod):
            vars(mod).setdefault("__path__", [])


def clean_display_answer(raw_answer: str) -> str:
    """Remove empty template sections and sanitize Markdown/HTML output."""
    cleaned = re.sub(
        r"(?:#{1,6}\s*)?(?:Acute Management|Acute Treatment)\s*\n+Not covered[^\n]*\n*",
        "",
        raw_answer,
        flags=re.IGNORECASE,
    )
    return sanitize_markdown_output(cleaned)


def render_source_chunk_html(content: str, max_chars: int = MAX_CHUNK_CHARS) -> str:
    """Return HTML-escaped retrieved chunk markup safe for unsafe_allow_html rendering."""
    safe_text = escape_html(str(content or "")[:max_chars])
    return (
        '<div style="font-size:13.5px;line-height:1.72;color:#b8cce0;'
        f'white-space:pre-wrap;overflow-wrap:anywhere;">{safe_text}</div>'
    )


def build_source_header_html(idx: int, chunk: dict[str, Any]) -> str:
    """Render an escaped split header bar above each retrieved source passage."""
    chap_num = escape_html(chunk.get("chapter_number", "?"))
    chap_title = escape_html(str(chunk.get("chapter_title", "Unknown")).replace("\n", " ").strip())
    chunk_id = escape_html(chunk.get("chunk_id", f"{chap_num}_{idx - 1}"))
    score_val = chunk.get("score")
    score_txt = f"RRF {float(score_val):.4f}" if isinstance(score_val, (int, float)) else "Retrieved"
    return (
        '<div class="source-header">'
        f"<span><b>[{idx}] Ch. {chap_num}</b> &middot; {chap_title}</span>"
        f'<span class="source-meta">Chunk <code>{chunk_id}</code> &middot; <b>{escape_html(score_txt)}</b></span>'
        "</div>"
    )


def build_citation_pills_html(
    cited_numbers: list[int],
    retrieved_chunks: list[dict[str, Any]],
) -> str:
    """Render HTML-escaped citation pills mapping inline [N] markers to Merck chapters."""
    pills: list[str] = []
    for num in cited_numbers:
        if 0 < num <= len(retrieved_chunks):
            chunk = retrieved_chunks[num - 1]
            chap = escape_html(chunk.get("chapter_number", "?"))
            title = escape_html(str(chunk.get("chapter_title", "Unknown")))
            pills.append(f'<span class="pill pill-cyan">[{num}] Ch. {chap} &mdash; {title}</span>')
        else:
            pills.append(f'<span class="pill pill-red">[{num}] Unmapped citation</span>')
    return f'<div class="pill-row">{"".join(pills)}</div>'


def build_chip_html(label: str, ok: bool, true_text: str, false_text: str) -> str:
    """Render an escaped status chip."""
    cls = "chip-green" if ok else "chip-red"
    icon = "✓" if ok else "✗"
    status_text = true_text if ok else false_text
    return (
        f'<div class="chip {cls}">{icon}&nbsp;{escape_html(label)} — '
        f"{escape_html(status_text)}</div>"
    )


def _get_manifest_info() -> dict[str, Any]:
    """Read local index_manifest.json metadata if present."""
    if MANIFEST_PATH.is_file():
        try:
            data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError, TypeError):
            pass
    return {}


def _get_indexed_chunk_label(manifest: dict[str, Any]) -> str:
    """Return formatted active chunk count label from index_manifest.json."""
    try:
        count = int(manifest.get("chunk_count", 0))
    except (ValueError, TypeError):
        count = 0
    if count > 0:
        return f"{count:,} Passages"
    return "Indexed" if artifacts_present() else "Not Indexed"


def _load_eval_sidebar_rows() -> tuple[str, list[tuple[str, str]]]:
    """Load verified benchmark metrics from generation_eval_report.json when provenance exists."""
    if EVAL_REPORT_PATH.is_file():
        try:
            data = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            data = {}
        if isinstance(data, dict) and data.get("provenance"):
            ret_modes = (data.get("retrieval") or {}).get("modes") or {}
            hybrid = ret_modes.get("hybrid_rrf") or ret_modes.get("hybrid_0.7") or {}
            judge = data.get("llm_judge") or {}
            human = (data.get("human") or {}).get("overall") or {}
            auto = (data.get("auto_metrics") or {}).get("overall") or {}
            rows: list[tuple[str, str]] = []
            if hybrid.get("recall@10") is not None:
                rows.append(("Recall@10", f"{float(hybrid['recall@10']):.3f}"))
            if hybrid.get("mrr") is not None:
                rows.append(("MRR", f"{float(hybrid['mrr']):.3f}"))
            if auto.get("refusal_accuracy") is not None:
                rows.append(("Refusal Acc", f"{float(auto['refusal_accuracy']) * 100:.1f}%"))
            if judge.get("avg_medical_accuracy") is not None:
                rows.append(("Med Accuracy", f"{float(judge['avg_medical_accuracy']):.2f} / 5"))
            if human.get("pct_score") is not None:
                rows.append(("Manual Acc", f"{float(human['pct_score']):.1f}%"))
            if rows:
                n_total = (data.get("capture_summary") or {}).get("total_queries")
                header = f"Verified Benchmark ({n_total}Q)" if n_total else "Verified Benchmark"
                return header, rows
    return (
        "Benchmark Status",
        [
            ("Retrieval Eval", "Pending"),
            ("Generation Eval", "Pending"),
            ("Manual Audit", "Pending"),
        ],
    )


def set_example(text: str) -> None:
    """Populate the query input with an example question."""
    st.session_state.query_input = text


def clear_workspace() -> None:
    """Reset active query input and displayed result."""
    st.session_state.query_input = ""
    st.session_state.pop("last_run", None)


# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MediRAG · Clinical Evidence QA",
    page_icon="⚕",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg: #0b1220;
    --bg-gradient: radial-gradient(circle at 18% 15%, #112240 0%, #0b1220 62%);
    --surface: #111c2e;
    --surface-light: #16263f;
    --border: #1f3250;
    --accent: #00d4ff;
    --accent-soft: #0099cc;
    --text: #e6f1ff;
    --muted: #9eb7d2;
    --success: #00e676;
    --warning: #f59e0b;
    --danger: #ff4d6d;
    --mono: 'JetBrains Mono', monospace;
    --sans: 'Inter', sans-serif;
}

html, body, [class*="css"] {
    background: var(--bg-gradient) !important;
    color: var(--text) !important;
    font-family: var(--sans) !important;
}
.block-container { padding: 1.8rem 2.4rem 3rem !important; max-width: 1220px; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1b32 0%, #09101d 100%) !important;
    border-right: 1px solid var(--border) !important;
}

/* ── Hero Header ── */
.medirag-hero {
    padding: 1.25rem 1.5rem;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(0, 212, 255, 0.12), rgba(59, 130, 246, 0.08));
    border: 1px solid rgba(0, 212, 255, 0.24);
    margin-bottom: 1.15rem;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
}
.medirag-hero h1 {
    margin: 0;
    font-size: 1.7rem;
    font-weight: 700;
    color: #e6f1ff;
    letter-spacing: -0.02em;
}
.medirag-hero p {
    margin: 0.35rem 0 0 0;
    font-size: 0.92rem;
    color: var(--muted);
}

/* ── Pills & Chips ── */
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.8rem;
}
.pill {
    display: inline-block;
    padding: 0.22rem 0.7rem;
    border-radius: 999px;
    font-size: 0.77rem;
    font-weight: 500;
    font-family: var(--mono);
    background: rgba(148, 163, 184, 0.14);
    border: 1px solid rgba(148, 163, 184, 0.25);
    color: #d6e6f7;
}
.pill-green {
    background: rgba(0, 230, 118, 0.12);
    border-color: rgba(0, 230, 118, 0.35);
    color: #00e676;
}
.pill-cyan {
    background: rgba(0, 212, 255, 0.10);
    border-color: rgba(0, 212, 255, 0.30);
    color: #5ce1ff;
}
.pill-red {
    background: rgba(255, 77, 109, 0.12);
    border-color: rgba(255, 77, 109, 0.35);
    color: #ff4d6d;
}

/* ── Text Input ── */
[data-testid="stTextInput"],
[data-testid="stTextInput"] > div,
[data-testid="stTextInput"] > div > div {
    background: var(--surface-light) !important;
}
[data-testid="stTextInput"] input {
    background: var(--surface-light) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    padding: 0.78rem 1rem !important;
    font-size: 15px !important;
}
[data-testid="stTextInput"] input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(0, 212, 255, 0.22) !important;
}
[data-testid="stTextInput"] input::placeholder { color: #546e8f !important; }

/* ── Buttons ── */
[data-testid="stButton"] button {
    border-radius: 10px !important;
    font-family: var(--sans) !important;
    font-size: 13px !important;
    padding: 0.58rem 0.95rem !important;
    transition: all 0.18s ease;
}
[data-testid="stButton"] button[kind="primary"] {
    background: linear-gradient(90deg, #00d4ff, #0099cc) !important;
    color: #001825 !important;
    border: none !important;
    font-weight: 700 !important;
}
[data-testid="stButton"] button[kind="primary"] * {
    color: #001825 !important;
}
[data-testid="stButton"] button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 16px rgba(0, 212, 255, 0.38) !important;
}
[data-testid="stButton"] button[kind="primary"]:disabled {
    background: #0d3a4d !important;
    color: #367891 !important;
}
[data-testid="stButton"] button[kind="secondary"] {
    background: var(--surface-light) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
}
[data-testid="stButton"] button[kind="secondary"]:hover {
    border-color: var(--accent) !important;
}

/* ── Metrics & Cards ── */
div[data-testid="stMetric"] {
    background: rgba(22, 38, 63, 0.85);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.75rem 1rem;
}
.answer-card {
    padding: 1.3rem 1.45rem;
    border-radius: 12px;
    background: linear-gradient(180deg, rgba(17, 28, 46, 0.95), rgba(15, 25, 42, 0.95));
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    margin-top: 0.35rem;
}
.source-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.58rem 0.9rem;
    border-radius: 9px;
    background: rgba(22, 38, 63, 0.85);
    border: 1px solid var(--border);
    margin-bottom: 0.45rem;
    font-size: 0.87rem;
    color: var(--text);
}
.source-meta {
    color: var(--muted);
    font-size: 0.80rem;
    font-family: var(--mono);
}
.info-card {
    background: var(--surface-light);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.2rem;
}
.info-card-label {
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--muted);
    margin-bottom: 8px;
}
.info-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 6px 0;
    border-bottom: 1px solid var(--border);
    font-size: 13px;
}
.info-row:last-child { border-bottom: none; }
.info-key   { color: var(--muted); }
.info-value { color: var(--text); font-family: var(--mono); }

.metric-row { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 0.5rem; }
.chip {
    padding: 6px 12px;
    border-radius: 20px;
    font-family: var(--mono);
    font-size: 11px;
    border: 1px solid;
    display: inline-flex;
    align-items: center;
    gap: 5px;
}
.chip-green { background: rgba(0,230,118,0.08); color: #00e676; border-color: rgba(0,230,118,0.28); }
.chip-red   { background: rgba(255,77,109,0.08); color: #ff4d6d; border-color: rgba(255,77,109,0.28); }
.chip-blue  { background: rgba(0,212,255,0.08);  color: #00d4ff; border-color: rgba(0,212,255,0.28); }

[data-testid="stExpander"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    margin-bottom: 0.85rem;
}
hr { border-color: var(--border) !important; }
#MainMenu, footer, header { visibility: hidden; }
</style>
""",
    unsafe_allow_html=True,
)


def main() -> None:
    """Render the MediRAG Streamlit clinical QA interface."""
    if "query_input" not in st.session_state:
        st.session_state.query_input = ""
    if "generating" not in st.session_state:
        st.session_state.generating = False

    manifest = _get_manifest_info()
    chunk_label = _get_indexed_chunk_label(manifest)
    embed_model = str(manifest.get("embedding_model") or EMBEDDING_MODEL)
    embed_short = embed_model.split("/")[-1]
    embed_dim = int(manifest.get("embedding_dim", 1024) or 1024)
    llm_model = GROQ_MODEL
    eval_header, eval_rows = _load_eval_sidebar_rows()

    # ── Sidebar ────────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(
            """
        <div style="padding:0.2rem 0 0.8rem">
            <div style="font-size:20px;font-weight:700;color:#e6f1ff">⚕ MediRAG</div>
            <div style="font-size:12px;color:#9eb7d2;margin-top:2px">Merck Manual Clinical QA</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        with st.expander("⚙️ Retrieval Tuning", expanded=False):
            alpha = st.slider(
                "Hybrid Fusion α (Dense vs BM25)",
                min_value=0.0,
                max_value=1.0,
                value=DEFAULT_ALPHA,
                step=0.05,
                help="0.0 = Sparse BM25 only, 1.0 = Dense BGE only, 0.7 = Tuned Hybrid RRF",
            )
            top_k = st.slider(
                "Context Sources (top_k)",
                min_value=3,
                max_value=8,
                value=DEFAULT_TOP_K,
                step=1,
            )

        st.divider()
        st.markdown("### 💡 Clinical Quick Prompts")
        for idx, sample in enumerate(SAMPLE_QUERIES):
            st.button(
                sample,
                key=f"quick_{idx}",
                use_container_width=True,
                on_click=set_example,
                args=(sample,),
            )

        st.divider()
        st.markdown(
            f'<div style="font-size:10px;text-transform:uppercase;letter-spacing:0.1em;color:#9eb7d2;margin-bottom:8px">{escape_html(eval_header)}</div>',
            unsafe_allow_html=True,
        )
        for label, value in eval_rows:
            st.markdown(
                f"""
            <div style="display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid #1f3250">
                <span style="font-size:12px;color:#9eb7d2">{escape_html(label)}</span>
                <span style="font-size:12px;color:#e6f1ff;font-family:'JetBrains Mono',monospace">{escape_html(value)}</span>
            </div>""",
                unsafe_allow_html=True,
            )

        st.markdown(
            """
        <div style="margin-top:1.1rem;font-size:11px;color:#546e8f">
            Built by <span style="color:#9eb7d2">Khushdeep Singh</span>
        </div>""",
            unsafe_allow_html=True,
        )

    # ── Hero Banner ────────────────────────────────────────────────────────────
    st.markdown(
        f"""
        <div class="medirag-hero">
            <h1>⚕ MediRAG · Clinical Evidence Assistant</h1>
            <p>Hybrid Dense (FAISS) + BM25 RRF Retrieval · Delimited Grounded Synthesis · Structural Citation Verification</p>
            <div class="pill-row">
                <span class="pill pill-green">{escape_html(chunk_label)} · 351 Chapters</span>
                <span class="pill">Embed: {escape_html(embed_short)} ({embed_dim}d)</span>
                <span class="pill">Fusion: RRF (α={alpha:.2f})</span>
                <span class="pill">LLM: {escape_html(llm_model)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not artifacts_present():
        st.warning(
            "Local chunks and FAISS index were not found (`index/faiss.index`, "
            f"`data/processed/{CHUNKS_FILENAME}`, `embeddings/ids.json`). "
            "Run `notebooks/kaggle_t4x2_pipeline.ipynb` on Kaggle GPU T4 x2, download "
            "`medirag_indexes.zip`, and extract it into the `MediRAG` root."
        )

    # ── Query Bar ──────────────────────────────────────────────────────────────
    col_in, col_btn, col_clr = st.columns([5.2, 1.2, 0.8], vertical_alignment="bottom")
    with col_in:
        query = st.text_input(
            "Medical Question",
            placeholder="e.g., How does portal hypertension develop in liver fibrosis?",
            label_visibility="collapsed",
            key="query_input",
            max_chars=MAX_QUERY_CHARS,
        )
    with col_btn:
        generate_btn = st.button(
            "⚕ Analyze →",
            key="generate_btn",
            type="primary",
            use_container_width=True,
            disabled=st.session_state.generating,
        )
    with col_clr:
        st.button(
            "Clear",
            key="clear_btn",
            use_container_width=True,
            on_click=clear_workspace,
        )

    # ── Execute Query ──────────────────────────────────────────────────────────
    if generate_btn:
        if not query.strip():
            st.warning("Please enter a medical question first.")
        else:
            st.session_state.generating = True
            try:
                validated_query = validate_query(query)
                _silence_transformers_alias_watcher()
                with st.spinner("Retrieving Merck Manual evidence and synthesizing grounded answer…"):
                    t0 = time.time()
                    if top_k == rag_generator.TOP_K_CONTEXT:
                        answer, retrieved_chunks = rag_generator.generate_answer(
                            validated_query, verbose=False, alpha=alpha
                        )
                    else:
                        answer, retrieved_chunks = rag_generator.generate_answer(
                            validated_query, verbose=False, alpha=alpha, top_k=top_k
                        )
                    elapsed = time.time() - t0
                _silence_transformers_alias_watcher()
                st.session_state["last_run"] = {
                    "query": validated_query,
                    "answer": answer,
                    "chunks": retrieved_chunks,
                    "elapsed": elapsed,
                    "alpha": alpha,
                }
            except InputValidationError as exc:
                st.warning(str(exc))
            except LLMAuthenticationError:
                logger.error("Groq API authentication failure in UI request.")
                st.error(
                    "LLM authentication failed (HTTP 401/403). Please update `GROQ_API_KEY` "
                    "in your local `.env` with a valid rotated key and try again."
                )
            except ArtifactValidationError as exc:
                logger.error("Artifact validation failure: %s", redact_secrets(str(exc)))
                st.error(
                    "Retrieval corpus or index artifacts failed integrity validation. "
                    "Re-extract `medirag_indexes.zip` and run `python main.py verify-artifacts`."
                )
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Unexpected error during answer generation (%s): %s",
                    type(exc).__name__,
                    redact_secrets(str(exc)),
                )
                st.error("Unable to generate an answer right now. Check server logs for details.")
            finally:
                st.session_state.generating = False

    # ── Render Last Run ────────────────────────────────────────────────────────
    last_run = st.session_state.get("last_run")
    if not last_run:
        st.markdown(
            f"""
        <div style="text-align:center;padding:3.2rem 2rem;border:1px dashed #1f3250;border-radius:14px;margin-top:0.8rem">
            <div style="font-size:34px;opacity:0.35;margin-bottom:0.6rem">⚕</div>
            <div style="font-size:14px;color:#9eb7d2;margin-bottom:0.35rem">
                Ask any clinical question or pick a Quick Prompt from the sidebar
            </div>
            <div style="font-size:12px;font-family:'JetBrains Mono',monospace;color:#546e8f">
                Hybrid BGE-large + BM25 RRF &rarr; Top-{top_k} Merck Manual Passages &rarr; Grounded Synthesis
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )
        return

    answer = str(last_run["answer"])
    retrieved_chunks = last_run["chunks"]
    elapsed = float(last_run["elapsed"])
    run_alpha = float(last_run["alpha"])

    answer_clean = clean_display_answer(answer)
    is_not_covered = "not covered in provided context" in answer_clean.lower()

    retrieved_chapter_numbers = [c.get("chapter_number") for c in retrieved_chunks]
    citation_matches = re.findall(r"\[(\d+)\]|【(\d+)(?:†[^】]*)?】", answer_clean)
    cited_numbers = sorted(
        {int(number) for match in citation_matches for number in match if number}
    )
    cited_actual = [
        retrieved_chunks[i - 1].get("chapter_number")
        for i in cited_numbers
        if 0 < i <= len(retrieved_chunks)
    ]

    primary_chapter = retrieved_chapter_numbers[0] if retrieved_chapter_numbers else "—"
    primary_title = str(retrieved_chunks[0].get("chapter_title", "")) if retrieved_chunks else ""
    unique_chapters = len(set(retrieved_chapter_numbers))
    citation_consistent = bool(cited_actual) and set(cited_actual).issubset(
        set(retrieved_chapter_numbers)
    )
    has_citations = len(cited_numbers) > 0
    multi_chapter = unique_chapters > 1

    # ── KPI Strip ──────────────────────────────────────────────────────────────
    status_val = "Not Covered" if is_not_covered else ("Grounded" if has_citations else "Uncited")
    consistency_val = (
        "Verified" if citation_consistent else ("Mismatch" if has_citations else "None")
    )
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Grounding Status", status_val)
    m2.metric("Primary Source", f"Ch. {primary_chapter}")
    m3.metric("Sources Cited", f"{len(cited_numbers)} / {len(retrieved_chunks)}")
    m4.metric("Consistency", consistency_val)
    m5.metric("Latency", f"{elapsed:.2f}s")

    # ── Split Tabs ─────────────────────────────────────────────────────────────
    tab_ans, tab_src, tab_ground = st.tabs(
        [
            "📋 Clinical Answer",
            f"📚 Verified Sources ({len(retrieved_chunks)})",
            "🛡️ Grounding & Retrieval Details",
        ]
    )

    with tab_ans:
        st.markdown('<div class="answer-card">', unsafe_allow_html=True)
        if is_not_covered:
            st.warning(answer_clean)
        else:
            st.markdown(answer_clean, unsafe_allow_html=False)
        st.markdown("</div>", unsafe_allow_html=True)

        if cited_numbers:
            st.markdown(
                build_citation_pills_html(cited_numbers, retrieved_chunks),
                unsafe_allow_html=True,
            )
        st.caption(
            "Educational clinical reference grounded solely in retrieved Merck Manual passages — "
            "not a substitute for professional medical diagnosis or treatment."
        )

    with tab_src:
        if not retrieved_chunks:
            st.info("No source passages were retrieved for this query.")
        for i, chunk in enumerate(retrieved_chunks, 1):
            st.markdown(build_source_header_html(i, chunk), unsafe_allow_html=True)
            with st.expander("View retrieved source passage", expanded=(i == 1)):
                st.markdown(
                    render_source_chunk_html(chunk.get("content", ""), max_chars=MAX_CHUNK_CHARS),
                    unsafe_allow_html=True,
                )

    with tab_ground:
        citations_display = str(cited_numbers) if cited_numbers else "none"
        st.markdown(
            f"""
        <div class="info-card" style="margin-bottom:0.9rem">
            <div class="info-card-label">Primary Source &amp; Retrieval Summary</div>
            <div class="info-row">
                <span class="info-key">Primary Chapter</span>
                <span class="info-value">Ch. {escape_html(primary_chapter)} &mdash; {escape_html(primary_title)}</span>
            </div>
            <div class="info-row">
                <span class="info-key">Unique Chapters Retrieved</span>
                <span class="info-value">{escape_html(unique_chapters)}</span>
            </div>
            <div class="info-row">
                <span class="info-key">In-Text Citations</span>
                <span class="info-value">{escape_html(citations_display)}</span>
            </div>
            <div class="info-row">
                <span class="info-key">Hybrid Fusion Weight (α)</span>
                <span class="info-value">{run_alpha:.2f}</span>
            </div>
            <div class="info-row">
                <span class="info-key">Response Word Count</span>
                <span class="info-value">~{len(answer_clean.split())} words</span>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
        <div class="metric-row">
            {build_chip_html("Citations Found", has_citations, f"{len(cited_numbers)} in-text", "none detected")}
            {build_chip_html("Citation Consistent", citation_consistent, "cited ⊆ retrieved", "mismatch")}
            {build_chip_html("Multi-Chapter", multi_chapter, f"{unique_chapters} chapters", "single chapter")}
            <div class="chip chip-blue">⏱&nbsp;{elapsed:.2f}s</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        if retrieved_chunks:
            st.divider()
            rows = [
                {
                    "Rank": i,
                    "Chunk ID": str(c.get("chunk_id", "")),
                    "Chapter": c.get("chapter_number"),
                    "Title": str(c.get("chapter_title", "")),
                    "RRF Score": round(float(c.get("score", 0.0)), 4),
                    "Cited": "Yes" if i in cited_numbers else "No",
                }
                for i, c in enumerate(retrieved_chunks, 1)
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
