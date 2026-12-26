"""Generate MediRAG's single 2x2 clinical evaluation dashboard PNG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rag.config import EVAL_REPORT_PATH, EVALS_DIR

DEFAULT_DASHBOARD_PATH = EVALS_DIR / "evaluation_dashboard.png"

# Distinct clinical dark theme (teal/cyan/emerald/amber palette)
BG = "#08121a"
PANEL = "#0e1d29"
GRID = "#1b3446"
TEXT = "#e6f4f8"
MUTED = "#8bb0c2"
TEAL = "#14b8a6"
CYAN = "#22d3ee"
EMERALD = "#10b981"
AMBER = "#f59e0b"
CORAL = "#f43f5e"
SLATE = "#60a5fa"


def _empty_panel(ax: Any, title: str, message: str = "Pending evaluation data") -> None:
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TEXT, fontsize=11.5, fontweight="bold", pad=10)
    ax.text(0.5, 0.5, message, color=MUTED, ha="center", va="center", fontsize=11, transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(GRID)


def generate_dashboard(
    report_path: Path = EVAL_REPORT_PATH,
    output_path: Path = DEFAULT_DASHBOARD_PATH,
) -> Path:
    """Render a clean 2x2 summary dashboard directly from generation_eval_report.json."""
    if not report_path.is_file():
        raise FileNotFoundError(
            f"Report not found: {report_path}. Complete evaluation stages first."
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    prov = report.get("provenance") or {}
    cap = report.get("capture_summary") or {}
    n_q = cap.get("total_queries") or (report.get("human") or {}).get("total_records") or 0
    chunk_count = prov.get("chunk_count")
    chunk_txt = f"{int(chunk_count):,} Chunks" if chunk_count else "Merck Manual Corpus"

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), facecolor=BG)
    fig.suptitle(
        f"MediRAG — 4-Stage Clinical Evaluation Dashboard ({n_q} Queries · {chunk_txt})",
        color=TEXT,
        fontsize=15.5,
        fontweight="bold",
        y=0.97,
    )

    # ── Panel 1: Retrieval Ablation (Strict Chunk-Anchor when available) ──────
    ax1 = axes[0, 0]
    ret = report.get("retrieval") or {}
    modes = ret.get("modes") or {}
    if modes:
        ax1.set_facecolor(PANEL)
        mode_names = list(modes.keys())
        use_anchor = any(bool((modes[m].get("chunk_anchor") or {}).get("mrr") is not None) for m in mode_names)
        src = {
            m: (modes[m]["chunk_anchor"] if use_anchor and modes[m].get("chunk_anchor") else modes[m])
            for m in mode_names
        }
        metrics = [("MRR", "mrr", TEAL), ("NDCG@10", "ndcg@10", SLATE), ("R@5", "recall@5", CYAN), ("R@10", "recall@10", EMERALD)]
        x = np.arange(len(mode_names))
        width = 0.19
        for idx, (mlabel, mkey, color) in enumerate(metrics):
            vals = [float(src[m].get(mkey, 0.0) or 0.0) for m in mode_names]
            bars = ax1.bar(x + (idx - 1.5) * width, vals, width, label=mlabel, color=color, edgecolor="none")
            for bar, v in zip(bars, vals, strict=True):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.015,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    color=TEXT,
                    fontsize=7.2,
                    fontweight="bold",
                )
        subtitle = "Chunk-Anchor" if use_anchor else "Chapter-Level"
        ans_n = src[mode_names[0]].get("count", 0)
        pretty = [m.replace("hybrid_", "Hybrid\nα=").replace("dense", "Dense\n(BGE-L)").replace("sparse", "Sparse\n(BM25)") for m in mode_names]
        ax1.set_xticks(x)
        ax1.set_xticklabels(pretty, color=TEXT, fontsize=8.8)
        ax1.set_ylim(0, 1.24)
        ax1.set_ylabel("Score", color=MUTED, fontsize=9.5)
        ax1.set_title(f"1. Retrieval Ablation — {subtitle} ({ans_n} Answerable)", color=TEXT, fontsize=11.5, fontweight="bold", pad=10)
        ax1.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.8)
        ax1.set_axisbelow(True)
        ax1.tick_params(colors=MUTED)
        ax1.legend(loc="upper center", ncol=4, facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
        for spine in ax1.spines.values():
            spine.set_color(GRID)
    else:
        _empty_panel(ax1, "1. Retrieval Ablation")

    # ── Panel 2: End-to-End Human 0/1/2 Audit by Tier ─────────────────────────
    ax2 = axes[0, 1]
    human = report.get("human") or {}
    h_tiers = human.get("by_tier") or {}
    h_overall = human.get("overall") or {}
    if h_overall.get("pct_score") is not None:
        ax2.set_facecolor(PANEL)
        tier_order = [t for t in ("direct", "indirect", "hard", "unanswerable") if t in h_tiers]
        tier_order.extend(sorted(t for t in h_tiers if t not in tier_order))
        labels = [f"{t.title()} (n={h_tiers[t]['count']})" for t in tier_order] + [f"Overall (n={h_overall['count']})"]
        vals = [float(h_tiers[t]["pct_score"]) for t in tier_order] + [float(h_overall["pct_score"])]
        colors = [EMERALD, CYAN, AMBER, SLATE, TEAL][: len(vals)]
        y = np.arange(len(labels))[::-1]
        bars = ax2.barh(y, vals, height=0.58, color=colors, edgecolor="none")
        for bar, v in zip(bars, vals, strict=True):
            ax2.text(min(v + 1.8, 108), bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", color=TEXT, fontsize=9, fontweight="bold")
        ax2.set_yticks(y)
        ax2.set_yticklabels(labels, color=TEXT, fontsize=9.2)
        ax2.set_xlim(0, 118)
        ax2.axvline(100, color=GRID, linestyle="--", linewidth=1)
        ax2.set_xlabel("Score (%)", color=MUTED, fontsize=9.5)
        r_val = human.get("judge_human_pearson_r")
        r_note = f" · r={r_val:.2f}" if r_val is not None else ""
        ax2.set_title(f"2. Human 0/1/2 Clinical Audit by Tier ({h_overall['count']}Q{r_note})", color=TEXT, fontsize=11.5, fontweight="bold", pad=10)
        ax2.grid(axis="x", color=GRID, linewidth=0.7, alpha=0.8)
        ax2.set_axisbelow(True)
        ax2.tick_params(colors=MUTED)
        for spine in ax2.spines.values():
            spine.set_color(GRID)
    else:
        _empty_panel(ax2, "2. Human 0/1/2 Clinical Audit by Tier", "Pending manual grades")

    # ── Panel 3: Citation Grounding & Clinical Safety Guardrails ──────────────
    ax3 = axes[1, 0]
    auto = (report.get("auto_metrics") or {}).get("overall") or {}
    guardrail_rows: list[tuple[str, float, str]] = []
    if auto.get("refusal_accuracy") is not None:
        un_n = auto.get("unanswerable_count", 0)
        guardrail_rows.append((f"Unanswerable Refusal (n={un_n})", float(auto["refusal_accuracy"]) * 100, EMERALD))
    if auto.get("citation_consistency") is not None:
        guardrail_rows.append(("Citation Consistency", float(auto["citation_consistency"]) * 100, CYAN))
    if auto.get("citation_presence") is not None:
        guardrail_rows.append(("Citation Presence", float(auto["citation_presence"]) * 100, SLATE))
    if auto.get("false_refusal_rate") is not None:
        guardrail_rows.append(("Answerable Non-Refusal", (1.0 - float(auto["false_refusal_rate"])) * 100, TEAL))
    if auto.get("citation_chapter_hit") is not None:
        guardrail_rows.append(("Citation Chapter Hit", float(auto["citation_chapter_hit"]) * 100, AMBER))
    if auto.get("structural_grounded_rate") is not None:
        guardrail_rows.append(("Structural Grounded", float(auto["structural_grounded_rate"]) * 100, CORAL))

    if guardrail_rows:
        ax3.set_facecolor(PANEL)
        g_labels = [r[0] for r in guardrail_rows]
        g_vals = [r[1] for r in guardrail_rows]
        g_colors = [r[2] for r in guardrail_rows]
        y = np.arange(len(g_labels))[::-1]
        bars = ax3.barh(y, g_vals, height=0.58, color=g_colors, edgecolor="none")
        for bar, v in zip(bars, g_vals, strict=True):
            ax3.text(min(v + 1.8, 108), bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", color=TEXT, fontsize=9, fontweight="bold")
        ax3.set_yticks(y)
        ax3.set_yticklabels(g_labels, color=TEXT, fontsize=9.0)
        ax3.set_xlim(0, 118)
        ax3.axvline(100, color=GRID, linestyle="--", linewidth=1)
        ax3.set_xlabel("Rate (%)", color=MUTED, fontsize=9.5)
        ax3.set_title("3. Grounding, Citation & Clinical Safety Guardrails", color=TEXT, fontsize=11.5, fontweight="bold", pad=10)
        ax3.grid(axis="x", color=GRID, linewidth=0.7, alpha=0.8)
        ax3.set_axisbelow(True)
        ax3.tick_params(colors=MUTED)
        for spine in ax3.spines.values():
            spine.set_color(GRID)
    else:
        _empty_panel(ax3, "3. Grounding, Citation & Clinical Safety Guardrails")

    # ── Panel 4: Cross-Family LLM Judge by Tier ───────────────────────────────
    ax4 = axes[1, 1]
    judge = report.get("llm_judge") or {}
    j_tiers = judge.get("by_tier") or {}
    if judge.get("judged_count"):
        ax4.set_facecolor(PANEL)
        t_keys = [f"tier:{t}" for t in ("direct", "indirect", "hard") if f"tier:{t}" in j_tiers]
        t_keys.extend(sorted(k for k in j_tiers if k not in t_keys))
        groups = [k.replace("tier:", "").title() for k in t_keys] + [f"Overall (N={judge['judged_count']})"]
        faith = [float(j_tiers[k].get("avg_faithfulness") or 0.0) for k in t_keys] + [float(judge.get("avg_faithfulness") or 0.0)]
        comp = [float(j_tiers[k].get("avg_completeness") or 0.0) for k in t_keys] + [float(judge.get("avg_completeness") or 0.0)]
        acc = [float(j_tiers[k].get("avg_medical_accuracy") or 0.0) for k in t_keys] + [float(judge.get("avg_medical_accuracy") or 0.0)]
        x = np.arange(len(groups))
        w = 0.24
        for idx, (label, vals, color) in enumerate(
            [("Faithfulness", faith, EMERALD), ("Completeness", comp, CYAN), ("Med Accuracy", acc, SLATE)]
        ):
            bars = ax4.bar(x + (idx - 1) * w, vals, w, label=label, color=color, edgecolor="none")
            for bar, v in zip(bars, vals, strict=True):
                ax4.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", color=TEXT, fontsize=7.6, fontweight="bold")
        ax4.set_xticks(x)
        ax4.set_xticklabels(groups, color=TEXT, fontsize=9.0)
        ax4.set_ylim(0, 6.25)
        ax4.axhline(5.0, color=GRID, linestyle="--", linewidth=1)
        ax4.set_ylabel("Score (out of 5)", color=MUTED, fontsize=9.5)
        j_model = judge.get("judge_model", "Judge")
        ax4.set_title(f"4. Cross-Family LLM Judge ({j_model})", color=TEXT, fontsize=11.5, fontweight="bold", pad=10)
        ax4.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.8)
        ax4.set_axisbelow(True)
        ax4.tick_params(colors=MUTED)
        ax4.legend(loc="upper center", ncol=3, facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
        for spine in ax4.spines.values():
            spine.set_color(GRID)
    else:
        _empty_panel(ax4, "4. Cross-Family LLM Judge", "Pending LLM judge results")

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return output_path
