"""Retrieval ablation benchmark (Dense vs Sparse vs Hybrid RRF alpha sweep)."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag.config import (
    DEFAULT_RETRIEVAL_TOP_K,
    EMBEDDING_MODEL,
    GROQ_JUDGE_MODEL,
    GROQ_MODEL,
    MANIFEST_PATH,
)

DEFAULT_ALPHAS: tuple[float, ...] = (0.3, 0.5, 0.7)


def select_dataset_subset(
    dataset: list[dict[str, Any]],
    limit_per_tier: int | None = None,
    ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Filter golden dataset by explicit query IDs and/or per-tier limit."""
    selected = dataset
    if ids:
        wanted = {str(i).strip() for i in ids if str(i).strip()}
        selected = [item for item in selected if str(item.get("id", "")) in wanted]
    if limit_per_tier is None:
        return selected
    counts: dict[str, int] = defaultdict(int)
    limited: list[dict[str, Any]] = []
    for item in selected:
        tier = str(item.get("tier", "direct"))
        if counts[tier] < limit_per_tier:
            limited.append(item)
            counts[tier] += 1
    return limited


def build_eval_provenance(
    *,
    manifest_path: Path = MANIFEST_PATH,
    embedding_model: str | None = None,
    llm_model: str | None = None,
    judge_model: str | None = None,
) -> dict[str, Any]:
    """Capture git state, index manifest fingerprint, active models, and UTC timestamp."""
    git_commit = "unknown"
    git_dirty = False
    try:
        git_bin = shutil.which("git")
        if git_bin:
            git_commit = (
                subprocess.check_output([git_bin, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
                .decode("utf-8")
                .strip()
            )
            git_dirty = bool(
                subprocess.check_output(
                    [git_bin, "status", "--porcelain"], stderr=subprocess.DEVNULL
                )
                .decode("utf-8")
                .strip()
            )
    except (OSError, subprocess.SubprocessError):
        pass

    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                manifest = loaded
        except (OSError, ValueError):
            manifest = {}

    return {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "chunk_ids_hash": str(manifest.get("chunk_ids_hash", "")),
        "chunk_count": manifest.get("chunk_count"),
        "chunk_size": manifest.get("chunk_size"),
        "overlap": manifest.get("overlap"),
        "pooling": manifest.get("pooling"),
        "embedding_model": embedding_model or manifest.get("embedding_model") or EMBEDDING_MODEL,
        "llm_model": llm_model or GROQ_MODEL,
        "judge_model": judge_model or GROQ_JUDGE_MODEL,
        "date": datetime.now(timezone.utc).isoformat(),
    }


def is_chapter_hit(chunk: dict[str, Any], expected_chapter: int) -> bool:
    """Return True if a retrieved chunk comes from the expected Merck chapter."""
    try:
        return int(chunk.get("chapter_number", -1)) == int(expected_chapter)
    except (TypeError, ValueError):
        return False


def is_anchor_hit(
    chunk: dict[str, Any],
    expected_chapter: int,
    expected_terms: Sequence[str],
    min_term_hits: int | None = None,
) -> bool:
    """Return True if chunk matches expected_chapter AND contains anchor clinical terms.

    This stricter chunk-level check prevents chapter-level saturation when a chapter
    spans dozens of passages.
    """
    if not is_chapter_hit(chunk, expected_chapter):
        return False
    terms = [t.strip().lower() for t in expected_terms if str(t).strip()]
    if not terms:
        return True
    required = min_term_hits if min_term_hits is not None else min(2, len(terms))
    content = str(chunk.get("content", "")).lower()
    matched = sum(1 for term in terms if term in content)
    return matched >= required


def recall_at_k(hits: Sequence[bool], k: int) -> float:
    """Binary hit-rate recall@k for a single relevant chapter/passage target."""
    if k <= 0 or not hits:
        return 0.0
    return 1.0 if any(hits[:k]) else 0.0


def precision_at_k(hits: Sequence[bool], k: int) -> float:
    """Fraction of top-k retrieved passages matching the relevance criterion."""
    if k <= 0:
        return 0.0
    return sum(1 for h in hits[:k] if h) / k


def mrr(hits: Sequence[bool], dedup_keys: Sequence[Any] | None = None) -> float:
    """Mean reciprocal rank (optionally deduplicated by chapter key)."""
    if dedup_keys is None:
        for rank, is_hit in enumerate(hits, start=1):
            if is_hit:
                return 1.0 / rank
        return 0.0

    seen: set[Any] = set()
    rank = 0
    for is_hit, key in zip(hits, dedup_keys, strict=True):
        if key in seen:
            continue
        seen.add(key)
        rank += 1
        if is_hit:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(hits: Sequence[bool], k: int, dedup_keys: Sequence[Any] | None = None) -> float:
    """Binary-relevance NDCG@k (optionally deduplicated by chapter key)."""
    if k <= 0:
        return 0.0
    if dedup_keys is None:
        for rank, is_hit in enumerate(hits[:k], start=1):
            if is_hit:
                return 1.0 / math.log2(rank + 1)
        return 0.0

    seen: set[Any] = set()
    pos = 0
    for is_hit, key in zip(hits, dedup_keys, strict=True):
        if key in seen:
            continue
        seen.add(key)
        pos += 1
        if pos > k:
            break
        if is_hit:
            return 1.0 / math.log2(pos + 1)
    return 0.0


def compute_ir_summary(
    records: list[tuple[Sequence[bool], Sequence[Any] | None, str]],
    ks: Iterable[int] = (5, 10),
) -> dict[str, dict[str, Any]]:
    """Aggregate overall and tier-wise IR metrics from (hits, dedup_keys, tier) tuples."""
    if not records:
        return {}
    k_list = list(ks)

    def _agg(subset: list[tuple[Sequence[bool], Sequence[Any] | None, str]]) -> dict[str, Any]:
        n = len(subset)
        out: dict[str, Any] = {
            "count": n,
            "mrr": round(sum(mrr(h, dk) for h, dk, _ in subset) / n, 4),
            "ndcg@10": round(sum(ndcg_at_k(h, 10, dk) for h, dk, _ in subset) / n, 4),
        }
        for k in k_list:
            out[f"recall@{k}"] = round(sum(recall_at_k(h, k) for h, _, _ in subset) / n, 4)
            out[f"precision@{k}"] = round(sum(precision_at_k(h, k) for h, _, _ in subset) / n, 4)
        return out

    summary: dict[str, dict[str, Any]] = {"overall": _agg(records)}
    for tier in sorted({t for _, _, t in records}):
        subset = [r for r in records if r[2] == tier]
        if subset:
            summary[f"tier:{tier}"] = _agg(subset)
    return summary


def _mode_label_for_alpha(alpha: float) -> str:
    return f"hybrid_{alpha:g}"


def run_retrieval_ablation(
    dataset_path: Path,
    *,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    modes: Sequence[str] | None = None,
    top_k: int = DEFAULT_RETRIEVAL_TOP_K,
    resume: bool = True,
    limit_per_tier: int | None = None,
    ids: Sequence[str] | None = None,
    output_path: Path | None = None,
    dense_fn: Any = None,
    sparse_fn: Any = None,
    hybrid_fn: Any = None,
) -> dict[str, Any]:
    """Benchmark Dense vs Sparse vs Hybrid RRF alpha sweep with per-mode checkpointing."""
    if dense_fn is None or sparse_fn is None or hybrid_fn is None:
        from retrieval.dense import dense_search
        from retrieval.fusion import hybrid_search
        from retrieval.sparse import sparse_search

        dense_fn = dense_fn or dense_search
        sparse_fn = sparse_fn or sparse_search
        hybrid_fn = hybrid_fn or hybrid_search

    raw_dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset = select_dataset_subset(raw_dataset, limit_per_tier=limit_per_tier, ids=ids)
    answerable = [
        item
        for item in dataset
        if item.get("tier") != "unanswerable" and item.get("expected_chapter") is not None
    ]

    all_configs: list[tuple[str, Any]] = [
        ("dense", lambda q: dense_fn(q, top_k=top_k, return_results=True)),
        ("sparse", lambda q: sparse_fn(q, top_k=top_k, return_results=True)),
    ]
    for alpha in alphas:
        a_val = float(alpha)
        all_configs.append(
            (
                _mode_label_for_alpha(a_val),
                lambda q, a=a_val: hybrid_fn(q, alpha=a, top_k=top_k, return_results=True),
            )
        )

    if modes:
        wanted = {m.strip() for m in modes if m.strip()}
        configs = [cfg for cfg in all_configs if cfg[0] in wanted]
    else:
        configs = all_configs

    ablation: dict[str, Any] = {}
    if resume and output_path is not None and output_path.is_file():
        try:
            loaded = json.loads(output_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                ablation = loaded
        except (OSError, ValueError):
            ablation = {}

    def _save() -> None:
        ablation["provenance"] = build_eval_provenance()
        ablation["top_k"] = top_k
        ablation["answerable_count"] = len(answerable)
        if output_path is None:
            return
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(ablation, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[Retrieval Eval] {len(answerable)} answerable queries "
        f"(of {len(dataset)} selected) | top_k={top_k} | modes={[c[0] for c in configs]}",
        flush=True,
    )

    for label, search_fn in configs:
        prior = ablation.get(label)
        if (
            resume
            and isinstance(prior, dict)
            and (prior.get("overall") or {}).get("count") == len(answerable)
            and ablation.get("top_k") == top_k
        ):
            ov = prior.get("overall") or {}
            print(
                f"[{label}] resumed from checkpoint -> "
                f"Ch MRR={ov.get('mrr')} R@5={ov.get('recall@5')} R@10={ov.get('recall@10')}",
                flush=True,
            )
            continue

        t0 = time.perf_counter()
        chapter_records: list[tuple[Sequence[bool], Sequence[Any] | None, str]] = []
        anchor_records: list[tuple[Sequence[bool], Sequence[Any] | None, str]] = []

        for idx, item in enumerate(answerable, start=1):
            query = str(item["question"])
            expected_ch = int(item["expected_chapter"])
            expected_terms = list(item.get("expected_terms") or [])
            tier = str(item.get("tier", "direct"))

            results = list(search_fn(query))
            dedup_keys = [r.get("chapter_number") for r in results]
            ch_hits = [is_chapter_hit(r, expected_ch) for r in results]
            anc_hits = [is_anchor_hit(r, expected_ch, expected_terms) for r in results]

            chapter_records.append((ch_hits, dedup_keys, tier))
            anchor_records.append((anc_hits, None, tier))

            if idx == len(answerable) or idx % 10 == 0:
                print(
                    f"  [{label} {idx}/{len(answerable)}] "
                    f"ch_r5={recall_at_k(ch_hits, 5):.0f} anc_r5={recall_at_k(anc_hits, 5):.0f}",
                    flush=True,
                )

        chapter_summary = compute_ir_summary(chapter_records)
        anchor_summary = compute_ir_summary(anchor_records)
        elapsed = round(time.perf_counter() - t0, 2)

        entry: dict[str, Any] = {
            **chapter_summary,
            "chunk_anchor": anchor_summary,
            "elapsed_sec": elapsed,
        }
        ablation[label] = entry
        _save()

        cov = chapter_summary.get("overall", {})
        aov = anchor_summary.get("overall", {})
        print(
            f"[{label}] done in {elapsed:.2f}s | "
            f"Ch: R@5={cov.get('recall@5')} R@10={cov.get('recall@10')} MRR={cov.get('mrr')} | "
            f"Anchor: R@5={aov.get('recall@5')} R@10={aov.get('recall@10')} MRR={aov.get('mrr')}",
            flush=True,
        )

    _save()
    return ablation


def format_ir_table(ablation: dict[str, Any]) -> str:
    """Format chapter-level and strict chunk-anchor IR tables for terminal inspection."""
    mode_keys = [k for k, v in ablation.items() if isinstance(v, dict) and "overall" in v]
    lines = [
        "\n=== Retrieval Ablation — Chapter-Level (Deduplicated Rank) ===",
        f"{'Mode':<14} {'N':>4} {'R@5':>7} {'R@10':>7} {'P@5':>7} {'MRR':>7} {'NDCG@10':>8} {'Time':>7}",
        "-" * 69,
    ]
    for mode_key in mode_keys:
        entry = ablation[mode_key]
        ov = entry.get("overall") or {}
        lines.append(
            f"{mode_key:<14} {ov.get('count', 0):>4} "
            f"{ov.get('recall@5', 0.0):>7.4f} {ov.get('recall@10', 0.0):>7.4f} "
            f"{ov.get('precision@5', 0.0):>7.4f} {ov.get('mrr', 0.0):>7.4f} "
            f"{ov.get('ndcg@10', 0.0):>8.4f} {entry.get('elapsed_sec', 0.0):>6.2f}s"
        )

    lines.append("\n=== Retrieval Ablation — Strict Chunk-Anchor (Chapter + Clinical Terms) ===")
    lines.append(f"{'Mode':<14} {'N':>4} {'R@5':>7} {'R@10':>7} {'P@5':>7} {'MRR':>7} {'NDCG@10':>8}")
    lines.append("-" * 61)
    for mode_key in mode_keys:
        aov = ((ablation[mode_key].get("chunk_anchor") or {}).get("overall")) or {}
        lines.append(
            f"{mode_key:<14} {aov.get('count', 0):>4} "
            f"{aov.get('recall@5', 0.0):>7.4f} {aov.get('recall@10', 0.0):>7.4f} "
            f"{aov.get('precision@5', 0.0):>7.4f} {aov.get('mrr', 0.0):>7.4f} "
            f"{aov.get('ndcg@10', 0.0):>8.4f}"
        )

    focus_key = "hybrid_0.7" if "hybrid_0.7" in ablation else (mode_keys[-1] if mode_keys else None)
    if focus_key:
        lines.append(f"\n--- {focus_key} Chunk-Anchor Tier Breakdown ---")
        anc_block = ablation[focus_key].get("chunk_anchor") or {}
        for tk in sorted(k for k in anc_block if k.startswith("tier:")):
            tv = anc_block[tk]
            lines.append(
                f"  {tk:<14} n={tv.get('count', 0):<3} "
                f"R@5={tv.get('recall@5', 0.0):.4f} R@10={tv.get('recall@10', 0.0):.4f} "
                f"MRR={tv.get('mrr', 0.0):.4f} NDCG@10={tv.get('ndcg@10', 0.0):.4f}"
            )
    return "\n".join(lines)
