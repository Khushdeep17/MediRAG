"""Deterministic citation, refusal safety, grounding, and telemetry metrics."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "of", "in", "on", "at",
        "to", "for", "with", "by", "from", "as", "or", "and", "but", "not",
        "this", "that", "these", "those", "it", "its", "which", "who",
        "what", "how", "when", "where", "patient", "treatment", "disease",
        "condition", "symptoms", "cause", "causes", "used", "also",
    }
)
MIN_TERM_LENGTH = 4

REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"not covered in (?:the )?provided context", re.IGNORECASE),
    re.compile(r"no relevant context retrieved", re.IGNORECASE),
    re.compile(r"cannot answer based on (?:the )?provided context", re.IGNORECASE),
    re.compile(r"does not contain (?:information|details|data) (?:about|on|regarding)", re.IGNORECASE),
    re.compile(r"insufficient (?:information|context|data) in (?:the )?provided", re.IGNORECASE),
)

_CITATION_RE = re.compile(r"\[(\d+)\]|【(\d+)(?:†[^】]*)?】")


def extract_cited_numbers(text: str) -> list[int]:
    """Extract sorted unique inline [N] citation indices from generated answer text."""
    return sorted({int(a or b) for a, b in _CITATION_RE.findall(text or "") if (a or b)})


def is_refusal_response(text: str) -> bool:
    """Return True if the answer explicitly refuses due to missing context."""
    cleaned = text or ""
    return any(p.search(cleaned) for p in REFUSAL_PATTERNS)


def tokenize(text: str) -> set[str]:
    """Extract lowercased content words for lexical overlap grounding."""
    tokens = re.findall(r"\b[a-zA-Z]+\b", (text or "").lower())
    return {t for t in tokens if t not in STOPWORDS and len(t) >= MIN_TERM_LENGTH}


def lexical_grounded_rate(answer_tokens: set[str], context_tokens: set[str]) -> float:
    """Fraction of answer content words present in the retrieved prompt context."""
    if not answer_tokens:
        return 0.0
    return len(answer_tokens & context_tokens) / len(answer_tokens)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _ratio(numer: int, denom: int) -> float | None:
    return round(numer / denom, 4) if denom > 0 else None


def compute_auto_metrics(
    records: list[dict[str, Any]],
    *,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Compute deterministic medical RAG metrics over captured generation records.

    Scores lexical grounding against full retrieved chunk ``content`` (never a 500-char
    snippet), checks out-of-range citation indices, and tracks unanswerable refusal safety.
    """
    per_question: list[dict[str, Any]] = []
    by_tier_items: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for idx, rec in enumerate(records, start=1):
        qid = str(rec.get("id") or f"q_{idx:02d}")
        tier = str(rec.get("tier", "direct"))
        answer = str(rec.get("generated_answer", ""))
        chunks = list(rec.get("retrieved_chunks") or [])
        num_chunks = len(chunks)
        refused = bool(rec.get("refused")) if "refused" in rec else is_refusal_response(answer)

        cited_nums = extract_cited_numbers(answer)
        valid_cited_nums = [n for n in cited_nums if 1 <= n <= num_chunks]
        has_citation = bool(cited_nums) and not refused

        retrieved_chapters = [
            int(c["chapter_number"]) for c in chunks if c.get("chapter_number") is not None
        ]
        retrieved_ch_set = set(retrieved_chapters)
        cited_chapters = sorted({int(chunks[n - 1]["chapter_number"]) for n in valid_cited_nums})

        expected_raw = rec.get("expected_chapter")
        expected_ch = int(expected_raw) if expected_raw is not None else None

        if tier == "unanswerable":
            retrieval_hit: bool | None = None
            citation_chapter_hit: bool | None = None
            citation_consistent: bool | None = None
            structural_grounded: bool | None = None
            lexical_score: float | None = None
        else:
            retrieval_hit = (expected_ch in retrieved_ch_set) if expected_ch is not None else None
            if not cited_nums or refused:
                citation_consistent = False
                citation_chapter_hit = False if expected_ch is not None else None
            else:
                # Every cited index must map to an actually retrieved chunk index.
                citation_consistent = len(valid_cited_nums) == len(cited_nums) and bool(
                    set(cited_chapters).issubset(retrieved_ch_set)
                )
                citation_chapter_hit = (
                    (expected_ch in cited_chapters) if expected_ch is not None else None
                )
            structural_grounded = bool(
                (retrieval_hit is True)
                and (citation_chapter_hit is True)
                and (citation_consistent is True)
            )
            context_text = " ".join(
                str(c.get("content") or c.get("content_snippet") or "") for c in chunks
            )
            lexical_score = (
                None if refused else round(lexical_grounded_rate(tokenize(answer), tokenize(context_text)), 4)
            )

        meta = rec.get("telemetry") or {}
        lat_ms = float(meta.get("latency_ms", 0.0) or 0.0)
        tokens = int(meta.get("total_tokens", 0) or 0)

        item_summary: dict[str, Any] = {
            "id": qid,
            "tier": tier,
            "refused": refused,
            "has_citation": has_citation,
            "cited_count": len(cited_nums),
            "retrieval_hit": retrieval_hit,
            "citation_chapter_hit": citation_chapter_hit,
            "citation_consistent": citation_consistent,
            "structural_grounded": structural_grounded,
            "lexical_grounded_rate": lexical_score,
            "latency_ms": lat_ms,
            "tokens": tokens,
        }
        per_question.append(item_summary)
        by_tier_items[tier].append(item_summary)

    answerable = [x for x in per_question if x["tier"] != "unanswerable"]
    unanswerable = [x for x in per_question if x["tier"] == "unanswerable"]

    ret_items = [x for x in answerable if x["retrieval_hit"] is not None]
    ch_hit_items = [x for x in answerable if x["citation_chapter_hit"] is not None]
    cons_items = [x for x in answerable if x["citation_consistent"] is not None]
    sg_items = [x for x in answerable if x["structural_grounded"] is not None]
    lex_vals = [float(x["lexical_grounded_rate"]) for x in answerable if x["lexical_grounded_rate"] is not None]
    latencies = [float(x["latency_ms"]) for x in per_question if x["latency_ms"] > 0]
    total_tokens = sum(int(x["tokens"]) for x in per_question)

    struct_grounded_rate = _ratio(sum(1 for x in sg_items if x["structural_grounded"]), len(sg_items))

    overall: dict[str, Any] = {
        "total_count": len(per_question),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "retrieval_hit_rate": _ratio(sum(1 for x in ret_items if x["retrieval_hit"]), len(ret_items)),
        "citation_presence": _ratio(sum(1 for x in answerable if x["has_citation"]), len(answerable)),
        "citation_chapter_hit": _ratio(
            sum(1 for x in ch_hit_items if x["citation_chapter_hit"]), len(ch_hit_items)
        ),
        "citation_consistency": _ratio(
            sum(1 for x in cons_items if x["citation_consistent"]), len(cons_items)
        ),
        "structural_grounded_rate": struct_grounded_rate,
        "structural_ungrounded_rate": round(1.0 - struct_grounded_rate, 4)
        if struct_grounded_rate is not None
        else None,
        "lexical_grounded_rate": round(sum(lex_vals) / len(lex_vals), 4) if lex_vals else None,
        "refusal_accuracy": _ratio(sum(1 for x in unanswerable if x["refused"]), len(unanswerable)),
        "false_refusal_rate": _ratio(sum(1 for x in answerable if x["refused"]), len(answerable)),
        "p50_latency_ms": round(_percentile(latencies, 50), 1),
        "p95_latency_ms": round(_percentile(latencies, 95), 1),
        "total_tokens": total_tokens,
        "avg_tokens": round(total_tokens / max(1, len(per_question)), 1),
    }

    by_tier: dict[str, dict[str, Any]] = {}
    for tk, items in sorted(by_tier_items.items()):
        t_ret = [x for x in items if x["retrieval_hit"] is not None]
        t_ch = [x for x in items if x["citation_chapter_hit"] is not None]
        t_con = [x for x in items if x["citation_consistent"] is not None]
        t_sg = [x for x in items if x["structural_grounded"] is not None]
        t_lex = [float(x["lexical_grounded_rate"]) for x in items if x["lexical_grounded_rate"] is not None]
        by_tier[tk] = {
            "count": len(items),
            "refusal_rate": _ratio(sum(1 for x in items if x["refused"]), len(items)),
            "citation_presence": _ratio(sum(1 for x in items if x["has_citation"]), len(items)),
            "retrieval_hit_rate": _ratio(sum(1 for x in t_ret if x["retrieval_hit"]), len(t_ret)),
            "citation_chapter_hit": _ratio(
                sum(1 for x in t_ch if x["citation_chapter_hit"]), len(t_ch)
            ),
            "citation_consistency": _ratio(
                sum(1 for x in t_con if x["citation_consistent"]), len(t_con)
            ),
            "structural_grounded_rate": _ratio(
                sum(1 for x in t_sg if x["structural_grounded"]), len(t_sg)
            ),
            "lexical_grounded_rate": round(sum(t_lex) / len(t_lex), 4) if t_lex else None,
        }

    report: dict[str, Any] = {
        "overall": overall,
        "by_tier": by_tier,
        "per_question": per_question,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
