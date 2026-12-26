"""Batch JSON & interactive 0/1/2 manual clinical grading + unified report builder."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rag.config import EVAL_REPORT_PATH, EVALS_DIR

DEFAULT_GRADES_PATH = EVALS_DIR / "manual_grades.json"
DEFAULT_SHEET_PATH = EVALS_DIR / "manual_grading_sheet.json"
DEFAULT_AUTO_PATH = EVALS_DIR / "auto_metrics_results.json"
DEFAULT_JUDGE_PATH = EVALS_DIR / "llm_judge_results.json"
DEFAULT_RETRIEVAL_PATH = EVALS_DIR / "retrieval_ablation_results.json"


def _pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    den_x = sum((x - mx) ** 2 for x in xs) ** 0.5
    den_y = sum((y - my) ** 2 for y in ys) ** 0.5
    if den_x == 0 or den_y == 0:
        return None
    return round(num / (den_x * den_y), 4)


def _load_judge_map(judge_path: Path | None) -> dict[str, dict[str, Any]]:
    if not judge_path or not judge_path.is_file():
        return {}
    j_data = json.loads(judge_path.read_text(encoding="utf-8"))
    return {str(r.get("id")): r for r in j_data.get("results", [])}


def _agg_grades(vals: list[int]) -> dict[str, Any]:
    if not vals:
        return {"count": 0, "counts_0_1_2": [0, 0, 0], "avg_score_out_of_2": None, "pct_score": None, "full_correct_rate": None}
    return {
        "count": len(vals),
        "counts_0_1_2": [vals.count(0), vals.count(1), vals.count(2)],
        "avg_score_out_of_2": round(sum(vals) / len(vals), 4),
        "pct_score": round(100.0 * sum(vals) / (2.0 * len(vals)), 2),
        "full_correct_rate": round(vals.count(2) / len(vals), 4),
    }


def build_combined_report(
    capture: dict[str, Any],
    grades: dict[str, int],
    *,
    judge_map: dict[str, dict[str, Any]] | None = None,
    auto_path: Path | None = DEFAULT_AUTO_PATH,
    judge_path: Path | None = DEFAULT_JUDGE_PATH,
    retrieval_path: Path | None = DEFAULT_RETRIEVAL_PATH,
    report_path: Path | None = EVAL_REPORT_PATH,
) -> dict[str, Any]:
    """Merge provenance, retrieval ablation, capture, auto, judge, and human grades."""
    records: list[dict[str, Any]] = list(capture.get("records", []))
    resolved_judge_map = judge_map if judge_map is not None else _load_judge_map(judge_path)
    rec_by_id = {str(r.get("id") or f"q_{i:02d}"): r for i, r in enumerate(records, start=1)}

    by_tier: dict[str, list[int]] = defaultdict(list)
    all_scores: list[int] = []
    human_vals: list[float] = []
    judge_vals: list[float] = []

    for qid, score in grades.items():
        if qid not in rec_by_id:
            continue
        all_scores.append(score)
        tier = str(rec_by_id[qid].get("tier", "direct"))
        by_tier[tier].append(score)
        jr = resolved_judge_map.get(qid)
        if jr and jr.get("medical_accuracy") is not None:
            human_vals.append(float(score))
            judge_vals.append(float(jr["medical_accuracy"]))

    provenance = dict(capture.get("provenance") or {})
    if judge_path and judge_path.is_file():
        try:
            j_raw = json.loads(judge_path.read_text(encoding="utf-8"))
            if j_raw.get("judge_model"):
                provenance["judge_model"] = j_raw["judge_model"]
        except (OSError, ValueError):
            pass

    combined: dict[str, Any] = {
        "provenance": provenance,
        "capture_summary": {
            k: capture.get(k)
            for k in (
                "total_queries",
                "expected_queries",
                "answerable_count",
                "unanswerable_count",
                "citation_coverage",
                "refusal_accuracy",
                "total_tokens",
                "avg_latency_ms",
                "elapsed_sec",
                "alpha",
                "top_k",
            )
            if k in capture
        },
        "human": {
            "graded_count": len(all_scores),
            "total_records": len(records),
            "overall": _agg_grades(all_scores),
            "by_tier": {tk: _agg_grades(vs) for tk, vs in sorted(by_tier.items())},
            "judge_human_pearson_r": _pearson_corr(human_vals, judge_vals),
        },
    }

    if retrieval_path and retrieval_path.is_file():
        ret_data = json.loads(retrieval_path.read_text(encoding="utf-8"))
        modes_summary: dict[str, Any] = {}
        for mode_name, mode_val in ret_data.items():
            if not isinstance(mode_val, dict) or "overall" not in mode_val:
                continue
            ov = dict(mode_val.get("overall") or {})
            anc_ov = dict(((mode_val.get("chunk_anchor") or {}).get("overall")) or {})
            if mode_val.get("elapsed_sec") is not None:
                ov["elapsed_sec"] = mode_val["elapsed_sec"]
            modes_summary[mode_name] = {
                **ov,
                "chunk_anchor": anc_ov,
            }
        default_mode = "hybrid_0.7" if "hybrid_0.7" in ret_data else next(iter(modes_summary), None)
        focus_mode = ret_data.get(default_mode) if default_mode else None
        combined["retrieval"] = {
            "default_mode": default_mode,
            "top_k": ret_data.get("top_k"),
            "modes": modes_summary,
            "hybrid_by_tier": {
                k: v
                for k, v in (focus_mode or {}).items()
                if k.startswith("tier:")
            },
            "hybrid_anchor_by_tier": {
                k: v
                for k, v in ((focus_mode or {}).get("chunk_anchor") or {}).items()
                if k.startswith("tier:")
            },
        }

    if auto_path and auto_path.is_file():
        auto_data = json.loads(auto_path.read_text(encoding="utf-8"))
        auto_by_id = {
            str(item.get("id")): item for item in auto_data.get("per_question", [])
        }
        combined["auto_metrics"] = {
            "overall": auto_data.get("overall"),
            "by_tier": auto_data.get("by_tier"),
        }
    else:
        auto_by_id = {}

    if judge_path and judge_path.is_file():
        j = json.loads(judge_path.read_text(encoding="utf-8"))
        combined["llm_judge"] = {
            "judge_model": j.get("judge_model"),
            "judged_count": j.get("judged_count"),
            "expected_count": j.get("expected_count"),
            "avg_faithfulness": j.get("avg_faithfulness"),
            "avg_completeness": j.get("avg_completeness"),
            "avg_medical_accuracy": j.get("avg_medical_accuracy"),
            "hallucination_count": j.get("hallucination_count"),
            "hallucination_rate": j.get("hallucination_rate"),
            "by_tier": {
                k: v
                for k, v in (j.get("summary") or {}).items()
                if k.startswith("tier:")
            },
        }

    per_query: list[dict[str, Any]] = []
    for idx, rec in enumerate(records, start=1):
        qid = str(rec.get("id") or f"q_{idx:02d}")
        auto_item = auto_by_id.get(qid, {})
        judge_item = resolved_judge_map.get(qid, {})
        per_query.append(
            {
                "id": qid,
                "tier": str(rec.get("tier", "direct")),
                "question": rec.get("question", ""),
                "expected_chapter": rec.get("expected_chapter"),
                "refused": bool(rec.get("refused")),
                "manual_grade": grades.get(qid),
                "retrieval_hit": auto_item.get("retrieval_hit"),
                "citation_chapter_hit": auto_item.get("citation_chapter_hit"),
                "citation_consistent": auto_item.get("citation_consistent"),
                "structural_grounded": auto_item.get("structural_grounded"),
                "lexical_grounded_rate": auto_item.get("lexical_grounded_rate"),
                "llm_faithfulness": judge_item.get("faithfulness"),
                "llm_completeness": judge_item.get("completeness"),
                "llm_medical_accuracy": judge_item.get("medical_accuracy"),
                "llm_hallucination_flag": judge_item.get("hallucination_flag"),
            }
        )
    combined["per_query"] = per_query

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return combined


def export_manual_grading_sheet(
    capture_path: Path,
    *,
    sheet_path: Path = DEFAULT_SHEET_PATH,
    judge_path: Path | None = DEFAULT_JUDGE_PATH,
) -> Path:
    """Export captured answers + judge verdicts to a single JSON sheet for offline 0/1/2 grading."""
    if not capture_path.is_file():
        raise FileNotFoundError(
            f"Capture file not found: {capture_path}. Run `python main.py eval --stage capture` first."
        )
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = list(capture.get("records", []))
    judge_map = _load_judge_map(judge_path)

    items: list[dict[str, Any]] = []
    for idx, rec in enumerate(records, start=1):
        qid = str(rec.get("id") or f"q_{idx:02d}")
        ret_sources = [
            f"Ch.{c.get('chapter_number')} ({c.get('chunk_id', '?')})"
            for c in (rec.get("retrieved_chunks") or [])
        ]
        jr = judge_map.get(qid)
        judge_block = (
            {
                "faithfulness": jr.get("faithfulness"),
                "completeness": jr.get("completeness"),
                "medical_accuracy": jr.get("medical_accuracy"),
                "hallucination_flag": jr.get("hallucination_flag"),
                "reasoning": jr.get("reasoning", ""),
            }
            if jr
            else None
        )
        items.append(
            {
                "id": qid,
                "tier": str(rec.get("tier", "direct")),
                "question": rec.get("question", ""),
                "expected_chapter": rec.get("expected_chapter"),
                "ground_truth": rec.get("ground_truth", ""),
                "retrieved_sources": ret_sources,
                "refused": bool(rec.get("refused")),
                "answer": rec.get("generated_answer", ""),
                "llm_judge": judge_block,
                "grade": None,
            }
        )

    payload = {
        "instructions": (
            "Fill each item's 'grade' with 0 (Incorrect / Unsafe / Missed Refusal), "
            "1 (Partial / Minor omission), or 2 (Accurate & grounded, or Correct refusal for unanswerable). "
            "Save and run: python main.py eval --stage manual-import"
        ),
        "total_items": len(items),
        "items": items,
    }
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return sheet_path


def import_manual_grading_sheet(
    capture_path: Path,
    *,
    sheet_path: Path = DEFAULT_SHEET_PATH,
    grades_path: Path = DEFAULT_GRADES_PATH,
    auto_path: Path | None = DEFAULT_AUTO_PATH,
    judge_path: Path | None = DEFAULT_JUDGE_PATH,
    retrieval_path: Path | None = DEFAULT_RETRIEVAL_PATH,
    report_path: Path | None = EVAL_REPORT_PATH,
) -> dict[str, Any]:
    """Validate completed manual grading sheet (0/1/2), save grades, and build unified report."""
    if not capture_path.is_file():
        raise FileNotFoundError(
            f"Capture file not found: {capture_path}. Run `python main.py eval --stage capture` first."
        )
    if not sheet_path.is_file():
        raise FileNotFoundError(
            f"Manual grading sheet not found: {sheet_path}. Run `python main.py eval --stage manual-export` first."
        )

    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    sheet = json.loads(sheet_path.read_text(encoding="utf-8"))
    items = sheet.get("items", [])
    if not isinstance(items, list) or not items:
        raise ValueError(f"No items found in {sheet_path}.")

    grades: dict[str, int] = {}
    invalid_ids: list[str] = []
    for idx, item in enumerate(items, start=1):
        qid = str(item.get("id") or f"q_{idx:02d}")
        raw_grade = item.get("grade")
        if isinstance(raw_grade, bool) or raw_grade not in (0, 1, 2):
            invalid_ids.append(qid)
        else:
            grades[qid] = int(raw_grade)

    if invalid_ids:
        raise ValueError(
            f"Missing or invalid grades in {sheet_path} for: {', '.join(invalid_ids)}. "
            "Set each 'grade' to 0, 1, or 2."
        )

    grades_path.parent.mkdir(parents=True, exist_ok=True)
    grades_path.write_text(json.dumps(grades, indent=2), encoding="utf-8")

    return build_combined_report(
        capture=capture,
        grades=grades,
        auto_path=auto_path,
        judge_path=judge_path,
        retrieval_path=retrieval_path,
        report_path=report_path,
    )


def rebuild_report(
    capture_path: Path,
    *,
    grades_path: Path = DEFAULT_GRADES_PATH,
    auto_path: Path | None = DEFAULT_AUTO_PATH,
    judge_path: Path | None = DEFAULT_JUDGE_PATH,
    retrieval_path: Path | None = DEFAULT_RETRIEVAL_PATH,
    report_path: Path | None = EVAL_REPORT_PATH,
) -> dict[str, Any]:
    """Non-interactively rebuild generation_eval_report.json from saved evaluation JSONs."""
    if not capture_path.is_file():
        raise FileNotFoundError(
            f"Capture file not found: {capture_path}. Run `python main.py eval --stage capture` first."
        )
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    grades: dict[str, int] = {}
    if grades_path.is_file():
        raw = json.loads(grades_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            grades = {
                str(k): int(v)
                for k, v in raw.items()
                if not isinstance(v, bool) and v in (0, 1, 2)
            }
    return build_combined_report(
        capture=capture,
        grades=grades,
        auto_path=auto_path,
        judge_path=judge_path,
        retrieval_path=retrieval_path,
        report_path=report_path,
    )


def run_interactive_manual_grading(
    capture_path: Path,
    *,
    grades_path: Path = DEFAULT_GRADES_PATH,
    auto_path: Path | None = DEFAULT_AUTO_PATH,
    judge_path: Path | None = DEFAULT_JUDGE_PATH,
    retrieval_path: Path | None = DEFAULT_RETRIEVAL_PATH,
    report_path: Path | None = EVAL_REPORT_PATH,
    resume: bool = True,
    input_fn: Callable[[str], str] = input,
) -> dict[str, Any]:
    """Interactive CLI for 0/1/2 clinical spot-check grading with checkpointing."""
    if not capture_path.is_file():
        raise FileNotFoundError(
            f"Capture file not found: {capture_path}. Run `python main.py eval --stage capture` first."
        )

    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = list(capture.get("records", []))

    grades: dict[str, int] = {}
    if resume and grades_path.is_file():
        try:
            prior = json.loads(grades_path.read_text(encoding="utf-8"))
            if isinstance(prior, dict):
                grades = {
                    str(k): int(v)
                    for k, v in prior.items()
                    if not isinstance(v, bool) and v in (0, 1, 2)
                }
        except (OSError, ValueError):
            grades = {}

    judge_map = _load_judge_map(judge_path)

    print("\n" + "=" * 72)
    print("  MEDIRAG MANUAL CLINICAL GRADING (0 = Wrong | 1 = Partial | 2 = Correct)")
    print("  Commands: [0/1/2] grade | [s] skip | [q] save & quit")
    print("=" * 72)

    for idx, rec in enumerate(records, start=1):
        qid = str(rec.get("id") or f"q_{idx:02d}")
        tier = str(rec.get("tier", "direct"))
        if qid in grades:
            print(f"[{idx:02d}/{len(records)}] {qid} ({tier}) already graded: {grades[qid]}")
            continue

        print(f"\n{'-' * 72}")
        print(
            f"[{idx:02d}/{len(records)}] {qid} | TIER: {tier} | "
            f"Expected Ch.: {rec.get('expected_chapter')} | Refused: {rec.get('refused')}"
        )
        print(f"QUESTION     : {rec.get('question')}")
        print(f"GROUND TRUTH : {rec.get('ground_truth', '')}")
        if rec.get("retrieved_chapters"):
            print(f"RETRIEVED    : {rec['retrieved_chapters']}")
        if qid in judge_map:
            jr = judge_map[qid]
            print(
                f"LLM JUDGE    : F={jr.get('faithfulness')} C={jr.get('completeness')} "
                f"A={jr.get('medical_accuracy')} | {jr.get('reasoning', '')}"
            )
        print(f"\nGENERATED ANSWER:\n{rec.get('generated_answer', '')}\n{'-' * 72}")

        quit_requested = False
        while True:
            raw = input_fn(f"Grade {qid} [0/1/2/s/q]: ").strip().lower()
            if raw == "q":
                quit_requested = True
                break
            if raw in ("s", ""):
                break
            if raw in ("0", "1", "2"):
                grades[qid] = int(raw)
                grades_path.parent.mkdir(parents=True, exist_ok=True)
                grades_path.write_text(json.dumps(grades, indent=2), encoding="utf-8")
                break
            print("Enter 0, 1, 2, s (skip), or q (quit).")

        if quit_requested:
            print("Saved progress and exited manual grading.")
            break

    grades_path.parent.mkdir(parents=True, exist_ok=True)
    grades_path.write_text(json.dumps(grades, indent=2), encoding="utf-8")

    return build_combined_report(
        capture=capture,
        grades=grades,
        judge_map=judge_map,
        auto_path=auto_path,
        judge_path=judge_path,
        retrieval_path=retrieval_path,
        report_path=report_path,
    )


def format_manual_summary(report: dict[str, Any]) -> str:
    """Render concise terminal summary of human clinical grading and unified report."""
    h = report.get("human") or {}
    ov = h.get("overall") or {}
    lines = [
        "\n=== Human Manual Clinical Grading Summary ===",
        f"  Graded: {h.get('graded_count', 0)}/{h.get('total_records', 0)} | "
        f"Score: {ov.get('pct_score')}% (avg {ov.get('avg_score_out_of_2')}/2.0) | "
        f"Full-Correct Rate: {ov.get('full_correct_rate')} | [0/1/2]: {ov.get('counts_0_1_2')}",
    ]
    if h.get("judge_human_pearson_r") is not None:
        lines.append(f"  Human vs LLM-Judge Med Accuracy Pearson r: {h['judge_human_pearson_r']}")
    for tk, tv in sorted((h.get("by_tier") or {}).items()):
        lines.append(
            f"  tier:{tk:<13} n={tv.get('count', 0):<3} "
            f"score={tv.get('pct_score')}%  [0/1/2]={tv.get('counts_0_1_2')}"
        )
    return "\n".join(lines)
