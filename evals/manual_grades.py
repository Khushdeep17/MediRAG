"""Interactive CLI for 0/1/2 manual grading and combined evaluation reporting."""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from typing import Any

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

GEN_FILE = "evals/generation_outputs.json"
AUTO_FILE = "evals/auto_metrics_results.json"
JUDGE_FILE = "evals/llm_judge_results.json"
GRADES_FILE = "evals/manual_grades.json"
FINAL_REPORT = "evals/generation_eval_report.json"

INTERACTIVE = True


def run_interactive_grading(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Walk through each answer and collect a 0/1/2 grade from the user."""
    existing: dict[str, Any] = {}
    if os.path.exists(GRADES_FILE):
        with open(GRADES_FILE, encoding="utf-8") as f:
            existing = json.load(f)
        already_graded = sum(1 for v in existing.values() if v is not None)
        if already_graded > 0:
            resume = input(f"\n⚡ Found {already_graded} existing grades. Resume? (y/n): ").strip().lower()
            if resume != "y":
                existing = {}

    grades = dict(existing)

    for rec in records:
        idx = str(rec["id"])
        query = rec["query"]
        ans = rec.get("generated_answer", "")
        tier = rec["tier"]

        if idx in grades and grades[idx] is not None:
            print(f"[{rec['id']:02d}/20] T{tier} ✓ Already graded: {grades[idx]}  |  {query[:60]}")
            continue

        print(f"\n{'─' * 65}\n[{rec['id']:02d}/20] TIER {tier}\nQUERY: {query}\n{'─' * 65}\n{ans}")
        while True:
            raw = input("Grade (0/1/2) or 's' to skip: ").strip().lower()
            if raw in ("s", ""):
                grades[idx] = None
                break
            if raw in ("0", "1", "2"):
                grades[idx] = int(raw)
                break
            print("  ⚠️  Enter 0, 1, 2, or 's'")

        with open(GRADES_FILE, "w", encoding="utf-8") as f:
            json.dump(grades, f, indent=2)

    return grades


def build_final_report(
    records: list[dict[str, Any]],
    grades: dict[str, Any],
    auto_data: dict[str, Any],
    judge_data: dict[str, Any],
) -> dict[str, Any]:
    """Merge manual grades, auto metrics, and LLM judge results into one report."""
    auto_lookup = {str(r.get("id", r.get("question_id"))): r for r in auto_data.get("per_query", [])}
    judge_lookup = {str(r["id"]): r for r in judge_data.get("per_query", [])}

    combined = []
    tier_stats: dict[int, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))

    for rec in records:
        idx = str(rec["id"])
        grade = grades.get(idx)
        auto = auto_lookup.get(idx, {})
        judge = judge_lookup.get(idx, {})
        tier = rec["tier"]

        entry = {
            "id": rec["id"],
            "query": rec["query"],
            "tier": tier,
            "expected_chapter": rec["expected_chapter"],
            "manual_accuracy_grade": grade,
            "grounded_rate": auto.get("structural_grounded"),
            "citation_accuracy": auto.get("citation_correct"),
            "llm_faithfulness": judge.get("llm_faithfulness"),
            "llm_completeness": judge.get("llm_completeness"),
            "llm_medical_accuracy": judge.get("llm_medical_accuracy"),
            "llm_avg_score": judge.get("llm_avg_score"),
            "llm_hallucination_flag": judge.get("llm_hallucination_flag"),
        }
        combined.append(entry)

        if grade is not None:
            tier_stats[tier]["manual_accuracy"].append(grade)
        if entry["llm_faithfulness"] is not None:
            tier_stats[tier]["llm_faithfulness"].append(entry["llm_faithfulness"])

    graded = [e for e in combined if e["manual_accuracy_grade"] is not None]
    judge_valid = [e for e in combined if e["llm_faithfulness"] is not None]

    manual_scores = [e["manual_accuracy_grade"] for e in graded]
    answer_accuracy_pct = round(sum(manual_scores) / (len(manual_scores) * 2) * 100, 1) if manual_scores else None
    fully_correct_pct = round(sum(1 for s in manual_scores if s == 2) / len(manual_scores) * 100, 1) if manual_scores else None

    summary = {
        "n_total": len(records),
        "n_graded_manual": len(graded),
        "answer_accuracy_pct": answer_accuracy_pct,
        "fully_correct_pct": fully_correct_pct,
        "llm_faithfulness": round(float(np.mean([e["llm_faithfulness"] for e in judge_valid])), 2) if judge_valid else None,
        "llm_completeness": round(float(np.mean([e["llm_completeness"] for e in judge_valid])), 2) if judge_valid else None,
        "llm_medical_accuracy": round(float(np.mean([e["llm_medical_accuracy"] for e in judge_valid])), 2) if judge_valid else None,
    }
    return {"summary": summary, "per_query": combined}


def main() -> None:
    if not os.path.exists(GEN_FILE):
        print(f"❌ {GEN_FILE} not found. Run `python main.py eval --stage capture` first.")
        sys.exit(1)

    with open(GEN_FILE, encoding="utf-8") as f:
        records = json.load(f)

    if os.path.exists(AUTO_FILE):
        with open(AUTO_FILE, encoding="utf-8") as f:
            auto_data = json.load(f)
    else:
        auto_data = {"per_query": []}

    if os.path.exists(JUDGE_FILE):
        with open(JUDGE_FILE, encoding="utf-8") as f:
            judge_data = json.load(f)
    else:
        judge_data = {"per_query": []}

    if INTERACTIVE:
        grades = run_interactive_grading(records)
    else:
        with open(GRADES_FILE, encoding="utf-8") as f:
            grades = json.load(f)

    report = build_final_report(records, grades, auto_data, judge_data)
    with open(FINAL_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"✅ Final report saved → {FINAL_REPORT}")


if __name__ == "__main__":
    main()
