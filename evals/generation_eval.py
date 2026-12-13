"""Generation capture benchmark over 20 balanced clinical queries."""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from typing import Any

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from rag.generator import generate_answer

OUTPUT_FILE = os.path.join(PROJECT_ROOT, "evals", "generation_outputs.json")

GENERATION_QUERIES: list[dict[str, Any]] = [
    {"query": "What are the causes and treatment of migraine?", "relevant_chapter": 178, "tier": 1},
    {"query": "What are the symptoms of Parkinson disease?", "relevant_chapter": 183, "tier": 1},
    {"query": "How is asthma treated?", "relevant_chapter": 191, "tier": 1},
    {"query": "What causes iron deficiency anemia?", "relevant_chapter": 105, "tier": 1},
    {"query": "How is diabetes mellitus managed?", "relevant_chapter": 99, "tier": 1},
    {"query": "What are the risk factors and treatment of hypertension?", "relevant_chapter": 208, "tier": 1},
    {"query": "What causes peptic ulcer disease and how is it treated?", "relevant_chapter": 13, "tier": 1},
    {"query": "A patient presents with recurring severe headaches with nausea and light sensitivity. What is the diagnosis and management?", "relevant_chapter": 178, "tier": 2},
    {"query": "What neurological condition causes resting tremor, rigidity, and bradykinesia?", "relevant_chapter": 183, "tier": 2},
    {"query": "How is reversible airflow obstruction treated in adults?", "relevant_chapter": 191, "tier": 2},
    {"query": "A patient has low hemoglobin and low ferritin — what are the causes and treatment?", "relevant_chapter": 105, "tier": 2},
    {"query": "What clinical signs suggest an underactive thyroid and how is it corrected?", "relevant_chapter": 93, "tier": 2},
    {"query": "What lifestyle and pharmacological interventions reduce blood pressure?", "relevant_chapter": 208, "tier": 2},
    {"query": "What are the first and second line therapies for H. pylori related gastric disease?", "relevant_chapter": 13, "tier": 2},
    {"query": "What mechanisms explain why certain medications worsen thyroid function?", "relevant_chapter": 93, "tier": 3},
    {"query": "How does electrolyte imbalance affect cardiac rhythm?", "relevant_chapter": 97, "tier": 3},
    {"query": "How does portal hypertension develop in patients with liver fibrosis?", "relevant_chapter": 27, "tier": 3},
    {"query": "What clotting cascade abnormalities lead to bleeding in liver disease?", "relevant_chapter": 111, "tier": 3},
    {"query": "What distinguishes angina pectoris from acute myocardial ischemia on presentation?", "relevant_chapter": 210, "tier": 3},
    {"query": "What is the mechanism behind refeeding syndrome in malnourished patients?", "relevant_chapter": 3, "tier": 3},
]


def extract_cited_numbers(text: str) -> list[int]:
    """Extract all [N] citation numbers from generated answer text."""
    return sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})


def chunk_to_dict(chunk: dict[str, Any]) -> dict[str, Any]:
    """Serialize a retrieved chunk to a JSON-safe dict."""
    return {
        "chapter_number": chunk.get("chapter_number"),
        "chapter_title": chunk.get("chapter_title", ""),
        "content_snippet": str(chunk.get("content", ""))[:500],
    }


def main() -> None:
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    all_results: list[dict[str, Any]] = []

    print(f"\n{'═' * 60}")
    print("  MediRAG — Generation Evaluation Data Collection")
    print(f"  Queries : {len(GENERATION_QUERIES)}")
    print(f"  Output  : {OUTPUT_FILE}")
    print(f"{'═' * 60}\n")

    for idx, item in enumerate(GENERATION_QUERIES, 1):
        query = str(item["query"])
        expected_chapter = int(item["relevant_chapter"])
        tier = int(item["tier"])

        print(f"[{idx:02d}/20] Tier {tier} | {query[:72]}")
        answer, retrieved_chunks = generate_answer(query, verbose=False)

        retrieved_chapter_numbers = [c["chapter_number"] for c in retrieved_chunks[:5]]
        cited_numbers = extract_cited_numbers(answer)
        cited_actual_chapters = [
            retrieved_chunks[i - 1]["chapter_number"]
            for i in cited_numbers
            if 0 < i <= len(retrieved_chunks)
        ]
        expected_chapter_cited = expected_chapter in cited_actual_chapters

        all_results.append(
            {
                "id": idx,
                "query": query,
                "tier": tier,
                "expected_chapter": expected_chapter,
                "retrieved_chapters": retrieved_chapter_numbers,
                "retrieved_chunks": [chunk_to_dict(c) for c in retrieved_chunks[:5]],
                "generated_answer": answer,
                "cited_source_numbers": cited_numbers,
                "cited_actual_chapters": cited_actual_chapters,
                "expected_chapter_cited": expected_chapter_cited,
                "timestamp": str(datetime.now(timezone.utc)),
                "manual_accuracy_grade": None,
                "llm_faithfulness": None,
                "llm_completeness": None,
                "llm_medical_accuracy": None,
            }
        )

        hit = "✅" if expected_chapter in retrieved_chapter_numbers else "❌"
        cite = "📎" if expected_chapter_cited else "  "
        print(f"       Retrieved: {retrieved_chapter_numbers}  {hit}")
        print(f"       Cited chapters: {cited_actual_chapters}  {cite}\n")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"{'═' * 60}")
    print(f"✅ Saved {len(all_results)} records → {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
