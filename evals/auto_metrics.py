"""Automated structural and lexical grounding evaluation."""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from typing import Any

import numpy as np

INPUT_FILE = "evals/generation_outputs.json"
OUTPUT_FILE = "evals/auto_metrics_results.json"

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "of", "in", "on", "at",
    "to", "for", "with", "by", "from", "as", "or", "and", "but", "not",
    "this", "that", "these", "those", "it", "its", "which", "who",
    "what", "how", "when", "where", "patient", "treatment", "disease",
    "condition", "symptoms", "cause", "causes", "used", "also",
}

MIN_TERM_LENGTH = 4


def tokenize(text: str) -> set[str]:
    tokens = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    return {t for t in tokens if t not in STOPWORDS and len(t) >= MIN_TERM_LENGTH}


def lexical_grounded_rate(answer_tokens: set[str], context_tokens: set[str]) -> float:
    if not answer_tokens:
        return 0.0
    return len(answer_tokens & context_tokens) / len(answer_tokens)


def compute_auto_metrics(
    input_file: str = INPUT_FILE,
    output_file: str = OUTPUT_FILE,
) -> dict[str, Any]:
    """Compute automated citation and lexical grounding metrics over captured answers."""
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(input_file, encoding="utf-8") as f:
        data = json.load(f)

    total = len(data)
    retrieval_hits = 0
    citation_accuracy = 0
    citation_consistency = 0
    struct_grounded = 0
    lexical_scores: list[float] = []
    tier_stats: dict[int, dict[str, int]] = defaultdict(lambda: {"count": 0, "citation_correct": 0})
    per_question_results: list[dict[str, Any]] = []

    for idx, item in enumerate(data):
        expected = item["expected_chapter"]
        retrieved = set(item["retrieved_chapters"])
        cited = set(item["cited_actual_chapters"])
        tier = item["tier"]

        tier_stats[tier]["count"] += 1
        retrieval_hit = expected in retrieved
        if retrieval_hit:
            retrieval_hits += 1

        citation_correct = item["expected_chapter_cited"]
        if citation_correct:
            citation_accuracy += 1
            tier_stats[tier]["citation_correct"] += 1

        citation_consistent = cited.issubset(retrieved)
        if citation_consistent:
            citation_consistency += 1

        structural_grounded = retrieval_hit and citation_correct and citation_consistent
        if structural_grounded:
            struct_grounded += 1

        answer = item.get("generated_answer", "")
        chunks = item.get("retrieved_chunks", [])
        context_text = " ".join(c.get("content_snippet", "") for c in chunks)
        lexical_score = lexical_grounded_rate(tokenize(answer), tokenize(context_text))
        lexical_scores.append(lexical_score)

        per_question_results.append(
            {
                "id": item.get("id", idx + 1),
                "tier": tier,
                "retrieval_hit": retrieval_hit,
                "citation_correct": citation_correct,
                "citation_consistent": citation_consistent,
                "structural_grounded": structural_grounded,
                "lexical_grounded_rate": round(float(lexical_score), 3),
            }
        )

    retrieval_rate = retrieval_hits / total if total else 0.0
    citation_rate = citation_accuracy / total if total else 0.0
    consistency_rate = citation_consistency / total if total else 0.0
    struct_grounded_rate = struct_grounded / total if total else 0.0
    hallucination_rate = 1.0 - struct_grounded_rate
    lexical_avg = float(np.mean(lexical_scores)) if lexical_scores else 0.0

    output = {
        "summary": {
            "retrieval_hit_rate": round(retrieval_rate, 3),
            "citation_accuracy": round(citation_rate, 3),
            "citation_consistency": round(consistency_rate, 3),
            "structural_grounded_rate": round(struct_grounded_rate, 3),
            "hallucination_rate": round(hallucination_rate, 3),
            "lexical_grounded_rate": round(lexical_avg, 3),
        },
        "per_question": per_question_results,
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"Retrieval@5 Hit Rate: {retrieval_rate:.2%} | Structural Grounded: {struct_grounded_rate:.2%}")
    print(f"✅ Saved → {output_file}")
    return output


if __name__ == "__main__":
    compute_auto_metrics()
