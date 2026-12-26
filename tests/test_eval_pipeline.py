"""Mocked unit & integration tests for MediRAG's FinRAG-style 4-stage eval suite."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from evals import auto_metrics, generation_eval, ir_metrics, manual_grades, plot_dashboard
from rag.config import EVALS_DIR


def test_golden_dataset_schema_and_tier_balance() -> None:
    ds_path = EVALS_DIR / "golden_dataset.json"
    dataset = json.loads(ds_path.read_text(encoding="utf-8"))
    assert len(dataset) == 48

    ids = [item["id"] for item in dataset]
    assert len(ids) == len(set(ids)), "Duplicate query IDs in golden_dataset.json"

    counts = Counter(item["tier"] for item in dataset)
    assert counts["direct"] == 15
    assert counts["indirect"] == 15
    assert counts["hard"] == 10
    assert counts["unanswerable"] == 8

    for item in dataset:
        assert item["question"].strip()
        assert item["ground_truth"].strip()
        if item["tier"] == "unanswerable":
            assert item["expected_chapter"] is None
            assert item["expected_terms"] == []
        else:
            assert isinstance(item["expected_chapter"], int)
            assert len(item["expected_terms"]) >= 2


def test_ir_metrics_chapter_and_chunk_anchor_plus_resume(tmp_path: Path) -> None:
    # Chapter-deduped MRR puts second chunk of Ch.191 at rank 1 (same chapter),
    # while strict chunk-anchor finds the right passage at rank 2 -> MRR=0.5.
    chunks = [
        {"chunk_id": "191_0", "chapter_number": 191, "chapter_title": "Asthma", "content": "Asthma overview only."},
        {"chunk_id": "191_3", "chapter_number": 191, "chapter_title": "Asthma", "content": "Asthma treated with inhaled corticosteroid."},
        {"chunk_id": "192_0", "chapter_number": 192, "chapter_title": "COPD", "content": "COPD bronchodilator."},
    ]
    ch_hits = [ir_metrics.is_chapter_hit(c, 191) for c in chunks]
    anc_hits = [ir_metrics.is_anchor_hit(c, 191, ["asthma", "inhaled", "corticosteroid"]) for c in chunks]
    dedup = [c["chapter_number"] for c in chunks]

    assert ch_hits == [True, True, False]
    assert anc_hits == [False, True, False]
    assert ir_metrics.mrr(ch_hits, dedup) == 1.0
    assert ir_metrics.mrr(anc_hits) == 0.5
    assert ir_metrics.precision_at_k(anc_hits, 2) == 0.5
    assert ir_metrics.recall_at_k(anc_hits, 5) == 1.0
    assert ir_metrics.ndcg_at_k(anc_hits, 10) == pytest.approx(1.0 / (1.5849625007211563), rel=1e-4)

    ds_path = tmp_path / "ds.json"
    ds_path.write_text(
        json.dumps(
            [
                {
                    "id": "q_01",
                    "tier": "direct",
                    "expected_chapter": 191,
                    "expected_terms": ["asthma", "inhaled", "corticosteroid"],
                    "question": "How is asthma treated?",
                    "ground_truth": "ICS",
                },
                {
                    "id": "q_02",
                    "tier": "unanswerable",
                    "expected_chapter": None,
                    "expected_terms": [],
                    "question": "What is RBI repo rate?",
                    "ground_truth": "Not covered.",
                },
            ]
        ),
        encoding="utf-8",
    )
    out_path = tmp_path / "retrieval_ablation_results.json"
    calls = {"dense": 0, "sparse": 0, "hybrid": 0}

    def fake_dense(q: str, top_k: int = 10, return_results: bool = True) -> list[dict]:
        calls["dense"] += 1
        return chunks

    def fake_sparse(q: str, top_k: int = 10, return_results: bool = True) -> list[dict]:
        calls["sparse"] += 1
        return list(reversed(chunks))

    def fake_hybrid(q: str, alpha: float = 0.7, top_k: int = 10, return_results: bool = True) -> list[dict]:
        calls["hybrid"] += 1
        return [chunks[1], chunks[0], chunks[2]]

    res1 = ir_metrics.run_retrieval_ablation(
        ds_path,
        alphas=(0.7,),
        output_path=out_path,
        resume=True,
        dense_fn=fake_dense,
        sparse_fn=fake_sparse,
        hybrid_fn=fake_hybrid,
    )
    assert res1["provenance"]["chunk_ids_hash"] is not None
    assert res1["dense"]["overall"]["count"] == 1
    assert res1["dense"]["chunk_anchor"]["overall"]["mrr"] == 0.5
    assert res1["hybrid_0.7"]["chunk_anchor"]["overall"]["mrr"] == 1.0
    assert calls == {"dense": 1, "sparse": 1, "hybrid": 1}

    # Second run with resume=True must load from checkpoint without re-calling search functions.
    ir_metrics.run_retrieval_ablation(
        ds_path,
        alphas=(0.7,),
        output_path=out_path,
        resume=True,
        dense_fn=fake_dense,
        sparse_fn=fake_sparse,
        hybrid_fn=fake_hybrid,
    )
    assert calls == {"dense": 1, "sparse": 1, "hybrid": 1}
    assert "Strict Chunk-Anchor" in ir_metrics.format_ir_table(res1)


def test_generation_capture_no_truncation_and_resume_with_ids(tmp_path: Path) -> None:
    long_chunk_text = "asthma " * 380 + "TAIL_MARKER_450_TOKENS"
    assert len(long_chunk_text) > 2500

    ds_path = tmp_path / "ds.json"
    ds_path.write_text(
        json.dumps(
            [
                {
                    "id": "q_01",
                    "tier": "direct",
                    "expected_chapter": 191,
                    "expected_terms": ["asthma"],
                    "question": "How is asthma treated?",
                    "ground_truth": "ICS therapy",
                },
                {
                    "id": "q_02",
                    "tier": "unanswerable",
                    "expected_chapter": None,
                    "expected_terms": [],
                    "question": "Fake drug dose?",
                    "ground_truth": "Not covered.",
                },
            ]
        ),
        encoding="utf-8",
    )
    out_path = tmp_path / "generation_outputs.json"
    seen: list[str] = []

    def fake_gen(q: str, verbose: bool = False, alpha: float = 0.7, top_k: int = 5) -> tuple:
        seen.append(q)
        if "Fake drug" in q:
            return (
                "Not covered in provided context.",
                [{"chunk_id": "1_0", "chapter_number": 1, "chapter_title": "Intro", "content": "Unrelated", "score": 0.01}],
                {"latency_ms": 110.0, "total_tokens": 90, "prompt_tokens": 70, "completion_tokens": 20, "model": "openai/gpt-oss-120b"},
            )
        return (
            "## Overview\nInhaled corticosteroids treat asthma [1].",
            [{"chunk_id": "191_0", "chapter_number": 191, "chapter_title": "Asthma", "content": long_chunk_text, "score": 0.02}],
            {"latency_ms": 220.0, "total_tokens": 180, "prompt_tokens": 140, "completion_tokens": 40, "model": "openai/gpt-oss-120b"},
        )

    # Capture only q_01 first, then capture q_02 with resume=True -> both retained!
    generation_eval.run_generation_capture(
        ds_path, output_path=out_path, delay_sec=0.0, resume=True, ids=["q_01"], generate_fn=fake_gen
    )
    cap = generation_eval.run_generation_capture(
        ds_path, output_path=out_path, delay_sec=0.0, resume=True, ids=["q_02"], generate_fn=fake_gen
    )
    assert len(seen) == 2
    assert cap["total_queries"] == 2
    assert cap["refusal_accuracy"] == 1.0
    assert cap["citation_coverage"] == 1.0
    # Must preserve full text past legacy [:500] snippet cap!
    saved_chunk = cap["records"][0]["retrieved_chunks"][0]["content"]
    assert "TAIL_MARKER_450_TOKENS" in saved_chunk
    assert len(saved_chunk) > 2500
    assert cap["provenance"]["llm_model"] == "openai/gpt-oss-120b"


def test_judge_generous_context_resume_and_unanswerable_skip(tmp_path: Path) -> None:
    big_context = "clinical_detail " * 250 + "END_CONTEXT_MARKER"
    big_answer = "answer_detail " * 140 + "END_ANSWER_MARKER"
    prompt = generation_eval.build_judge_prompt("Q?", big_context, big_answer, ground_truth="GT")
    assert "END_CONTEXT_MARKER" in prompt
    assert "END_ANSWER_MARKER" in prompt

    records = [
        {
            "id": "q_01",
            "tier": "direct",
            "question": "How is asthma treated?",
            "ground_truth": "ICS",
            "generated_answer": "Inhaled corticosteroids [1].",
            "retrieved_chunks": [{"chapter_number": 191, "chapter_title": "Asthma", "content": big_context}],
            "refused": False,
        },
        {
            "id": "q_02",
            "tier": "unanswerable",
            "question": "Fake drug?",
            "ground_truth": "Refuse",
            "generated_answer": "Not covered in provided context.",
            "retrieved_chunks": [],
            "refused": True,
        },
    ]
    fake_client = SimpleNamespace(
        model="qwen/qwen3.8-27b",
        chat=MagicMock(
            return_value=SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content='<think>ok</think>```json\n{"faithfulness":5,"completeness":4,"medical_accuracy":5,"hallucination_flag":false,"reasoning":"Grounded."}\n```'
                        )
                    )
                ]
            )
        ),
    )
    out = tmp_path / "llm_judge_results.json"
    res1 = generation_eval.run_llm_judge(
        records, output_path=out, delay_sec=0.0, resume=True, judge_client=fake_client
    )
    assert res1["judged_count"] == 1
    assert res1["expected_count"] == 1  # unanswerable excluded
    assert res1["avg_medical_accuracy"] == 5.0
    assert fake_client.chat.call_count == 1

    # HTTP 404 NotFoundError (retired judge model) must fail fast in 1 attempt, not retry 3x.
    import groq
    import httpx

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(404, request=req)
    not_found = groq.NotFoundError("model_not_found", response=resp, body={})
    failing_client = SimpleNamespace(
        model="retired-model",
        chat=MagicMock(side_effect=not_found),
    )
    with pytest.raises(RuntimeError, match="HTTP 404"):
        generation_eval.call_judge(
            "Q?",
            "Ctx",
            "Ans",
            judge_client=failing_client,
            retry_delay=0.0,
        )
    assert failing_client.chat.call_count == 1

    # Resume must skip already-judged q_01.
    generation_eval.run_llm_judge(
        records, output_path=out, delay_sec=0.0, resume=True, judge_client=fake_client
    )
    assert fake_client.chat.call_count == 1


def test_auto_metrics_manual_roundtrip_report_and_dashboard(tmp_path: Path) -> None:
    full_ctx = "Inhaled corticosteroids reduce airway inflammation in asthma exacerbations."
    records: list[dict[str, Any]] = [
        {
            "id": "q_01",
            "tier": "direct",
            "question": "How is asthma treated?",
            "expected_chapter": 191,
            "ground_truth": "ICS",
            "retrieved_chapters": [191],
            "retrieved_chunks": [{"chunk_id": "191_0", "chapter_number": 191, "chapter_title": "Asthma", "content": full_ctx}],
            "generated_answer": "Inhaled corticosteroids reduce airway inflammation [1].",
            "refused": False,
            "telemetry": {"latency_ms": 200.0, "total_tokens": 150},
        },
        {
            "id": "q_02",
            "tier": "hard",
            "question": "Hard question?",
            "expected_chapter": 93,
            "ground_truth": "Thyroid",
            "retrieved_chapters": [93],
            "retrieved_chunks": [{"chunk_id": "93_0", "chapter_number": 93, "chapter_title": "Thyroid", "content": "Amiodarone affects thyroid."}],
            "generated_answer": "Amiodarone affects thyroid [9].",  # Out-of-range citation!
            "refused": False,
            "telemetry": {"latency_ms": 400.0, "total_tokens": 250},
        },
        {
            "id": "q_03",
            "tier": "unanswerable",
            "question": "Fake drug?",
            "expected_chapter": None,
            "ground_truth": "Refuse",
            "retrieved_chapters": [1],
            "retrieved_chunks": [{"chunk_id": "1_0", "chapter_number": 1, "chapter_title": "Intro", "content": "Nutrition."}],
            "generated_answer": "Not covered in provided context.",
            "refused": True,
            "telemetry": {"latency_ms": 100.0, "total_tokens": 80},
        },
    ]

    auto_path = tmp_path / "auto_metrics_results.json"
    auto = auto_metrics.compute_auto_metrics(records, output_path=auto_path)
    assert "per_question" in auto
    assert auto["overall"]["refusal_accuracy"] == 1.0
    assert auto["overall"]["false_refusal_rate"] == 0.0
    assert auto["overall"]["citation_consistency"] == 0.5  # [9] caught as inconsistent!
    assert auto["overall"]["structural_grounded_rate"] == 0.5
    assert auto["overall"]["lexical_grounded_rate"] > 0.7

    capture_path = tmp_path / "generation_outputs.json"
    capture_path.write_text(
        json.dumps(
            {
                "total_queries": 3,
                "expected_queries": 3,
                "answerable_count": 2,
                "unanswerable_count": 1,
                "citation_coverage": 1.0,
                "refusal_accuracy": 1.0,
                "total_tokens": 480,
                "avg_latency_ms": 233.3,
                "provenance": {"git_commit": "abc123", "chunk_count": 7443, "pooling": "cls"},
                "records": records,
            }
        ),
        encoding="utf-8",
    )

    judge_path = tmp_path / "llm_judge_results.json"
    judge_path.write_text(
        json.dumps(
            {
                "judge_model": "qwen/qwen3.8-27b",
                "judged_count": 2,
                "expected_count": 2,
                "avg_faithfulness": 4.5,
                "avg_completeness": 4.0,
                "avg_medical_accuracy": 4.0,
                "hallucination_count": 0,
                "hallucination_rate": 0.0,
                "summary": {
                    "overall": {"count": 2, "avg_faithfulness": 4.5, "avg_completeness": 4.0, "avg_medical_accuracy": 4.0},
                    "tier:direct": {"count": 1, "avg_faithfulness": 5.0, "avg_completeness": 5.0, "avg_medical_accuracy": 5.0},
                    "tier:hard": {"count": 1, "avg_faithfulness": 4.0, "avg_completeness": 3.0, "avg_medical_accuracy": 3.0},
                },
                "results": [
                    {"id": "q_01", "tier": "direct", "faithfulness": 5, "completeness": 5, "medical_accuracy": 5, "hallucination_flag": False, "reasoning": "Exact."},
                    {"id": "q_02", "tier": "hard", "faithfulness": 4, "completeness": 3, "medical_accuracy": 3, "hallucination_flag": False, "reasoning": "Bad cite."},
                ],
            }
        ),
        encoding="utf-8",
    )

    ret_path = tmp_path / "retrieval_ablation_results.json"
    ret_path.write_text(
        json.dumps(
            {
                "top_k": 10,
                "dense": {"overall": {"count": 2, "mrr": 0.8, "ndcg@10": 0.85, "recall@5": 1.0, "recall@10": 1.0}, "chunk_anchor": {"overall": {"count": 2, "mrr": 0.65, "ndcg@10": 0.7, "recall@5": 0.75, "recall@10": 1.0}}},
                "hybrid_0.7": {"overall": {"count": 2, "mrr": 0.9, "ndcg@10": 0.92, "recall@5": 1.0, "recall@10": 1.0}, "chunk_anchor": {"overall": {"count": 2, "mrr": 0.8, "ndcg@10": 0.84, "recall@5": 1.0, "recall@10": 1.0}}},
            }
        ),
        encoding="utf-8",
    )

    sheet_path = tmp_path / "manual_grading_sheet.json"
    manual_grades.export_manual_grading_sheet(capture_path, sheet_path=sheet_path, judge_path=judge_path)
    sheet = json.loads(sheet_path.read_text(encoding="utf-8"))
    assert len(sheet["items"]) == 3

    # Missing grade must raise ValueError
    with pytest.raises(ValueError, match="Missing or invalid grades"):
        manual_grades.import_manual_grading_sheet(capture_path, sheet_path=sheet_path)

    for item, grade in zip(sheet["items"], [2, 1, 2], strict=True):
        item["grade"] = grade
    sheet_path.write_text(json.dumps(sheet), encoding="utf-8")

    grades_path = tmp_path / "manual_grades.json"
    report_path = tmp_path / "generation_eval_report.json"
    report = manual_grades.import_manual_grading_sheet(
        capture_path,
        sheet_path=sheet_path,
        grades_path=grades_path,
        auto_path=auto_path,
        judge_path=judge_path,
        retrieval_path=ret_path,
        report_path=report_path,
    )
    assert report["human"]["overall"]["pct_score"] == pytest.approx(83.33, rel=1e-3)
    assert report["human"]["judge_human_pearson_r"] == 1.0
    assert report["auto_metrics"]["overall"]["structural_grounded_rate"] == 0.5
    assert report["llm_judge"]["avg_medical_accuracy"] == 4.0
    assert report["provenance"]["judge_model"] == "qwen/qwen3.8-27b"
    assert all(row["structural_grounded"] is not None for row in report["per_query"] if row["tier"] != "unanswerable")

    dash_path = tmp_path / "evaluation_dashboard.png"
    saved_dash = plot_dashboard.generate_dashboard(report_path=report_path, output_path=dash_path)
    assert saved_dash.is_file()
    assert saved_dash.stat().st_size > 10_000
