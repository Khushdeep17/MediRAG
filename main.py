"""Unified CLI entrypoint for MediRAG ingestion, indexing, verification, querying, and evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evals.auto_metrics import compute_auto_metrics
from evals.generation_eval import (
    format_generation_tables,
    run_generation_capture,
    run_llm_judge,
)
from evals.ir_metrics import DEFAULT_ALPHAS, format_ir_table, run_retrieval_ablation
from evals.manual_grades import (
    export_manual_grading_sheet,
    format_manual_summary,
    import_manual_grading_sheet,
    rebuild_report,
    run_interactive_manual_grading,
)
from evals.plot_dashboard import generate_dashboard
from ingestion.chunker import CHUNK_SIZE, OVERLAP, run_chunking_pipeline
from ingestion.clean_text import PDF_PATH as DEFAULT_PDF_PATH
from ingestion.clean_text import run_clean_pipeline
from ingestion.indexer import build_dense_index
from ingestion.section_parser import run_section_parser
from rag.config import DEFAULT_ALPHA, DEFAULT_TOP_K, EVALS_DIR
from rag.generator import generate_answer
from rag.security import (
    ArtifactValidationError,
    InputValidationError,
    LLMAuthenticationError,
    redact_secrets,
)
from retrieval.dense import verify_local_artifacts


def cmd_ingest(args: argparse.Namespace) -> None:
    """Clean PDF, parse chapters, and create BGE token chunks."""
    pdf_path = Path(args.pdf)
    run_clean_pipeline(pdf_path=pdf_path)
    run_section_parser()
    run_chunking_pipeline(chunk_size=args.chunk_size, overlap=args.overlap)


def cmd_index(args: argparse.Namespace) -> None:
    """Embed chunks and build FAISS index + manifest."""
    build_dense_index(device=args.device, batch_size=args.batch_size)


def cmd_build_all(args: argparse.Namespace) -> None:
    """Run full ingestion + indexing + artifact verification pipeline."""
    cmd_ingest(args)
    cmd_index(args)
    status = verify_local_artifacts()
    print(f"🎉 Build & verification complete: {status}")


def cmd_verify_artifacts(_args: argparse.Namespace) -> None:
    """Verify local chunks, FAISS index, IDs, and manifest alignment."""
    try:
        status = verify_local_artifacts()
    except ArtifactValidationError as exc:
        print(f"[MediRAG Artifact Error] {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    print(f"✅ Artifacts verified: {status}")


def cmd_query(args: argparse.Namespace) -> None:
    """Run live hybrid retrieval + Groq grounded generation for one question."""
    try:
        answer, sources = generate_answer(
            args.question,
            verbose=args.verbose,
            alpha=args.alpha,
        )
    except (LLMAuthenticationError, ArtifactValidationError, InputValidationError) as exc:
        print(f"[MediRAG Error] {redact_secrets(str(exc))}", file=sys.stderr)
        raise SystemExit(2) from exc

    print("\n=== Answer ===")
    print(answer)
    print("\n=== Sources ===")
    for i, chunk in enumerate(sources, 1):
        print(f"  [{i}] Ch. {chunk['chapter_number']} — {chunk['chapter_title']}")


def _load_capture_records(capture_path: Path) -> list[dict]:
    if not capture_path.is_file():
        raise FileNotFoundError(
            f"Captured outputs not found at '{capture_path}'. "
            "Run `python main.py eval --stage capture` first."
        )
    data = json.loads(capture_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return list(data.get("records", []))
    return list(data)


def cmd_eval(args: argparse.Namespace) -> None:
    """Run modular, resumable retrieval, generation, grading, and dashboard stages."""
    dataset_path = Path(args.dataset)
    out_dir = Path(args.output_dir)
    prefix = args.output_prefix
    resume = not args.fresh
    ids = [i.strip() for i in args.ids.split(",") if i.strip()] if args.ids else None
    modes = [m.strip() for m in args.modes.split(",") if m.strip()] if args.modes else None
    alphas = (
        tuple(float(a.strip()) for a in args.alphas.split(",") if a.strip())
        if args.alphas
        else DEFAULT_ALPHAS
    )

    ablation_out = out_dir / f"{prefix}retrieval_ablation_results.json"
    capture_out = (
        Path(args.capture_file)
        if args.capture_file
        else (out_dir / f"{prefix}generation_outputs.json")
    )
    auto_out = out_dir / f"{prefix}auto_metrics_results.json"
    judge_out = out_dir / f"{prefix}llm_judge_results.json"
    grades_out = out_dir / f"{prefix}manual_grades.json"
    sheet_out = (
        Path(args.sheet) if args.sheet else (out_dir / f"{prefix}manual_grading_sheet.json")
    )
    report_out = out_dir / f"{prefix}generation_eval_report.json"
    dashboard_out = out_dir / f"{prefix}evaluation_dashboard.png"

    stage = args.stage
    stages = ["auto", "judge"] if stage == "score" else [stage]

    try:
        if "retrieval" in stages:
            ablation = run_retrieval_ablation(
                dataset_path,
                alphas=alphas,
                modes=modes,
                top_k=args.retrieval_k,
                resume=resume,
                limit_per_tier=args.limit_per_tier,
                ids=ids,
                output_path=ablation_out,
            )
            print(format_ir_table(ablation))

        capture_res = None
        if "capture" in stages:
            capture_res = run_generation_capture(
                dataset_path,
                output_path=capture_out,
                alpha=args.alpha,
                top_k=args.top_k,
                delay_sec=args.delay,
                resume=resume,
                limit_per_tier=args.limit_per_tier,
                ids=ids,
            )

        auto_res = None
        if "auto" in stages:
            records = _load_capture_records(capture_out)
            auto_res = compute_auto_metrics(records, output_path=auto_out)

        judge_res = None
        if "judge" in stages:
            records = _load_capture_records(capture_out)
            judge_res = run_llm_judge(
                records,
                output_path=judge_out,
                judge_model=args.judge_model,
                delay_sec=args.delay,
                resume=resume,
                ids=ids,
            )

        if any(x is not None for x in (capture_res, auto_res, judge_res)):
            print(format_generation_tables(capture=capture_res, auto=auto_res, judge=judge_res))

        if "manual-export" in stages:
            exported = export_manual_grading_sheet(
                capture_out,
                sheet_path=sheet_out,
                judge_path=judge_out,
            )
            print(
                f"Exported batch manual grading sheet to {exported}. "
                "Fill each 'grade' (0/1/2) and run `python main.py eval --stage manual-import`."
            )

        if "manual-import" in stages:
            report = import_manual_grading_sheet(
                capture_out,
                sheet_path=sheet_out,
                grades_path=grades_out,
                auto_path=auto_out,
                judge_path=judge_out,
                retrieval_path=ablation_out,
                report_path=report_out,
            )
            print(format_manual_summary(report))

        if "manual" in stages:
            report = run_interactive_manual_grading(
                capture_out,
                grades_path=grades_out,
                auto_path=auto_out,
                judge_path=judge_out,
                retrieval_path=ablation_out,
                report_path=report_out,
                resume=resume,
            )
            print(format_manual_summary(report))

        if "report" in stages:
            report = rebuild_report(
                capture_out,
                grades_path=grades_out,
                auto_path=auto_out,
                judge_path=judge_out,
                retrieval_path=ablation_out,
                report_path=report_out,
            )
            print(format_manual_summary(report))

        if "dashboard" in stages:
            saved = generate_dashboard(report_path=report_out, output_path=dashboard_out)
            print(f"✅ Dashboard saved → {saved}")
    except (LLMAuthenticationError, ArtifactValidationError, InputValidationError, FileNotFoundError) as exc:
        print(f"[MediRAG Eval Error] {redact_secrets(str(exc))}", file=sys.stderr)
        raise SystemExit(2) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="MediRAG CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Clean PDF, parse chapters, and generate chunks")
    p_ing.add_argument("--pdf", default=str(DEFAULT_PDF_PATH))
    p_ing.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    p_ing.add_argument("--overlap", type=int, default=OVERLAP)
    p_ing.set_defaults(func=cmd_ingest)

    p_idx = sub.add_parser("index", help="Build FAISS dense index and manifest from chunks")
    p_idx.add_argument("--device", default=None, help="cuda or cpu (auto-detected if omitted)")
    p_idx.add_argument("--batch-size", type=int, default=None)
    p_idx.set_defaults(func=cmd_index)

    p_all = sub.add_parser("build-all", help="Run full ingest + index + verify pipeline")
    p_all.add_argument("--pdf", default=str(DEFAULT_PDF_PATH))
    p_all.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    p_all.add_argument("--overlap", type=int, default=OVERLAP)
    p_all.add_argument("--device", default=None)
    p_all.add_argument("--batch-size", type=int, default=None)
    p_all.set_defaults(func=cmd_build_all)

    p_ver = sub.add_parser("verify-artifacts", help="Verify extracted Kaggle index & chunk files")
    p_ver.set_defaults(func=cmd_verify_artifacts)

    p_q = sub.add_parser("query", help="Run a grounded medical QA query")
    p_q.add_argument("question", help="Medical question")
    p_q.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Dense RRF weight in [0, 1]")
    p_q.add_argument("--verbose", action="store_true")
    p_q.set_defaults(func=cmd_query)

    p_ev = sub.add_parser("eval", help="Run modular, resumable retrieval & generation evaluations")
    p_ev.add_argument(
        "--stage",
        required=True,
        choices=[
            "retrieval",
            "capture",
            "auto",
            "judge",
            "score",
            "manual",
            "manual-export",
            "manual-import",
            "report",
            "dashboard",
        ],
    )
    p_ev.add_argument("--dataset", default=str(EVALS_DIR / "golden_dataset.json"))
    p_ev.add_argument("--sheet", default=None, help="Override path for manual-export / manual-import JSON sheet")
    p_ev.add_argument("--capture-file", default=None, help="Override path to generation_outputs.json")
    p_ev.add_argument("--output-dir", default=str(EVALS_DIR))
    p_ev.add_argument("--output-prefix", default="")
    p_ev.add_argument("--limit-per-tier", type=int, default=None)
    p_ev.add_argument("--ids", default=None, help="Comma-separated query IDs (e.g. q_01,q_05)")
    p_ev.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Dense RRF weight for capture")
    p_ev.add_argument("--alphas", default=None, help="Comma-separated RRF alphas for retrieval sweep")
    p_ev.add_argument("--modes", default=None, help="Comma-separated retrieval modes (dense,sparse,hybrid_0.7)")
    p_ev.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Context chunks per query in capture")
    p_ev.add_argument("--retrieval-k", type=int, default=10, help="Top-K evaluated in retrieval ablation")
    p_ev.add_argument("--delay", type=float, default=3.0, help="Delay seconds between Groq API calls")
    p_ev.add_argument("--judge-model", default=None, help="Override cross-family judge model")
    p_ev.add_argument("--fresh", action="store_true", help="Ignore checkpoints and re-run from scratch")
    p_ev.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
