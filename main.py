"""Unified CLI entrypoint for MediRAG ingestion, indexing, verification, querying, and evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from evals.auto_metrics import compute_auto_metrics
from evals.generation_eval import main as run_generation_capture
from evals.llm_judge import main as run_llm_judge
from evals.manual_grades import main as run_manual_grades
from evals.retrieval_metrics import run_retrieval_eval
from ingestion.chunker import CHUNK_SIZE, OVERLAP, run_chunking_pipeline
from ingestion.clean_text import PDF_PATH as DEFAULT_PDF_PATH
from ingestion.clean_text import run_clean_pipeline
from ingestion.indexer import build_dense_index
from ingestion.section_parser import run_section_parser
from rag.config import DEFAULT_ALPHA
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


def cmd_eval(args: argparse.Namespace) -> None:
    """Run selected evaluation stage(s)."""
    stage = args.stage
    if stage == "retrieval":
        run_retrieval_eval()
    elif stage == "capture":
        run_generation_capture()
    elif stage == "auto":
        compute_auto_metrics()
    elif stage == "judge":
        run_llm_judge()
    elif stage == "manual":
        run_manual_grades()
    elif stage == "score":
        compute_auto_metrics()
        run_llm_judge()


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

    p_ev = sub.add_parser("eval", help="Run retrieval or generation evaluations")
    p_ev.add_argument(
        "--stage",
        required=True,
        choices=["retrieval", "capture", "auto", "judge", "score", "manual"],
    )
    p_ev.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
