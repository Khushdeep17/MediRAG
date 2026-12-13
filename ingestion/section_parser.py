"""Chapter-level parser for the cleaned Merck Manual text corpus."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rag.security import MAX_TEXT_BYTES, PROJECT_ROOT, resolve_safe_path

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "merck_cleaned.txt"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "merck_structured.json"

CHAPTER_REGEX = re.compile(r"^Chapter\s+(\d+)\.\s+(.+)")
MIN_CHAPTER_CHARS = 50


def parse_chapters(text: str) -> list[dict[str, Any]]:
    """Parse cleaned Merck corpus into unique chapter-level records.

    Repeated per-page running headers/footers matching ``Chapter N. Title`` for an
    already-started chapter are skipped rather than splitting the chapter into
    per-page fragments that cause chunk_id collisions.
    """
    records: list[dict[str, Any]] = []
    seen_chapters: set[int] = set()

    current_chapter_number: int | None = None
    current_chapter_title: str | None = None
    current_content: list[str] = []

    def _flush_current() -> None:
        if current_chapter_number is None:
            return
        chapter_text = " ".join(current_content).strip()
        if len(chapter_text) >= MIN_CHAPTER_CHARS:
            records.append(
                {
                    "chapter_number": current_chapter_number,
                    "chapter_title": current_chapter_title,
                    "content": chapter_text,
                    "char_length": len(chapter_text),
                }
            )

    for line in text.splitlines():
        line_stripped = line.strip()
        chapter_match = CHAPTER_REGEX.match(line_stripped)

        if chapter_match:
            matched_num = int(chapter_match.group(1))
            # Skip repeated page headers/footers for the active or already-seen chapter.
            if matched_num == current_chapter_number or matched_num in seen_chapters:
                continue

            _flush_current()
            current_chapter_number = matched_num
            current_chapter_title = chapter_match.group(2).strip()
            current_content = []
            seen_chapters.add(matched_num)
            continue

        if current_chapter_number is None:
            continue

        if line_stripped:
            current_content.append(line_stripped)

    _flush_current()
    return records


def run_section_parser(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
) -> list[dict[str, Any]]:
    """Load cleaned corpus, parse chapters, and save structured JSON."""
    safe_input = resolve_safe_path(
        input_path,
        PROJECT_ROOT,
        must_exist=True,
        max_bytes=MAX_TEXT_BYTES,
        expected_suffixes=(".txt",),
    )
    safe_output = resolve_safe_path(
        output_path,
        PROJECT_ROOT,
        expected_suffixes=(".json",),
    )
    safe_output.parent.mkdir(parents=True, exist_ok=True)

    print("📘 Loading cleaned corpus...")
    text = safe_input.read_text(encoding="utf-8")

    print("🔍 Parsing chapters...")
    records = parse_chapters(text)
    print(f"✅ Total unique chapters parsed: {len(records)}")

    with open(safe_output, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print(f"💾 Structured JSON saved to: {safe_output}")
    return records
