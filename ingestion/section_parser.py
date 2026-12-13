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


def parse_chapters(text: str) -> list[dict[str, Any]]:
    """Parse cleaned Merck corpus into deterministic chapter-level records."""
    records: list[dict[str, Any]] = []

    current_chapter_number: int | None = None
    current_chapter_title: str | None = None
    current_content: list[str] = []

    for line in text.splitlines():
        line_stripped = line.strip()
        chapter_match = CHAPTER_REGEX.match(line_stripped)

        if chapter_match:
            if current_chapter_number is not None:
                chapter_text = " ".join(current_content).strip()
                if chapter_text:
                    records.append(
                        {
                            "chapter_number": current_chapter_number,
                            "chapter_title": current_chapter_title,
                            "content": chapter_text,
                            "char_length": len(chapter_text),
                        }
                    )

            current_chapter_number = int(chapter_match.group(1))
            current_chapter_title = chapter_match.group(2).strip()
            current_content = []
            continue

        if current_chapter_number is None:
            continue

        if line_stripped:
            current_content.append(line_stripped)

    if current_chapter_number is not None:
        chapter_text = " ".join(current_content).strip()
        if chapter_text:
            records.append(
                {
                    "chapter_number": current_chapter_number,
                    "chapter_title": current_chapter_title,
                    "content": chapter_text,
                    "char_length": len(chapter_text),
                }
            )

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
    print(f"✅ Total chapters parsed: {len(records)}")

    with open(safe_output, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print(f"💾 Structured JSON saved to: {safe_output}")
    return records
