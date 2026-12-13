"""PDF extraction and cleaning pipeline for the Merck Manual corpus."""

from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader
from tqdm import tqdm

from rag.security import (
    MAX_PAGE_CHARS,
    MAX_PDF_BYTES,
    MAX_PDF_PAGES,
    MAX_TOTAL_EXTRACTED_CHARS,
    PROJECT_ROOT,
    ArtifactValidationError,
    resolve_safe_path,
)

# ---------------------------------------------------
# CONFIG
# ---------------------------------------------------

PDF_PATH = PROJECT_ROOT / "data" / "raw" / "merck_manual.pdf"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "merck_cleaned.txt"

# Keep ONLY core medical pages
START_PAGE = 53
END_PAGE = 3655


# ---------------------------------------------------
# TEXT NORMALIZATION
# ---------------------------------------------------


def normalize_whitespace(text: str) -> str:
    """Normalize spacing while preserving structure."""
    text = re.sub(r"\r", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def remove_headers_footers(text: str) -> str:
    """Remove recurring header/footer artifacts across pypdf line-wrapping variants."""
    lines = text.split("\n")
    cleaned: list[str] = []
    skip_next_chapter_footer = False

    for line in lines:
        line_strip = line.strip()

        if not line_strip:
            cleaned.append("")
            continue

        if "Merck Manual" in line_strip or "Copyright" in line_strip:
            # Older/alternate pypdf layouts split the footer onto two lines:
            # "The Merck Manual of Diagnosis & Therapy..." followed by "Chapter N. Title".
            skip_next_chapter_footer = "Chapter " not in line_strip
            continue

        if skip_next_chapter_footer:
            skip_next_chapter_footer = False
            if re.match(r"^Chapter\s+\d+\.\s+", line_strip):
                continue

        cleaned.append(line)

    return "\n".join(cleaned)


def remove_structural_noise(text: str) -> str:
    """Remove structural references and standalone page numbers safely."""
    text = re.sub(r"\[(Table|Fig|Figure|See).*?\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\(see p\..*?\)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"(?m)^\s*\d{1,4}\s*$", "", text)
    return text


def fix_line_breaks(text: str) -> str:
    """Fix PDF line breaks while preserving headings."""
    text = re.sub(r"-\n", "", text)
    text = re.sub(r"(?<![.\n])\n(?=[a-z])", " ", text)
    return text


# ---------------------------------------------------
# MAIN EXTRACTION
# ---------------------------------------------------


def extract_main_content(
    pdf_path: Path = PDF_PATH,
    start_page: int = START_PAGE,
    end_page: int = END_PAGE,
) -> list[str]:
    """Extract and clean core medical content pages within strict size/page bounds."""
    safe_pdf = resolve_safe_path(
        pdf_path,
        PROJECT_ROOT,
        must_exist=True,
        max_bytes=MAX_PDF_BYTES,
        expected_suffixes=(".pdf",),
    )

    reader = PdfReader(str(safe_pdf))
    total_pages = len(reader.pages)
    if total_pages <= 0 or total_pages > MAX_PDF_PAGES:
        raise ArtifactValidationError(
            f"PDF page count ({total_pages}) outside allowed range [1, {MAX_PDF_PAGES}]."
        )
    if start_page < 1 or start_page > total_pages:
        raise ArtifactValidationError(
            f"start_page ({start_page}) out of bounds for {total_pages}-page PDF."
        )

    clamped_end = min(end_page, total_pages)
    if clamped_end < start_page:
        raise ArtifactValidationError(
            f"Invalid page range: start_page={start_page} > end_page={clamped_end}."
        )

    print(f"📄 Total PDF pages: {total_pages}")
    print(f"📘 Extracting pages {start_page} → {clamped_end}")

    cleaned_pages: list[str] = []
    total_chars = 0

    for i in tqdm(range(start_page - 1, clamped_end), desc="Processing pages"):
        page = reader.pages[i]
        raw_text = page.extract_text()

        if not raw_text:
            continue

        if len(raw_text) > MAX_PAGE_CHARS:
            raise ArtifactValidationError(
                f"Page {i + 1} extracted text exceeds {MAX_PAGE_CHARS} characters."
            )

        total_chars += len(raw_text)
        if total_chars > MAX_TOTAL_EXTRACTED_CHARS:
            raise ArtifactValidationError(
                f"Total extracted PDF text exceeds {MAX_TOTAL_EXTRACTED_CHARS} characters."
            )

        text = normalize_whitespace(raw_text)
        text = remove_headers_footers(text)
        text = remove_structural_noise(text)
        text = fix_line_breaks(text)
        text = normalize_whitespace(text)

        cleaned_pages.append(text)

    return cleaned_pages


def assemble_corpus(pages: list[str]) -> str:
    """Combine pages and trim non-medical front matter."""
    full_text = "\n\n".join(pages)
    chapter_start = full_text.find("Chapter 1.")
    if chapter_start != -1:
        full_text = full_text[chapter_start:]
    return full_text.strip()


def save_clean_corpus(text: str, output_path: Path = OUTPUT_PATH) -> Path:
    """Write cleaned corpus safely inside PROJECT_ROOT."""
    safe_output = resolve_safe_path(
        output_path,
        PROJECT_ROOT,
        expected_suffixes=(".txt",),
    )
    safe_output.parent.mkdir(parents=True, exist_ok=True)
    with open(safe_output, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"✅ Final clean corpus saved at: {safe_output}")
    return safe_output


def run_clean_pipeline(
    pdf_path: Path = PDF_PATH,
    output_path: Path = OUTPUT_PATH,
    start_page: int = START_PAGE,
    end_page: int = END_PAGE,
) -> Path:
    """Run PDF extraction, cleaning, and save cleaned text."""
    pages = extract_main_content(pdf_path, start_page=start_page, end_page=end_page)
    corpus = assemble_corpus(pages)
    return save_clean_corpus(corpus, output_path)
