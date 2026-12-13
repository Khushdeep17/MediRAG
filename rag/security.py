"""Shared security, validation, and output-sanitization helpers for MediRAG."""

from __future__ import annotations

import html
import logging
import math
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn
from urllib.parse import unquote, urlsplit

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MAX_QUERY_CHARS = 1000
MAX_TOP_K = 100
MAX_PDF_BYTES = 250 * 1024 * 1024
MAX_TEXT_BYTES = 150 * 1024 * 1024
MAX_INDEX_BYTES = 500 * 1024 * 1024
MAX_PDF_PAGES = 10_000
MAX_PAGE_CHARS = 200_000
MAX_TOTAL_EXTRACTED_CHARS = 100_000_000

_SAFE_URI_SCHEMES = frozenset({"http", "https"})

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bgsk_[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{10,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-]{10,}"),
    re.compile(r"(?i)((?:api[_-]?key|authorization|token|secret|password)\s*[:=]\s*)\S+"),
)

_PLACEHOLDER_MARKERS = (
    "your_groq_api_key_here",
    "your_api_key_here",
    "replace_me",
    "changeme",
    "example",
)

_FORBIDDEN_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_CONTROL_WS_RE = re.compile(r"[\x00-\x20\x7f]+")

# Markdown patterns for images, links, reference definitions, autolinks, and raw HTML.
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(((?:[^()\n]*|\([^()\n]*\))*)\)")
_MD_REF_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\[[^\]]*\]")
_MD_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(((?:[^()\n]*|\([^()\n]*\))*)\)")
_MD_REF_DEF_RE = re.compile(r"(?m)^[ \t]{0,3}\[([^\]]+)\]:[ \t]*(\S+)(.*)$")
_AUTOLINK_RE = re.compile(r"<([a-zA-Z][a-zA-Z0-9+.-]*:[^>\s]+)>")
_HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
_HTML_TAG_RE = re.compile(r"<(/?[a-zA-Z!/?][^>]*)>")

DEFAULT_PROMPT_DELIMITER_TAGS: tuple[str, ...] = (
    "retrieved_context",
    "user_question",
    "source",
    "source_context",
    "question",
    "generated_answer",
)


class MediRAGError(Exception):
    """Base exception for MediRAG operational and security errors."""


class LLMAuthenticationError(MediRAGError):
    """Raised when an LLM API key is missing, invalid, or rejected (401/403)."""


class InputValidationError(MediRAGError):
    """Raised when user inputs or retrieval parameters violate bounds."""


class ArtifactValidationError(MediRAGError):
    """Raised when local corpus, index, or file paths fail security/integrity checks."""


def redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Redact API keys, bearer tokens, and explicit secret values from strings."""
    if not text:
        return ""
    sanitized = str(text)
    for secret in extra_secrets:
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    for idx, pattern in enumerate(_SECRET_PATTERNS):
        if idx >= 6:
            sanitized = pattern.sub(r"\1[REDACTED]", sanitized)
        else:
            sanitized = pattern.sub("[REDACTED]", sanitized)
    return sanitized


def is_placeholder_secret(value: str | None) -> bool:
    """Return True if a secret value is empty or an unreplaced placeholder."""
    if not value:
        return True
    cleaned = value.strip()
    if not cleaned:
        return True
    lowered = cleaned.lower()
    if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
        return True
    return bool(cleaned.startswith("<") and cleaned.endswith(">"))


def get_required_api_key(
    env_var: str = "GROQ_API_KEY",
    *,
    dotenv_path: Path | None = None,
) -> str:
    """Load and validate a required API key without logging its value."""
    load_dotenv(dotenv_path=dotenv_path, override=False)
    value = os.getenv(env_var)
    if is_placeholder_secret(value):
        raise LLMAuthenticationError(
            f"{env_var} is missing or still set to a placeholder. "
            "Configure a valid rotated key in your local .env file."
        )
    assert value is not None
    return value.strip()


def is_auth_error(exc: BaseException) -> bool:
    """Return True if an exception represents an HTTP 401/403 authentication failure."""
    status_code = getattr(exc, "status_code", None)
    if status_code in (401, 403):
        return True
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) in (401, 403):
        return True
    exc_name = type(exc).__name__
    return exc_name in ("AuthenticationError", "PermissionDeniedError")


def handle_llm_exception(
    exc: BaseException,
    logger: logging.Logger,
    provider: str = "Groq API",
    env_var: str = "GROQ_API_KEY",
) -> NoReturn:
    """Log a redacted LLM error cleanly and fail fast on 401/403 auth errors."""
    active_secret = os.getenv(env_var) or ""
    safe_detail = redact_secrets(str(exc), extra_secrets=(active_secret,))
    if is_auth_error(exc):
        status_code = getattr(exc, "status_code", None) or getattr(
            getattr(exc, "response", None), "status_code", 401
        )
        logger.error(
            "Authentication failure calling %s (HTTP %s). Rotate/update %s in .env. Detail: %s",
            provider,
            status_code,
            env_var,
            safe_detail,
        )
        raise LLMAuthenticationError(
            f"{provider} authentication failed (HTTP {status_code}). "
            f"Please update {env_var} with a valid rotated key."
        ) from exc

    logger.error("LLM request error (%s): %s", type(exc).__name__, safe_detail)
    raise exc


def escape_html(value: object) -> str:
    """HTML-escape arbitrary values for safe insertion into HTML templates."""
    return html.escape(str(value), quote=True)


def sanitize_uri(uri: str, *, allow_http: bool = True) -> str | None:
    """Return a normalized safe http/https URI, or None if unsafe/disallowed."""
    if not isinstance(uri, str):
        return None
    candidate = uri.strip()
    if candidate.startswith("<") and candidate.endswith(">"):
        candidate = candidate[1:-1].strip()
    if not candidate:
        return None

    decoded = candidate
    for _ in range(2):
        decoded = html.unescape(unquote(decoded))
    normalized_check = _CONTROL_WS_RE.sub("", decoded)

    if normalized_check.startswith(("//", "\\\\")) or "\\" in candidate:
        return None

    parsed_check = urlsplit(normalized_check)
    scheme = parsed_check.scheme.lower()
    allowed = _SAFE_URI_SCHEMES if allow_http else frozenset()
    if scheme not in allowed or not parsed_check.netloc:
        return None

    cleaned = _CONTROL_WS_RE.sub("", candidate)
    parsed_clean = urlsplit(cleaned)
    if parsed_clean.scheme.lower() not in allowed or not parsed_clean.netloc:
        return None
    return cleaned


def _extract_markdown_target(raw_target: str) -> str:
    """Extract the destination URI from a Markdown link target (ignoring optional title)."""
    target = raw_target.strip()
    if target.startswith("<"):
        end_idx = target.find(">")
        if end_idx != -1:
            return target[1:end_idx].strip()
    return target.split()[0] if target else ""


def sanitize_markdown_output(text: str) -> str:
    """Sanitize LLM-generated Markdown against tracking pixels, unsafe URIs, and raw HTML."""
    if not text:
        return ""

    sanitized = str(text)

    def _replace_image(match: re.Match[str]) -> str:
        alt = match.group(1).strip()
        return f"[image removed: {alt}]" if alt else "[image removed]"

    sanitized = _MD_IMAGE_RE.sub(_replace_image, sanitized)
    sanitized = _MD_REF_IMAGE_RE.sub(_replace_image, sanitized)

    def _replace_ref_def(match: re.Match[str]) -> str:
        label, uri, rest = match.group(1), match.group(2), match.group(3)
        safe_uri = sanitize_uri(uri)
        if safe_uri is None:
            return f"[blocked reference: {label}]"
        return f"[{label}]: {safe_uri}{rest}"

    sanitized = _MD_REF_DEF_RE.sub(_replace_ref_def, sanitized)

    def _replace_link(match: re.Match[str]) -> str:
        label = match.group(1)
        uri = _extract_markdown_target(match.group(2))
        safe_uri = sanitize_uri(uri)
        if safe_uri is None:
            return label
        return f"[{label}]({safe_uri})"

    sanitized = _MD_LINK_RE.sub(_replace_link, sanitized)

    def _replace_autolink(match: re.Match[str]) -> str:
        uri = match.group(1)
        safe_uri = sanitize_uri(uri)
        if safe_uri is None:
            return "[blocked link]"
        return f"<{safe_uri}>"

    sanitized = _AUTOLINK_RE.sub(_replace_autolink, sanitized)
    sanitized = _HTML_COMMENT_RE.sub(lambda m: html.escape(m.group(0), quote=True), sanitized)
    sanitized = _HTML_TAG_RE.sub(lambda m: html.escape(m.group(0), quote=True), sanitized)

    return sanitized


def neutralize_prompt_delimiters(
    text: str,
    tags: Sequence[str] = DEFAULT_PROMPT_DELIMITER_TAGS,
) -> str:
    """Escape delimiter tag markers inside untrusted text before prompt interpolation."""
    if not text:
        return ""
    cleaned = str(text)
    if not tags:
        return cleaned
    tag_alt = "|".join(re.escape(tag) for tag in tags)
    pattern = re.compile(rf"<(/?(?:{tag_alt})\b[^>]*)>", flags=re.IGNORECASE)
    return pattern.sub(r"&lt;\1&gt;", cleaned)


def validate_query(query: str, *, max_chars: int = MAX_QUERY_CHARS) -> str:
    """Validate and normalize a user search/QA query."""
    if not isinstance(query, str):
        raise InputValidationError("Query must be a text string.")
    if _FORBIDDEN_CONTROL_RE.search(query):
        raise InputValidationError("Query contains unsupported control characters.")
    cleaned = query.strip()
    if not cleaned:
        raise InputValidationError("Query cannot be empty.")
    if len(cleaned) > max_chars:
        raise InputValidationError(
            f"Query exceeds maximum length of {max_chars} characters (got {len(cleaned)})."
        )
    return cleaned


def validate_top_k(top_k: int, *, max_k: int = MAX_TOP_K) -> int:
    """Validate top_k retrieval bound."""
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise InputValidationError("top_k must be an integer.")
    if top_k < 1 or top_k > max_k:
        raise InputValidationError(f"top_k must be between 1 and {max_k}.")
    return top_k


def validate_alpha(alpha: float) -> float:
    """Validate hybrid fusion weight alpha in [0.0, 1.0]."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise InputValidationError("alpha must be a numeric value.")
    val = float(alpha)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise InputValidationError("alpha must be between 0.0 and 1.0.")
    return val


def resolve_safe_path(
    path: str | Path,
    base_dir: Path = PROJECT_ROOT,
    *,
    must_exist: bool = False,
    max_bytes: int | None = None,
    expected_suffixes: tuple[str, ...] | None = None,
) -> Path:
    """Resolve a path safely within base_dir, blocking traversal, UNC paths, and symlinks."""
    raw = str(path)
    if not raw or "\x00" in raw:
        raise ArtifactValidationError("Invalid empty or null-byte path.")
    if raw.startswith(("\\\\", "//")):
        raise ArtifactValidationError(f"UNC or network paths are not allowed: {raw}")

    base_resolved = base_dir.resolve()
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = base_resolved / candidate

    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise ArtifactValidationError(f"Unable to resolve path safely: {raw}") from exc

    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ArtifactValidationError(
            f"Path escapes allowed base directory ({base_resolved}): {raw}"
        ) from exc

    if expected_suffixes is not None:
        normalized_suffixes = tuple(s.lower() for s in expected_suffixes)
        if resolved.suffix.lower() not in normalized_suffixes:
            raise ArtifactValidationError(
                f"Unexpected file extension for {resolved.name}; expected {normalized_suffixes}."
            )

    if must_exist:
        if not resolved.exists() or not resolved.is_file():
            raise ArtifactValidationError(f"Required file not found: {resolved}")
        if max_bytes is not None:
            size = resolved.stat().st_size
            if size > max_bytes:
                raise ArtifactValidationError(
                    f"File {resolved.name} exceeds size limit ({size} > {max_bytes} bytes)."
                )

    return resolved
