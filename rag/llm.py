"""Unified Groq cloud LLM client with 401/403 fail-fast and 429 retry handling."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from groq import APIError, Groq

from rag.security import (
    LLMAuthenticationError,
    get_required_api_key,
    handle_llm_exception,
    is_auth_error,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
DEFAULT_JUDGE_MODEL = os.getenv("GROQ_JUDGE_MODEL", "llama-3.3-70b-versatile")
REQUEST_TIMEOUT_SECONDS = 60.0


def _is_rate_limit_error(exc: BaseException) -> bool:
    if getattr(exc, "status_code", None) == 429:
        return True
    msg = str(exc).lower()
    return "429" in msg or "rate_limit" in msg or "rate limit" in msg or "too many requests" in msg


class GroqLLMClient:
    """Lazy-credentialed Groq chat completion client with auth fail-fast."""

    def __init__(
        self,
        model: str | None = None,
        timeout: float = REQUEST_TIMEOUT_SECONDS,
        max_retries: int = 2,
        retry_backoff: float = 1.5,
    ) -> None:
        self.model: str = model or os.getenv("GROQ_MODEL") or DEFAULT_MODEL
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self._client: Groq | None = None

    def get_client(self) -> Groq:
        """Validate GROQ_API_KEY lazily and return the Groq SDK client."""
        if self._client is None:
            api_key = get_required_api_key("GROQ_API_KEY")
            self._client = Groq(api_key=api_key)
        return self._client

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.25,
        max_tokens: int = 700,
        frequency_penalty: float = 0.2,
        presence_penalty: float = 0.0,
    ) -> Any:
        """Execute chat completion; fail fast on 401/403 and retry only transient 429s."""
        client = self.get_client()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "timeout": self.timeout,
        }
        if self.model.startswith("openai/gpt-oss"):
            kwargs["reasoning_effort"] = "low"

        for attempt in range(self.max_retries + 1):
            try:
                return client.chat.completions.create(**kwargs)
            except LLMAuthenticationError:
                raise
            except APIError as exc:
                if is_auth_error(exc):
                    handle_llm_exception(exc, logger, provider="Groq API")
                if attempt >= self.max_retries or not _is_rate_limit_error(exc):
                    handle_llm_exception(exc, logger, provider="Groq API")
                time.sleep(self.retry_backoff * (2**attempt))
        raise RuntimeError("Unreachable retry loop exit.")
