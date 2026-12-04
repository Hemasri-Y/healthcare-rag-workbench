"""Typed exceptions. Messages MUST NOT contain API keys, prompts, or PHI."""

from __future__ import annotations


class CapstoneError(Exception):
    """Base class for all capstone errors."""


class ApiKeyMissingError(CapstoneError):
    """An OpenRouter call was attempted with no key. Raised BEFORE any HTTP request is made."""


class OpenRouterError(CapstoneError):
    """Generic OpenRouter failure (non-retryable HTTP status, malformed response...)."""

    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class RateLimitError(OpenRouterError):
    """HTTP 429 persisted after all exponential-backoff retries."""


class OpenRouterTimeoutError(OpenRouterError):
    """Request timed out after all retries."""


class IndexNotReadyError(CapstoneError):
    """Retrieval requested but no index/collection has been built."""


class ConfigError(CapstoneError):
    """Invalid pipeline configuration (e.g. overlap outside the 10-15% band)."""


class ToolFailureError(CapstoneError):
    """A ReAct tool raised; counted by the circuit breaker."""


class CircuitOpenError(CapstoneError):
    """The circuit breaker for a (tool, args) pair is open; the call was refused."""
