"""OpenRouter HTTP client.

Safety properties: no key => ApiKeyMissingError BEFORE any request; explicit timeout on every call;
exponential backoff (with Retry-After) on HTTP 429/5xx and transient network errors; the key and request/
response bodies are never logged or placed in exception messages; repr masks the key.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from src.core.constants import (
    OPENROUTER_BACKOFF_BASE_S, OPENROUTER_BACKOFF_CAP_S, OPENROUTER_BASE_URL, OPENROUTER_MAX_RETRIES, OPENROUTER_TIMEOUT_S,
)
from src.core.errors import ApiKeyMissingError, OpenRouterError, OpenRouterTimeoutError, RateLimitError
from src.core.schemas import LLMUsage
from src.core.telemetry import TelemetryRecorder

log = logging.getLogger(__name__)


@dataclass
class ChatCompletion:
    text: str
    usage: LLMUsage
    model: str


@dataclass
class EmbeddingsResult:
    vectors: list[list[float]]
    usage: LLMUsage


@dataclass
class ConnectionStatus:
    ok: bool
    message: str
    label: str | None = None


class OpenRouterClient:
    def __init__(self, api_key: str | None = None, *, base_url: str = OPENROUTER_BASE_URL, timeout: float = OPENROUTER_TIMEOUT_S,
                 max_retries: int = OPENROUTER_MAX_RETRIES, transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep, telemetry: TelemetryRecorder | None = None):
        self._key = (api_key or "").strip()
        self._max_retries, self._sleep, self._telemetry = max_retries, sleep, telemetry
        self._http = httpx.Client(base_url=base_url, timeout=httpx.Timeout(timeout), transport=transport)

    @property
    def has_key(self) -> bool:
        return bool(self._key)

    def __repr__(self) -> str:
        return f"OpenRouterClient(key={'set' if self._key else 'unset'})"

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "OpenRouterClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ transport
    def _backoff(self, attempt: int, resp: httpx.Response | None) -> float:
        delay = min(OPENROUTER_BACKOFF_CAP_S, OPENROUTER_BACKOFF_BASE_S * 2**attempt) + 0.05 * (attempt + 1)  # deterministic jitter
        retry_after = resp.headers.get("Retry-After") if resp is not None else None
        if retry_after:
            try:
                delay = max(delay, min(OPENROUTER_BACKOFF_CAP_S, float(retry_after)))
            except ValueError:
                pass
        return delay

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self._key:
            raise ApiKeyMissingError("OpenRouter API key is not set")
        headers = {"Authorization": f"Bearer {self._key}", "HTTP-Referer": "https://localhost/healthcare-rag-capstone",
                   "X-Title": "Healthcare RAG Capstone"}
        last_status: int | None = None
        for attempt in range(self._max_retries + 1):
            resp: httpx.Response | None = None
            try:
                resp = self._http.request(method, path, json=payload, headers=headers)
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                log.warning("openrouter transient network error (%s) attempt=%d", type(exc).__name__, attempt)
                if attempt == self._max_retries:
                    raise OpenRouterTimeoutError("OpenRouter request timed out or could not connect") from None
            else:
                last_status = resp.status_code
                if resp.status_code == 200:
                    try:
                        body = resp.json()
                    except ValueError:
                        raise OpenRouterError("OpenRouter returned a non-JSON response", status_code=200) from None
                    if not isinstance(body, dict):
                        raise OpenRouterError("OpenRouter returned an unexpected response shape", status_code=200)
                    return body
                if resp.status_code in (401, 403):
                    raise OpenRouterError(f"OpenRouter rejected the API key (HTTP {resp.status_code})", status_code=resp.status_code)
                if resp.status_code != 429 and resp.status_code < 500:
                    raise OpenRouterError(f"OpenRouter request failed (HTTP {resp.status_code})", status_code=resp.status_code)
                log.warning("openrouter HTTP %d, retry attempt=%d", resp.status_code, attempt)
                if attempt == self._max_retries:
                    if resp.status_code == 429:
                        raise RateLimitError("OpenRouter rate limit (HTTP 429) persisted after retries", status_code=429)
                    raise OpenRouterError(f"OpenRouter server error (HTTP {resp.status_code}) persisted after retries", status_code=resp.status_code)
            self._sleep(self._backoff(attempt, resp))
        raise OpenRouterError("OpenRouter request failed", status_code=last_status)  # pragma: no cover - loop always returns/raises

    # ------------------------------------------------------------------ endpoints
    @staticmethod
    def _usage(body: dict[str, Any], model: str, kind: str, latency_ms: float) -> LLMUsage:
        u = body.get("usage") or {}
        cost = u.get("cost")
        return LLMUsage(model=model, kind=kind, prompt_tokens=int(u.get("prompt_tokens") or 0),  # type: ignore[arg-type]
                        completion_tokens=int(u.get("completion_tokens") or 0), total_tokens=int(u.get("total_tokens") or 0),
                        cost_usd=float(cost) if isinstance(cost, (int, float)) else None, latency_ms=latency_ms)

    def chat(self, model: str, messages: list[dict], *, temperature: float = 0.0, max_tokens: int = 1024,
             response_format: dict | None = None, route: str | None = None) -> ChatCompletion:
        payload: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature,
                                   "max_tokens": max_tokens, "usage": {"include": True}}
        if response_format:
            payload["response_format"] = response_format
        t0 = time.perf_counter()
        body = self._request("POST", "/chat/completions", payload)
        try:
            text = body["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise OpenRouterError("OpenRouter chat response was malformed", status_code=200) from None
        usage = self._usage(body, model, "chat", (time.perf_counter() - t0) * 1000)
        if self._telemetry:
            self._telemetry.record(usage, route=route)
        return ChatCompletion(text=text, usage=usage, model=body.get("model") or model)

    def embeddings(self, model: str, inputs: list[str]) -> EmbeddingsResult:
        t0 = time.perf_counter()
        body = self._request("POST", "/embeddings", {"model": model, "input": inputs})
        try:
            rows = sorted(body["data"], key=lambda r: r.get("index", 0))
            vectors = [list(map(float, r["embedding"])) for r in rows]
        except (KeyError, TypeError, ValueError):
            raise OpenRouterError("OpenRouter embeddings response was malformed", status_code=200) from None
        if len(vectors) != len(inputs):
            raise OpenRouterError("OpenRouter returned a different number of embeddings than inputs", status_code=200)
        usage = self._usage(body, model, "embedding", (time.perf_counter() - t0) * 1000)
        if self._telemetry:
            self._telemetry.record(usage)
        return EmbeddingsResult(vectors=vectors, usage=usage)

    def test_connection(self) -> ConnectionStatus:
        try:
            body = self._request("GET", "/auth/key")
        except ApiKeyMissingError:
            return ConnectionStatus(False, "No API key entered")
        except OpenRouterError as exc:
            return ConnectionStatus(False, str(exc))
        data = body.get("data") or {}
        return ConnectionStatus(True, "Connected to OpenRouter", label=data.get("label") if isinstance(data, dict) else None)
