"""Stage 4 — embedding generation. Every vector leaving this module is L2-normalised float32.

Embeddings are cached by content-addressed ``chunk_hash`` (per model) so identical chunks are embedded once.
"""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
import time
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Protocol

import numpy as np

from src.core.constants import EMBEDDING_MODEL_LOCAL, EMBEDDING_MODEL_LOCAL_FALLBACK, EMBEDDING_MODEL_OPENROUTER, EmbeddingKind
from src.core.errors import ApiKeyMissingError, CapstoneError
from src.core.schemas import Chunk, EmbeddingBatch, EmbeddingConfig
from src.llm.openrouter_client import OpenRouterClient

log = logging.getLogger(__name__)
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_WORD_RE = re.compile(r"[a-z0-9]+")


def l2_normalize(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(a, axis=-1, keepdims=True)
    return (a / np.where(norms == 0, 1.0, norms)).astype(np.float32)


class Embedder(Protocol):
    name: str
    dim: int
    degraded: bool
    degraded_reason: str | None
    calls: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class HashingEmbedder:
    """Deterministic offline embedder: signed feature hashing of words, word bigrams and char 4-grams."""

    def __init__(self, dim: int = 384, *, degraded: bool = False, degraded_reason: str | None = None):
        self.dim, self.name, self.degraded, self.degraded_reason, self.calls = dim, f"hashing-{dim}", degraded, degraded_reason, 0

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        words = _WORD_RE.findall(text.lower())
        low = " ".join(words)
        feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:])] + [low[i : i + 4] for i in range(max(len(low) - 3, 0))]
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
            v[h % self.dim] += 1.0 if (h >> 63) else -1.0
        return v

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        return l2_normalize(np.stack([self._vec(t) for t in texts])) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(self._vec(text))


class LocalBgeEmbedder:
    def __init__(self, model_name: str = EMBEDDING_MODEL_LOCAL):
        from sentence_transformers import SentenceTransformer

        try:
            self._model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
        except Exception:  # noqa: BLE001 - not cached locally: fall through to a download attempt
            self._model = SentenceTransformer(model_name, device="cpu")
        self.name, self.degraded, self.degraded_reason, self.calls = model_name, False, None, 0
        self.dim = int(getattr(self._model, "get_embedding_dimension", self._model.get_sentence_embedding_dimension)())

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        return l2_normalize(self._model.encode(list(texts), batch_size=16, normalize_embeddings=False, show_progress_bar=False))

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(self._model.encode([_BGE_QUERY_PREFIX + text], normalize_embeddings=False, show_progress_bar=False))[0]


class OpenRouterEmbedder:
    def __init__(self, client: OpenRouterClient, model: str = EMBEDDING_MODEL_OPENROUTER, batch_size: int = 32):
        self._client, self._model, self._bs = client, model, batch_size
        self.name, self.degraded, self.degraded_reason, self.calls, self.dim = f"openrouter:{model}", False, None, 0, 0

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for i in range(0, len(texts), self._bs):
            self.calls += 1
            rows += self._client.embeddings(self._model, list(texts[i : i + self._bs])).vectors
        if not rows:
            return np.zeros((0, max(self.dim, 1)), np.float32)
        out = l2_normalize(np.asarray(rows, dtype=np.float32))
        self.dim = out.shape[1]
        return out

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class EmbeddingCache:
    """SQLite cache keyed by (model, chunk_hash). Each operation opens and closes its own connection."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as con:
            con.execute("CREATE TABLE IF NOT EXISTS emb (model TEXT NOT NULL, chunk_hash TEXT NOT NULL, dim INTEGER NOT NULL, "
                        "vec BLOB NOT NULL, PRIMARY KEY (model, chunk_hash))")
            con.commit()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    def get_many(self, model_key: str, hashes: Sequence[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        with closing(self._connect()) as con:
            for i in range(0, len(hashes), 400):
                part = list(hashes[i : i + 400])
                q = "SELECT chunk_hash, vec FROM emb WHERE model = ? AND chunk_hash IN (%s)" % ",".join("?" * len(part))
                for h, blob in con.execute(q, [model_key, *part]):
                    found[h] = np.frombuffer(blob, dtype=np.float32).copy()
        return found

    def put_many(self, model_key: str, items: dict[str, np.ndarray]) -> None:
        with closing(self._connect()) as con:
            con.executemany("INSERT OR REPLACE INTO emb (model, chunk_hash, dim, vec) VALUES (?, ?, ?, ?)",
                            [(model_key, h, int(v.shape[0]), np.asarray(v, np.float32).tobytes()) for h, v in items.items()])
            con.commit()

    def stats(self) -> dict:
        with closing(self._connect()) as con:
            n = con.execute("SELECT COUNT(*) FROM emb").fetchone()[0]
        return {"entries": n, "path": str(self.path)}

    def close(self) -> None:
        """No-op: connections are per-operation and already closed (kept for a uniform resource API)."""


def build_embedder(cfg: EmbeddingConfig, *, client: OpenRouterClient | None = None) -> Embedder:
    if cfg.kind is EmbeddingKind.OPENROUTER:
        if client is None or not client.has_key:
            raise ApiKeyMissingError("OpenRouter embeddings require an API key")
        return OpenRouterEmbedder(client, cfg.openrouter_model, cfg.batch_size)
    try:
        return LocalBgeEmbedder(cfg.local_model)
    except Exception as exc:  # noqa: BLE001
        if not cfg.allow_offline_fallback:
            raise CapstoneError(f"local embedding model {cfg.local_model} unavailable") from exc
        reason = f"{cfg.local_model} unavailable ({type(exc).__name__})"
        log.warning("embedding fallback: %s", reason)
    if cfg.local_model != EMBEDDING_MODEL_LOCAL_FALLBACK:
        try:
            emb = LocalBgeEmbedder(EMBEDDING_MODEL_LOCAL_FALLBACK)
            emb.degraded, emb.degraded_reason = True, reason + f"; using {EMBEDDING_MODEL_LOCAL_FALLBACK}"
            return emb
        except Exception as exc:  # noqa: BLE001
            reason += f"; {EMBEDDING_MODEL_LOCAL_FALLBACK} unavailable ({type(exc).__name__})"
    return HashingEmbedder(degraded=True, degraded_reason=reason + "; using deterministic hashing embedder")


def embed_chunks(chunks: Sequence[Chunk], embedder: Embedder, cache: EmbeddingCache | None = None, *, batch_size: int = 32) -> EmbeddingBatch:
    t0, calls0 = time.perf_counter(), embedder.calls
    unique: dict[str, str] = {}
    for c in chunks:
        unique.setdefault(c.chunk_hash, c.text)
    cached = cache.get_many(embedder.name, list(unique)) if cache else {}
    todo = [h for h in unique if h not in cached]
    fresh: dict[str, np.ndarray] = {}
    for i in range(0, len(todo), batch_size):
        part = todo[i : i + batch_size]
        vecs = l2_normalize(embedder.embed_documents([unique[h] for h in part]))
        fresh.update(zip(part, vecs))
    if cache and fresh:
        cache.put_many(embedder.name, fresh)
    table = {**cached, **fresh}
    dim = embedder.dim or (next(iter(table.values())).shape[0] if table else 0)
    vectors = l2_normalize(np.stack([table[c.chunk_hash] for c in chunks])) if chunks else np.zeros((0, dim), np.float32)
    return EmbeddingBatch(
        chunk_ids=[c.chunk_id for c in chunks], chunk_hashes=[c.chunk_hash for c in chunks], vectors=vectors, model=embedder.name,
        dim=int(vectors.shape[1]) if len(vectors) else dim, cache_hits=len(cached), cache_misses=len(todo), api_calls=embedder.calls - calls0,
        degraded=embedder.degraded, degraded_reason=embedder.degraded_reason, duration_ms=(time.perf_counter() - t0) * 1000,
    )
