"""Stage 5 — indexing & fusion: flat exact, HNSW graph, and hybrid BM25+HNSW with Reciprocal Rank Fusion.

Vectors must be L2-normalised, so inner product == cosine similarity. ``allowed_ids`` is a metadata
pre-filter: results never include disallowed ids, and the dense search keeps widening until k allowed
results are found (or the index is exhausted).
"""

from __future__ import annotations

import time
from collections.abc import Collection, Sequence
from typing import Protocol

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.core.constants import RRF_K, IndexKind
from src.core.schemas import Candidate, IndexConfig, IndexStats


class SearchIndex(Protocol):
    kind: IndexKind
    stats: IndexStats

    def search(self, query_vec: np.ndarray, query_tokens: Sequence[str], k: int, allowed_ids: Collection[str] | None = None,
               *, ef_search: int | None = None) -> list[Candidate]: ...


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """score(d) = sum over rankings of 1/(k + rank), rank 1-based. Ties broken by id for determinism."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class _DenseIndex:
    """faiss flat/HNSW over normalised vectors with id-set filtering by progressive over-fetch."""

    def __init__(self, vectors: np.ndarray, ids: Sequence[str], cfg: IndexConfig):
        self.ids, self.n = list(ids), len(ids)
        self.dim = vectors.shape[1] if self.n else 0
        self.hnsw = cfg.kind is not IndexKind.FLAT_IP
        self.default_ef = cfg.ef_search
        self.index = None
        if self.n:
            vecs = np.ascontiguousarray(vectors, dtype=np.float32)
            if self.hnsw:
                self.index = faiss.IndexHNSWFlat(self.dim, cfg.hnsw_m, faiss.METRIC_INNER_PRODUCT)
                self.index.hnsw.efConstruction = cfg.ef_construction
            else:
                self.index = faiss.IndexFlatIP(self.dim)
            self.index.add(vecs)

    def memory_bytes(self) -> int:
        return int(len(faiss.serialize_index(self.index))) if self.index is not None else 0

    def search(self, qvec: np.ndarray, k: int, allowed: Collection[str] | None, ef: int | None) -> list[tuple[str, float]]:
        if self.index is None or k <= 0 or (allowed is not None and not allowed):
            return []
        q = np.ascontiguousarray(qvec.reshape(1, -1), dtype=np.float32)
        if self.hnsw:
            self.index.hnsw.efSearch = ef or self.default_ef
        fetch = k if allowed is None else min(self.n, max(k * 4, 32))
        while True:
            fetch = min(fetch, self.n)
            if self.hnsw:
                self.index.hnsw.efSearch = max(ef or self.default_ef, fetch)
            scores, idx = self.index.search(q, fetch)
            hits = [(self.ids[i], float(s)) for s, i in zip(scores[0], idx[0]) if i >= 0 and (allowed is None or self.ids[i] in allowed)]
            if len(hits) >= k or fetch >= self.n:
                return hits[:k]
            fetch *= 4


class _FaissSearchIndex:
    def __init__(self, vectors: np.ndarray, ids: Sequence[str], tokens: Sequence[Sequence[str]], cfg: IndexConfig):
        t0 = time.perf_counter()
        self.kind, self._cfg = cfg.kind, cfg
        self._dense = _DenseIndex(vectors, ids, cfg)
        hybrid = cfg.kind is IndexKind.HYBRID_RRF
        self._ids = list(ids)
        self._bm25 = BM25Okapi([list(t) or ["\x00"] for t in tokens], k1=cfg.bm25_k1, b=cfg.bm25_b) if hybrid and ids else None
        params: dict = {"memory_method": "faiss.serialize_index length (+ BM25 token lists estimate)"}
        if cfg.kind is not IndexKind.FLAT_IP:
            params.update(M=cfg.hnsw_m, efConstruction=cfg.ef_construction, efSearch=cfg.ef_search)
        if hybrid:
            params.update(rrf_k=cfg.rrf_k, fusion_depth=cfg.fusion_depth, bm25_k1=cfg.bm25_k1, bm25_b=cfg.bm25_b)
        mem = self._dense.memory_bytes() + (sum(len(t) for t in tokens) * 8 if hybrid else 0)
        self.stats = IndexStats(kind=cfg.kind, n_vectors=len(self._ids), dim=self._dense.dim,
                                build_time_ms=max((time.perf_counter() - t0) * 1000, 1e-3), memory_bytes=max(mem, 1), params=params)

    def _bm25_ranking(self, tokens: Sequence[str], depth: int, allowed: Collection[str] | None) -> list[tuple[str, float]]:
        if self._bm25 is None or not tokens:
            return []
        scores = self._bm25.get_scores(list(tokens))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self._ids[i]))
        return [(self._ids[i], float(scores[i])) for i in order if scores[i] > 0 and (allowed is None or self._ids[i] in allowed)][:depth]

    def search(self, query_vec: np.ndarray, query_tokens: Sequence[str], k: int, allowed_ids: Collection[str] | None = None,
               *, ef_search: int | None = None) -> list[Candidate]:
        if self.kind is not IndexKind.HYBRID_RRF:
            hits = self._dense.search(query_vec, k, allowed_ids, ef_search)
            return [Candidate(chunk_id=c, score=s, rank=r, source="dense", dense_rank=r) for r, (c, s) in enumerate(hits, 1)]
        depth = max(self._cfg.fusion_depth, k)
        dense = self._dense.search(query_vec, depth, allowed_ids, ef_search)
        sparse = self._bm25_ranking(query_tokens, depth, allowed_ids)
        d_rank = {c: r for r, (c, _) in enumerate(dense, 1)}
        b_rank = {c: r for r, (c, _) in enumerate(sparse, 1)}
        b_score = dict(sparse)
        fused = rrf_fuse([[c for c, _ in dense], [c for c, _ in sparse]], self._cfg.rrf_k)[:k]
        return [Candidate(chunk_id=c, score=s, rank=r, source="rrf", dense_rank=d_rank.get(c), bm25_rank=b_rank.get(c),
                          bm25_score=b_score.get(c)) for r, (c, s) in enumerate(fused, 1)]


def build_index(vectors: np.ndarray, chunk_ids: Sequence[str], lexical_tokens: Sequence[Sequence[str]], cfg: IndexConfig) -> SearchIndex:
    if len(chunk_ids) != len(vectors) or len(chunk_ids) != len(lexical_tokens):
        raise ValueError("vectors, chunk_ids and lexical_tokens must have equal length")
    return _FaissSearchIndex(vectors, chunk_ids, lexical_tokens, cfg)
