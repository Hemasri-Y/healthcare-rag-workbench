"""RAGPipeline — orchestrates Stages 1-6 for build, retrieval (with deterministic abstention) and X-ray inspection."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from src.core.constants import STORAGE_DIR, SYNTHETIC_DIR, Stage1Corpus
from src.core.errors import CapstoneError, IndexNotReadyError
from src.core.schemas import (
    BuildReport, ChunkPayload, MetadataFilter, NormalizedDocument, PipelineConfig, RetrievalResult, SearchHit, StageTrace,
)
from src.llm.openrouter_client import OpenRouterClient
from src.rag.corpus import materialize_synthetic_corpus
from src.rag.stage1_ingest import ingest_corpus
from src.rag.stage2_chunking import chunk_documents, validate_chunks
from src.rag.stage3_tokenization import lexical_tokens, tokenize_chunks, tokenize_query
from src.rag.stage4_embedding import Embedder, EmbeddingCache, build_embedder, embed_chunks
from src.rag.stage5_indexing import SearchIndex, build_index
from src.rag.stage6_vectorstore import VectorStore, open_store

log = logging.getLogger(__name__)


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 3)


def _payload(c, doc_meta) -> ChunkPayload:
    m = c.metadata
    return ChunkPayload(chunk_id=c.chunk_id, chunk_hash=c.chunk_hash, doc_id=c.doc_id, text=c.text, section_title=c.section_title,
                        doc_type=m.doc_type.value, source_name=m.source_name, title=m.title, protocol_id=m.protocol_id,
                        therapeutic_area=m.therapeutic_area, batch_lot=m.batch_lot, effective_date=m.effective_date, token_count=c.token_count)


class RAGPipeline:
    def __init__(self, config: PipelineConfig | None = None, *, storage_dir: Path | str = STORAGE_DIR,
                 client: OpenRouterClient | None = None, embedder: Embedder | None = None,
                 embedder_factory: Callable[[], Embedder] | None = None):
        self.config = config or PipelineConfig()
        self._storage = Path(storage_dir) if str(storage_dir) != ":memory:" else storage_dir
        self._client, self._embedder, self._embedder_factory = client, embedder, embedder_factory
        self._store: VectorStore | None = None
        self._index: SearchIndex | None = None
        self._ids: list[str] = []
        self._vectors: np.ndarray | None = None
        self._row: dict[str, int] = {}
        self._report: BuildReport | None = None

    # ------------------------------------------------------------------ helpers
    def _get_embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = self._embedder_factory() if self._embedder_factory else build_embedder(self.config.stage4, client=self._client)
        return self._embedder

    def _get_store(self) -> VectorStore:
        if self._store is None:
            self._store = open_store(self.config.stage6, self._storage)
        return self._store

    def _cache(self) -> EmbeddingCache | None:
        if not self.config.stage4.use_cache or str(self._storage) == ":memory:":
            return None
        return EmbeddingCache(Path(self._storage) / "embedding_cache.sqlite")

    def _resolve_sources(self, source_dirs: Mapping[Stage1Corpus, Path | str] | None) -> dict[Stage1Corpus, Path]:
        wanted = self.config.stage1.corpora
        if source_dirs is not None:
            return {c: Path(source_dirs[c]) for c in wanted if c in source_dirs}
        defaults = {c: SYNTHETIC_DIR / c.value for c in wanted}
        if not any(p.is_dir() for p in defaults.values()):
            materialize_synthetic_corpus(SYNTHETIC_DIR)
        return {c: p for c, p in defaults.items() if p.is_dir()}

    def _ingest(self, sources: Mapping[Stage1Corpus, Path]) -> list[NormalizedDocument]:
        return [d for c, p in sources.items() for d in ingest_corpus(c, p, redact=True)]

    def _install_index(self, vectors: np.ndarray, ids: list[str], tokens: list[list[str]]) -> None:
        self._index = build_index(vectors, ids, tokens, self.config.stage5)
        self._ids, self._vectors, self._row = ids, vectors, {cid: i for i, cid in enumerate(ids)}

    # ------------------------------------------------------------------ build
    def build(self, source_dirs: Mapping[Stage1Corpus, Path | str] | None = None, *, rebuild: bool = True) -> BuildReport:
        cfg, t_all, traces, degraded = self.config, time.perf_counter(), [], []
        if not rebuild and self.is_ready():
            return self._report or self._synth_report()
        warns = cfg.compat_warnings()

        t = time.perf_counter()
        docs = self._ingest(self._resolve_sources(source_dirs))
        if not docs:
            raise CapstoneError("no documents were ingested from the selected corpora")
        red: dict[str, int] = {}
        for d in docs:
            for k, v in d.redaction.counts.items():
                red[k] = red.get(k, 0) + v
        traces.append(StageTrace(stage=1, name="Corpora ingestion & normalization", option=",".join(c.value for c in cfg.stage1.corpora),
                                 duration_ms=_ms(t), summary={"documents": len(docs), "phi_redactions": red, "stripped_boilerplate_lines": sum(d.stripped_boilerplate_lines for d in docs)},
                                 sample={"doc_id": docs[0].doc_id, "text": docs[0].text[:400], "metadata": docs[0].metadata.model_dump(mode="json")}))

        t = time.perf_counter()
        chunks = chunk_documents(docs, cfg.stage2)
        violations = validate_chunks(chunks, cfg.stage2)
        traces.append(StageTrace(stage=2, name="Chunking", option=cfg.stage2.strategy.value, duration_ms=_ms(t),
                                 summary={"chunks": len(chunks), "avg_tokens": round(sum(c.token_count for c in chunks) / max(len(chunks), 1), 1),
                                          "table_chunks": sum(c.contains_table for c in chunks), "criteria_chunks": sum(c.contains_criteria for c in chunks),
                                          "invariant_violations": len(violations)},
                                 sample={"chunk_id": chunks[0].chunk_id, "chunk_hash": chunks[0].chunk_hash} if chunks else {}, warnings=violations[:5]))
        if not chunks:
            raise CapstoneError("chunking produced no chunks")

        t = time.perf_counter()
        toks = tokenize_chunks(chunks, cfg.stage3)
        if any(x.degraded for x in toks):
            degraded.append(f"stage3: tokenizer {cfg.stage3.tokenizer.value} unavailable; fallback {toks[0].tokenizer_name}")
        traces.append(StageTrace(stage=3, name="Tokenization & lexical prep", option=cfg.stage3.tokenizer.value, duration_ms=_ms(t),
                                 summary={"total_tokens": sum(x.token_count for x in toks), "over_budget": sum(x.over_budget for x in toks),
                                          "budget": cfg.stage3.token_budget, "exact_codes": sum(len(x.exact_codes) for x in toks)},
                                 sample={"subword_ids": toks[0].subword_ids[:12], "lexical_tokens": toks[0].lexical_tokens[:12]}))

        t = time.perf_counter()
        embedder = self._get_embedder()
        cache = self._cache()
        batch = embed_chunks(chunks, embedder, cache, batch_size=cfg.stage4.batch_size)
        if batch.degraded:
            degraded.append(f"stage4: {batch.degraded_reason}")
        traces.append(StageTrace(stage=4, name="Embedding generation", option=cfg.stage4.kind.value, duration_ms=_ms(t),
                                 summary={"model": batch.model, "dim": batch.dim, "cache_hits": batch.cache_hits, "cache_misses": batch.cache_misses,
                                          "model_calls": batch.api_calls, "max_norm_error": float(np.abs(np.linalg.norm(batch.vectors, axis=1) - 1).max())},
                                 sample={"vector_head": [round(float(x), 4) for x in batch.vectors[0][:6]]}))

        t = time.perf_counter()
        self._install_index(batch.vectors, batch.chunk_ids, [x.lexical_tokens for x in toks])
        stats = self._index.stats  # type: ignore[union-attr]
        traces.append(StageTrace(stage=5, name="Indexing & fusion", option=cfg.stage5.kind.value, duration_ms=_ms(t),
                                 summary={"build_time_ms": round(stats.build_time_ms, 3), "memory_bytes": stats.memory_bytes, **stats.params}))

        t = time.perf_counter()
        store = self._get_store()
        rebuilt = store.rebuild([_payload(c, None) for c in chunks], batch.vectors, embedding_model=batch.model, config_fingerprint=cfg.fingerprint())
        traces.append(StageTrace(stage=6, name="Vector database & persistence", option=cfg.stage6.kind.value, duration_ms=_ms(t),
                                 summary=store.info(), sample={"payload": {k: v for k, v in _payload(chunks[0], None).model_dump().items() if k != "text"}}))
        if cache:
            cache.close()
        traces[0].warnings, traces[-1].warnings = warns, traces[-1].warnings
        self._report = BuildReport(config_fingerprint=cfg.fingerprint(), n_documents=len(docs), n_chunks=len(chunks), traces=traces,
                                   index_stats=stats, rebuild=rebuilt, degraded=degraded, duration_ms=_ms(t_all))
        return self._report

    def _synth_report(self) -> BuildReport:
        return BuildReport(config_fingerprint=self.config.fingerprint(), n_documents=0, n_chunks=len(self._ids), traces=[], duration_ms=0.0)

    def last_build_report(self) -> BuildReport | None:
        return self._report

    # ------------------------------------------------------------------ readiness / lazy reload
    def _reload_from_store(self) -> bool:
        store = self._get_store()
        stored = store.load()
        if not stored or stored.config_fingerprint != self.config.fingerprint() or not stored.payloads:
            return False
        c3 = self.config.stage3
        tokens = [lexical_tokens(p.text, stem=c3.stem, remove_stopwords=c3.remove_stopwords)[0] for p in stored.payloads]
        self._install_index(stored.vectors, [p.chunk_id for p in stored.payloads], tokens)
        return True

    def is_ready(self) -> bool:
        if self._index is not None:
            return True
        m = self._get_store().info()
        return m.get("fingerprint") == self.config.fingerprint() and (m.get("n") or 0) > 0

    # ------------------------------------------------------------------ retrieval
    def retrieve(self, query: str, *, filters: MetadataFilter | None = None, k: int | None = None, ef_search: int | None = None) -> RetrievalResult:
        cfg, timings, t0 = self.config, {}, time.perf_counter()
        if self._index is None and not self._reload_from_store():
            raise IndexNotReadyError("no index has been built for the current configuration")
        k = k or cfg.top_k
        t = time.perf_counter()
        qvec = self._get_embedder().embed_query(query)
        timings["embed_query"] = _ms(t)
        t = time.perf_counter()
        store, flt = self._get_store(), (filters if filters and not filters.is_empty() else None)
        allowed = store.filter_ids(flt) if flt else None
        timings["metadata_filter"] = _ms(t)
        t = time.perf_counter()
        _, q_tokens = tokenize_query(query, cfg.stage3)
        cands = self._index.search(qvec, q_tokens, k, allowed, ef_search=ef_search)  # type: ignore[union-attr]
        timings["index_search"] = _ms(t)
        t = time.perf_counter()
        payloads = store.get_payloads([c.chunk_id for c in cands])
        hits = []
        for c in cands:
            if c.chunk_id in payloads:
                cos = float(self._vectors[self._row[c.chunk_id]] @ qvec)  # type: ignore[index]
                hits.append(SearchHit(chunk_id=c.chunk_id, score=c.score, cosine=cos, dense_rank=c.dense_rank, bm25_rank=c.bm25_rank,
                                      bm25_score=c.bm25_score, payload=payloads[c.chunk_id]))
        timings["hydrate_rescore"] = _ms(t)
        timings["total"] = _ms(t0)
        max_cos = max((h.cosine for h in hits), default=None)
        reason = "no candidates matched the query and filters" if not hits else (
            f"max cosine {max_cos:.3f} is below the {cfg.abstain_threshold:.2f} threshold" if max_cos < cfg.abstain_threshold else None)
        return RetrievalResult(query=query, hits=hits, abstained=reason is not None, abstain_reason=reason, max_cosine=max_cos,
                               threshold=cfg.abstain_threshold, filters_applied=flt.as_dict() if flt else {}, timings_ms=timings)

    # ------------------------------------------------------------------ X-ray
    def inspect(self, source_dirs: Mapping[Stage1Corpus, Path | str] | None = None, *, max_docs: int = 1, probe_query: str | None = None) -> list[StageTrace]:
        """Run sample document(s) through all six stages in memory (nothing is persisted)."""
        cfg = self.config
        docs = sorted(self._ingest(self._resolve_sources(source_dirs)), key=lambda d: -len(d.text))[:max_docs]
        if not docs:
            return []
        traces: list[StageTrace] = []
        t = time.perf_counter()
        d = docs[0]
        traces.append(StageTrace(stage=1, name="Normalized corpus text", option=d.corpus.value, duration_ms=_ms(t),
                                 summary={"doc_id": d.doc_id, "chars": len(d.text), "redactions": d.redaction.counts, "stripped_lines": d.stripped_boilerplate_lines},
                                 sample={"text": d.text[:1500], "metadata": d.metadata.model_dump(mode="json")}))
        t = time.perf_counter()
        chunks = chunk_documents(docs, cfg.stage2)
        traces.append(StageTrace(stage=2, name="Chunk boundaries", option=cfg.stage2.strategy.value, duration_ms=_ms(t),
                                 summary={"chunks": len(chunks)},
                                 sample={"boundaries": [{"i": c.ordinal, "start": c.start_char, "end": c.end_char, "tokens": c.token_count, "overlap": c.overlap_tokens,
                                                         "table": c.contains_table, "criteria": c.contains_criteria, "section": c.section_title} for c in chunks[:60]]}))
        t = time.perf_counter()
        toks = tokenize_chunks(chunks, cfg.stage3)
        traces.append(StageTrace(stage=3, name="Token counts", option=cfg.stage3.tokenizer.value, duration_ms=_ms(t),
                                 summary={"budget": cfg.stage3.token_budget, "over_budget": sum(x.over_budget for x in toks)},
                                 sample={"per_chunk": [{"i": i, "tokens": x.token_count, "lexical": len(x.lexical_tokens), "codes": x.exact_codes[:4]} for i, x in enumerate(toks[:60])]}))
        t = time.perf_counter()
        emb = self._get_embedder()
        batch = embed_chunks(chunks, emb, None, batch_size=cfg.stage4.batch_size)
        traces.append(StageTrace(stage=4, name="Vector dimensions", option=cfg.stage4.kind.value, duration_ms=_ms(t),
                                 summary={"model": batch.model, "dim": batch.dim, "n": len(chunks),
                                          "norms": [round(float(x), 5) for x in np.linalg.norm(batch.vectors[:5], axis=1)]}))
        t = time.perf_counter()
        idx = build_index(batch.vectors, batch.chunk_ids, [x.lexical_tokens for x in toks], cfg.stage5)
        probe = probe_query or (chunks[0].text[:120] if chunks else "")
        q_vec, (_, q_tok) = emb.embed_query(probe), tokenize_query(probe, cfg.stage3)
        cands = idx.search(q_vec, q_tok, 5)
        by_id = {c.chunk_id: c for c in chunks}
        traces.append(StageTrace(stage=5, name="Index search candidates", option=cfg.stage5.kind.value, duration_ms=_ms(t),
                                 summary={"probe": probe[:80], **idx.stats.params, "build_time_ms": round(idx.stats.build_time_ms, 3), "memory_bytes": idx.stats.memory_bytes},
                                 sample={"candidates": [{"chunk_id": c.chunk_id, "score": round(c.score, 5), "dense_rank": c.dense_rank, "bm25_rank": c.bm25_rank,
                                                         "cosine": round(float(batch.vectors[batch.chunk_ids.index(c.chunk_id)] @ q_vec), 4),
                                                         "preview": by_id[c.chunk_id].text[:90]} for c in cands]}))
        traces.append(StageTrace(stage=6, name="Final vector DB payload", option=cfg.stage6.kind.value, summary={"would_store": len(chunks)},
                                 sample={"payload": {k: v for k, v in _payload(chunks[0], None).model_dump().items() if k != "text"}} if chunks else {}))
        return traces

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
            self._store = None
