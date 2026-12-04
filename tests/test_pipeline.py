import numpy as np
import pytest

from src.core.constants import ChunkStrategy, EmbeddingKind, IndexKind, Stage1Corpus, TokenizerKind, VectorStoreKind
from src.core.errors import IndexNotReadyError
from src.core.schemas import (
    ChunkingConfig, EmbeddingConfig, IndexConfig, MetadataFilter, PipelineConfig, TokenizationConfig, VectorStoreConfig,
)
from src.rag.corpus import golden_queries, materialize_synthetic_corpus
from src.rag.pipeline import RAGPipeline
from src.rag.stage4_embedding import HashingEmbedder
from src.rag.stage6_vectorstore import close_all_stores


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    return materialize_synthetic_corpus(tmp_path_factory.mktemp("corpus"))


@pytest.fixture(autouse=True)
def _teardown():
    yield
    close_all_stores()


def _cfg(chunk=ChunkStrategy.FIXED, tok=TokenizerKind.TIKTOKEN_CL100K, emb=EmbeddingKind.LOCAL_BGE, idx=IndexKind.HNSW, store=VectorStoreKind.FAISS_SQLITE, **kw):
    return PipelineConfig(stage2=ChunkingConfig(strategy=chunk), stage3=TokenizationConfig(tokenizer=tok), stage4=EmbeddingConfig(kind=emb),
                          stage5=IndexConfig(kind=idx), stage6=VectorStoreConfig(kind=store), **kw)


def _pipe(tmp_path, cfg=None):
    return RAGPipeline(cfg or _cfg(), storage_dir=tmp_path, embedder=HashingEmbedder(256))


# Every option of every stage is exercised at least once; each stage sees >= 2 distinct options.
MATRIX = [
    (ChunkStrategy.FIXED, TokenizerKind.TIKTOKEN_CL100K, EmbeddingKind.LOCAL_BGE, IndexKind.FLAT_IP, VectorStoreKind.FAISS_SQLITE),
    (ChunkStrategy.RECURSIVE_SECTION, TokenizerKind.TIKTOKEN_O200K, EmbeddingKind.HYBRID_BM25_BGE, IndexKind.HYBRID_RRF, VectorStoreKind.CHROMA),
    (ChunkStrategy.SEMANTIC, TokenizerKind.BIOMEDICAL_PORTER, EmbeddingKind.LOCAL_BGE, IndexKind.HNSW, VectorStoreKind.QDRANT),
    (ChunkStrategy.RECURSIVE_SECTION, TokenizerKind.HF_BGE, EmbeddingKind.HYBRID_BM25_BGE, IndexKind.HYBRID_RRF, VectorStoreKind.FAISS_SQLITE),
    (ChunkStrategy.FIXED, TokenizerKind.HF_QWEN, EmbeddingKind.LOCAL_BGE, IndexKind.HNSW, VectorStoreKind.CHROMA),
]


@pytest.mark.parametrize("chunk,tok,emb,idx,store", MATRIX, ids=lambda x: getattr(x, "value", str(x)))
def test_option_matrix_builds_retrieves_filters_and_keeps_invariants(tmp_path, corpus, chunk, tok, emb, idx, store):
    p = _pipe(tmp_path, _cfg(chunk, tok, emb, idx, store))
    rep = p.build(corpus)
    assert [t.stage for t in rep.traces] == [1, 2, 3, 4, 5, 6] and rep.n_chunks > 20
    assert rep.traces[1].summary["invariant_violations"] == 0 and rep.traces[3].summary["max_norm_error"] < 1e-4
    assert rep.index_stats.kind == idx and rep.rebuild.swapped
    r = p.retrieve("neutropenia dose modification", k=5)
    assert r.hits and len(r.hits) <= 5
    f = p.retrieve("neutropenia dose modification", filters=MetadataFilter(therapeutic_area=r.hits[0].payload.therapeutic_area or "oncology"), k=5)
    assert all(h.payload.therapeutic_area == f.filters_applied["therapeutic_area"] for h in f.hits)
    assert p.retrieve("anything", filters=MetadataFilter(protocol_id="PRT-9999-999")).abstained
    p.close()


def test_rebuild_is_all_cache_hits_and_lazy_reload_from_store(tmp_path, corpus):
    p = _pipe(tmp_path)
    p.build(corpus)
    again = p.build(corpus)
    assert again.traces[3].summary["cache_misses"] == 0 and again.traces[3].summary["cache_hits"] > 0
    p.close()
    fresh = _pipe(tmp_path)
    assert fresh.is_ready()  # persisted generation matches the config fingerprint
    assert fresh.retrieve("dose modification neutropenia").hits
    fresh.close()


def test_not_ready_raises_and_changed_config_is_not_ready(tmp_path, corpus):
    p = _pipe(tmp_path)
    assert not p.is_ready()
    with pytest.raises(IndexNotReadyError):
        p.retrieve("anything")
    p.build(corpus)
    p.close()
    other = _pipe(tmp_path, _cfg(chunk=ChunkStrategy.SEMANTIC))
    assert not other.is_ready()
    with pytest.raises(IndexNotReadyError):
        other.retrieve("x")
    other.close()


def test_abstains_below_threshold_and_never_below_floor(tmp_path, corpus):
    p = _pipe(tmp_path, _cfg(abstain_threshold=0.95))
    p.build(corpus)
    r = p.retrieve("neutropenia dose modification")
    assert r.abstained and r.max_cosine < 0.95 and r.hits and "below" in r.abstain_reason
    with pytest.raises(ValueError):
        PipelineConfig(abstain_threshold=0.39)
    p.close()


def test_failed_rebuild_keeps_old_generation_queryable(tmp_path, corpus, monkeypatch):
    p = _pipe(tmp_path)
    p.build(corpus)
    before = p.retrieve("dose modification").hits[0].chunk_id
    store = p._get_store()
    monkeypatch.setattr(store, "_write_manifest", lambda m: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(OSError):
        p.build(corpus)
    monkeypatch.undo()
    p.close()
    q = _pipe(tmp_path)
    assert q.retrieve("dose modification").hits[0].chunk_id == before
    q.close()


def test_inspect_traces_all_six_stages_without_persisting(tmp_path, corpus):
    p = _pipe(tmp_path)
    traces = p.inspect(corpus, probe_query="dose modification neutropenia")
    assert [t.stage for t in traces] == [1, 2, 3, 4, 5, 6] and traces[4].sample["candidates"]
    assert not p.is_ready() and traces[1].sample["boundaries"]
    p.close()


@pytest.mark.slow
@pytest.mark.parametrize("idx", [IndexKind.HNSW, IndexKind.HYBRID_RRF])
def test_golden_query_recall_with_real_bge_large(tmp_path, corpus, idx, capsys):
    p = RAGPipeline(_cfg(chunk=ChunkStrategy.RECURSIVE_SECTION, idx=idx, emb=EmbeddingKind.HYBRID_BM25_BGE), storage_dir=tmp_path)
    assert not p.build(corpus).degraded
    golds, found, by_kind = golden_queries(), 0, {}
    for g in golds:
        flt = MetadataFilter(**g["filters"]) if g["filters"] else None
        hits = p.retrieve(g["query"], filters=flt, k=5).hits
        ok = any(g["expected_doc_stem"] in h.payload.doc_id for h in hits)
        found += ok
        by_kind.setdefault(g["kind"], []).append(ok)
    recall = found / len(golds)
    with capsys.disabled():
        print(f"\n[{idx.value}] recall@5 = {recall:.2f}  " + "  ".join(f"{k}={sum(v)}/{len(v)}" for k, v in sorted(by_kind.items())))
    assert recall >= 0.75
    p.close()
