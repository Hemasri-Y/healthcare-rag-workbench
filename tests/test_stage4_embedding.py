import numpy as np
import pytest

from src.core.constants import L2_NORM_TOLERANCE, ChunkStrategy, DocType, EmbeddingKind
from src.core.errors import ApiKeyMissingError, CapstoneError
from src.core.schemas import Chunk, DocumentMetadata, EmbeddingConfig
from src.core.synthetic_phi import fake_openrouter_key
from src.rag import stage4_embedding as s4
from src.rag.stage2_chunking import compute_chunk_hash


def _chunks(texts):
    out = []
    for i, t in enumerate(texts):
        h = compute_chunk_hash(t)
        out.append(Chunk(chunk_id=f"d::{i:04d}::{h[:12]}", chunk_hash=h, doc_id="d", ordinal=i, text=t, strategy=ChunkStrategy.FIXED,
                         metadata=DocumentMetadata(doc_type=DocType.SOP, source_name="d")))
    return out


def _unit(v):
    return abs(np.linalg.norm(v, axis=-1) - 1).max() < L2_NORM_TOLERANCE


class Counting(s4.HashingEmbedder):
    def __init__(self):
        super().__init__(64)
        self.texts_embedded = 0

    def embed_documents(self, texts):
        self.texts_embedded += len(texts)
        return super().embed_documents(texts)


class FakeClient:
    has_key = True

    def __init__(self, scale=7.0):
        self.batches, self.scale = [], scale

    def embeddings(self, model, inputs):
        self.batches.append(list(inputs))
        rows = [[self.scale * (ord(t[0]) % 5 + 1), self.scale, 1.0] for t in inputs]
        return type("R", (), {"vectors": rows, "usage": None})()


def test_hashing_embedder_is_deterministic_unit_norm_and_semantic_enough():
    e = s4.HashingEmbedder()
    a, b = e.embed_documents(["neutropenia dose hold", "neutropenia dose hold"])
    assert np.allclose(a, b) and _unit(a[None]) and e.embed_query("x").dtype == np.float32
    near = float(e.embed_query("grade 3 neutropenia dose hold") @ a)
    far = float(e.embed_query("freezer storage temperature excursion") @ a)
    assert near > far


def test_l2_normalize_zero_safe_and_dtype():
    out = s4.l2_normalize(np.array([[0.0, 0.0], [3.0, 4.0]]))
    assert out.dtype == np.float32 and np.allclose(out[1], [0.6, 0.8]) and np.all(out[0] == 0)


def test_cache_second_run_is_all_hits_with_zero_embedder_calls(tmp_path):
    cache, emb = s4.EmbeddingCache(tmp_path / "c.sqlite"), Counting()
    chunks = _chunks(["alpha one", "beta two", "gamma three", "alpha one"])  # one duplicate hash
    first = s4.embed_chunks(chunks, emb, cache)
    assert first.cache_misses == 3 and emb.texts_embedded == 3 and first.vectors.shape == (4, 64) and _unit(first.vectors)
    assert np.allclose(first.vectors[0], first.vectors[3])
    emb.texts_embedded = 0
    second = s4.embed_chunks(chunks, emb, cache)
    assert second.cache_hits == 3 and second.cache_misses == 0 and second.api_calls == 0 and emb.texts_embedded == 0
    assert np.allclose(first.vectors, second.vectors) and cache.stats()["entries"] == 3


def test_cache_keys_include_model(tmp_path):
    cache = s4.EmbeddingCache(tmp_path / "c.sqlite")
    cache.put_many("m1", {"h": np.ones(3, np.float32)})
    assert "h" in cache.get_many("m1", ["h"]) and cache.get_many("m2", ["h"]) == {}
    cache.close()
    assert cache.get_many("m1", ["h"])  # per-operation connections: still usable after close()


def test_order_preserved_and_empty_input():
    e = s4.HashingEmbedder(32)
    ch = _chunks(["zeta", "alpha", "mu"])
    b = s4.embed_chunks(ch, e, None)
    assert b.chunk_ids == [c.chunk_id for c in ch] and np.allclose(b.vectors[1], e.embed_query("alpha"))
    assert s4.embed_chunks([], e, None).vectors.shape[0] == 0


def test_openrouter_embedder_batches_normalises_and_orders():
    fc = FakeClient()
    emb = s4.OpenRouterEmbedder(fc, batch_size=2)
    out = emb.embed_documents(["a", "b", "c", "d", "e"])
    assert [len(b) for b in fc.batches] == [2, 2, 1] and out.shape == (5, 3) and _unit(out) and emb.calls == 3


def test_build_embedder_openrouter_requires_key_without_fallback():
    cfg = EmbeddingConfig(kind=EmbeddingKind.OPENROUTER)
    with pytest.raises(ApiKeyMissingError):
        s4.build_embedder(cfg, client=None)
    from src.llm.openrouter_client import OpenRouterClient
    with pytest.raises(ApiKeyMissingError):
        s4.build_embedder(cfg, client=OpenRouterClient(None))
    assert isinstance(s4.build_embedder(cfg, client=OpenRouterClient(fake_openrouter_key(2))), s4.OpenRouterEmbedder)


def test_local_fallback_chain_flags_degraded(monkeypatch):
    def boom(self, name="x"):
        raise OSError("no model")

    monkeypatch.setattr(s4.LocalBgeEmbedder, "__init__", boom)
    e = s4.build_embedder(EmbeddingConfig())
    assert isinstance(e, s4.HashingEmbedder) and e.degraded and "unavailable" in e.degraded_reason
    with pytest.raises(CapstoneError):
        s4.build_embedder(EmbeddingConfig(allow_offline_fallback=False))


@pytest.mark.slow
def test_real_bge_large_is_semantic_and_normalised():
    e = s4.LocalBgeEmbedder()
    assert e.dim == 1024
    docs = e.embed_documents(["The patient reported dyspnea after the second infusion.", "Lyophilised vials are stored at 2-8 C."])
    q = e.embed_query("shortness of breath")
    assert _unit(docs) and float(q @ docs[0]) > float(q @ docs[1]) + 0.1
