import numpy as np
import pytest

from src.core.constants import RRF_K, IndexKind
from src.core.schemas import IndexConfig
from src.rag.stage5_indexing import build_index, rrf_fuse

RNG = np.random.default_rng(0)


def _vecs(n=300, d=32):
    v = RNG.normal(size=(n, d)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True), [f"c{i}" for i in range(n)]


def _toks(n):
    return [[f"w{i}", "common"] for i in range(n)]


def test_rrf_math_exact_and_tie_break():
    out = dict(rrf_fuse([["a", "b", "c"], ["b", "a", "d"]], k=60))
    assert out["a"] == pytest.approx(1 / 61 + 1 / 62) and out["b"] == pytest.approx(1 / 62 + 1 / 61) and out["d"] == pytest.approx(1 / 63)
    assert [c for c, _ in rrf_fuse([["b"], ["a"]])] == ["a", "b"]  # equal scores -> id order
    assert rrf_fuse([]) == [] and RRF_K == 60


def test_flat_is_exact_vs_bruteforce():
    v, ids = _vecs()
    idx = build_index(v, ids, _toks(len(ids)), IndexConfig(kind=IndexKind.FLAT_IP))
    q = v[5] + 0.01
    q /= np.linalg.norm(q)
    got = [c.chunk_id for c in idx.search(q, [], 10)]
    assert got == [ids[i] for i in np.argsort(-(v @ q))[:10]]


def test_hnsw_recall_and_ef_override():
    v, ids = _vecs(400)
    flat = build_index(v, ids, _toks(400), IndexConfig(kind=IndexKind.FLAT_IP))
    hn = build_index(v, ids, _toks(400), IndexConfig(kind=IndexKind.HNSW, ef_search=64))
    recalls = []
    for qi in range(0, 400, 20):
        truth = {c.chunk_id for c in flat.search(v[qi], [], 10)}
        recalls.append(len(truth & {c.chunk_id for c in hn.search(v[qi], [], 10, ef_search=128)}) / 10)
    assert np.mean(recalls) >= 0.9
    p = hn.stats.params
    assert p["M"] == 16 and p["efConstruction"] == 200 and p["efSearch"] == 64 and "memory_method" in p
    assert hn.stats.build_time_ms > 0 and hn.stats.memory_bytes > 0 and hn.stats.n_vectors == 400


@pytest.mark.parametrize("kind", [IndexKind.FLAT_IP, IndexKind.HNSW, IndexKind.HYBRID_RRF])
def test_filter_never_leaks_and_still_fills_k(kind):
    v, ids = _vecs(300)
    idx = build_index(v, ids, _toks(300), IndexConfig(kind=kind))
    allowed = {f"c{i}" for i in range(0, 300, 25)}  # 12 of 300: very selective
    got = idx.search(v[7], ["common"], 10, allowed)
    assert len(got) == 10 and {c.chunk_id for c in got} <= allowed
    assert idx.search(v[7], ["common"], 10, set()) == []


@pytest.mark.parametrize("kind", [IndexKind.FLAT_IP, IndexKind.HNSW, IndexKind.HYBRID_RRF])
def test_empty_index_and_k_larger_than_n(kind):
    e = build_index(np.zeros((0, 8), np.float32), [], [], IndexConfig(kind=kind))
    assert e.search(np.ones(8, np.float32), ["x"], 5) == [] and e.stats.n_vectors == 0
    v, ids = _vecs(6, 8)
    assert len(build_index(v, ids, _toks(6), IndexConfig(kind=kind)).search(v[0], ["common"], 50)) <= 6


def test_hybrid_finds_exact_code_where_dense_is_uninformative():
    n = 120
    v = np.tile(np.eye(16, dtype=np.float32)[0], (n, 1))  # identical vectors: dense can't discriminate
    ids = [f"c{i}" for i in range(n)]
    toks = [["alpha", "beta"] for _ in range(n)]
    toks[77] = ["lot-b24017", "release"]
    dense = build_index(v, ids, toks, IndexConfig(kind=IndexKind.HNSW)).search(v[0], ["lot-b24017"], 5)
    hyb = build_index(v, ids, toks, IndexConfig(kind=IndexKind.HYBRID_RRF)).search(v[0], ["lot-b24017"], 5)
    assert hyb[0].chunk_id == "c77" and hyb[0].bm25_rank == 1 and hyb[0].source == "rrf"
    assert len(dense) == 5 and hyb[0].bm25_score and hyb[0].dense_rank is not None


def test_hybrid_params_reported_and_length_mismatch_rejected():
    v, ids = _vecs(20, 8)
    s = build_index(v, ids, _toks(20), IndexConfig(kind=IndexKind.HYBRID_RRF)).stats
    assert s.params["rrf_k"] == 60 and s.params["fusion_depth"] == 50 and s.params["M"] == 16
    with pytest.raises(ValueError):
        build_index(v, ids[:-1], _toks(20), IndexConfig())
