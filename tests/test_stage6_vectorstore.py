import numpy as np
import pytest

from src.core.constants import VectorStoreKind
from src.core.schemas import ChunkPayload, MetadataFilter, VectorStoreConfig
from src.rag.stage6_vectorstore import close_all_stores, open_store

KINDS = list(VectorStoreKind)
AREAS = ["oncology", "cardiology", "neurology"]
N, DIM = 40, 16


def _data(n=N, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, DIM)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    pays = [ChunkPayload(chunk_id=f"c{i:03d}", chunk_hash=f"h{i}", doc_id=f"doc{i % 5}", text=f"text {i}", doc_type="sop" if i % 2 else "protocol",
                         source_name=f"s{i % 5}", therapeutic_area=AREAS[i % 3], batch_lot=f"LOT-B{i % 4:05d}" if i % 4 else None,
                         protocol_id=f"PRT-2031-{300 + i % 3}", section_title=f"Sec {i}", token_count=i) for i in range(n)]
    return pays, v


@pytest.fixture(autouse=True)
def _teardown():
    yield
    close_all_stores()


@pytest.fixture(params=KINDS, ids=[k.value for k in KINDS])
def store(request, tmp_path):
    s = open_store(VectorStoreConfig(kind=request.param), tmp_path)
    yield s
    s.close()


def _built(store, n=N, seed=0):
    p, v = _data(n, seed)
    store.rebuild(p, v, embedding_model="m", config_fingerprint="fp")
    return p, v


def test_roundtrip_payloads_vectors_and_count(store):
    assert store.load() is None and store.count() == 0
    p, v = _built(store)
    got = store.load()
    assert got.payloads == p and np.allclose(got.vectors, v, atol=1e-5) and got.embedding_model == "m" and got.config_fingerprint == "fp"
    assert store.count() == N and store.info()["generation"] == 1 and store.info()["dim"] == DIM


@pytest.mark.parametrize("flt,pred", [
    (MetadataFilter(therapeutic_area="oncology"), lambda p: p.therapeutic_area == "oncology"),
    (MetadataFilter(doc_type="sop"), lambda p: p.doc_type == "sop"),
    (MetadataFilter(batch_lot="LOT-B00001"), lambda p: p.batch_lot == "LOT-B00001"),
    (MetadataFilter(protocol_id="PRT-2031-301"), lambda p: p.protocol_id == "PRT-2031-301"),
    (MetadataFilter(therapeutic_area="oncology", doc_type="sop"), lambda p: p.therapeutic_area == "oncology" and p.doc_type == "sop"),
])
def test_filter_ids_native(store, flt, pred):
    p, _ = _built(store)
    assert store.filter_ids(flt) == {x.chunk_id for x in p if pred(x)}


def test_filter_none_and_no_match(store):
    p, _ = _built(store)
    assert store.filter_ids(None) == {x.chunk_id for x in p} == store.filter_ids(MetadataFilter())
    assert store.filter_ids(MetadataFilter(protocol_id="PRT-9999-999")) == set()


def test_get_payloads(store):
    p, _ = _built(store)
    got = store.get_payloads(["c003", "c010", "missing"])
    assert got == {"c003": p[3], "c010": p[10]}


@pytest.mark.parametrize("flt", [None, MetadataFilter(therapeutic_area="cardiology"), MetadataFilter(doc_type="sop", therapeutic_area="neurology")])
def test_native_search_matches_bruteforce_and_respects_filter(store, flt):
    p, v = _built(store)
    q = v[7] * 0.9 + v[11] * 0.1
    q /= np.linalg.norm(q)
    allowed = store.filter_ids(flt)
    expect = sorted(((float(v[i] @ q), p[i].chunk_id) for i in range(N) if p[i].chunk_id in allowed), reverse=True)[:5]
    got = store.native_search(q, 5, flt)
    assert [c for c, _ in got] == [c for _, c in expect] and {c for c, _ in got} <= allowed
    assert all(abs(s - e) < 1e-3 for (_, s), (e, _) in zip(got, expect))


def test_native_search_empty_and_no_match(store):
    assert store.native_search(np.ones(DIM, np.float32), 3) == []
    _built(store)
    assert store.native_search(np.ones(DIM, np.float32), 3, MetadataFilter(protocol_id="PRT-9999-999")) == []


def test_persistence_across_reopen(store, tmp_path):
    p, v = _built(store)
    store.close()
    again = open_store(VectorStoreConfig(kind=store.kind), tmp_path)
    try:
        assert again.load().payloads == p and again.count() == N
    finally:
        again.close()


def test_rebuild_bumps_generation_and_removes_old(store):
    _built(store, 30, 1)
    rep = store.rebuild(*_data(12, 2), embedding_model="m2")
    assert rep.generation == 2 and rep.previous_generation == 1 and rep.swapped and rep.n_records == 12
    assert store._generations() == [2] and store.count() == 12 and store.load().embedding_model == "m2"


def test_failed_rebuild_leaves_previous_generation_intact(store, monkeypatch):
    p, v = _built(store)
    orig = store._write_generation

    def write_then_die(gen, payloads, vectors):
        orig(gen, payloads, vectors)  # new generation fully written ...
        raise RuntimeError("crash before swap")  # ... but never swapped in

    monkeypatch.setattr(store, "_write_generation", write_then_die)
    with pytest.raises(RuntimeError):
        store.rebuild(*_data(9, 5), embedding_model="m3")
    monkeypatch.undo()
    assert store.info()["generation"] == 1 and store.load().payloads == p and store._generations() == [1]
    assert store.native_search(v[0], 1)[0][0] == "c000"


def test_failure_at_manifest_swap_is_also_safe(store, monkeypatch):
    p, _ = _built(store)
    monkeypatch.setattr(store, "_write_manifest", lambda m: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        store.rebuild(*_data(7, 6), embedding_model="m")
    monkeypatch.undo()
    assert store.load().payloads == p and store._generations() == [1]


def test_empty_rebuild_clear_and_unnormalised_rejected(store):
    _built(store)
    store.rebuild([], np.zeros((0, DIM), np.float32), embedding_model="m")
    assert store.count() == 0 and store.load().payloads == [] and store.filter_ids(None) == set()
    store.clear()
    assert store.load() is None and store.count() == 0
    with pytest.raises(ValueError):
        store.rebuild(*(_data(3)[0], np.ones((3, DIM), np.float32)), embedding_model="m")


def test_info_fields(store):
    _built(store)
    info = store.info()
    assert {"backend", "generation", "n", "path", "dim", "embedding_model", "fingerprint", "size_bytes"} <= set(info) and info["size_bytes"] > 0


def test_context_manager(tmp_path):
    with open_store(VectorStoreConfig(kind=VectorStoreKind.CHROMA), tmp_path) as s:
        _built(s)
    with open_store(VectorStoreConfig(kind=VectorStoreKind.CHROMA), tmp_path) as s:
        assert s.count() == N


@pytest.mark.parametrize("kind", [VectorStoreKind.CHROMA, VectorStoreKind.QDRANT])
def test_two_stores_share_one_locked_client(kind, tmp_path):
    a, b = (open_store(VectorStoreConfig(kind=kind), tmp_path) for _ in range(2))
    _built(a)
    assert b.count() == N and b.filter_ids(MetadataFilter(doc_type="sop"))
    a.close()
    assert b.count() == N  # client survives while a reference remains
    b.close()
    c = open_store(VectorStoreConfig(kind=kind), tmp_path)
    assert c.count() == N
    c.close()


def test_qdrant_in_memory_mode():
    s = open_store(VectorStoreConfig(kind=VectorStoreKind.QDRANT), ":memory:")
    p, _ = _built(s)
    assert s.load().payloads == p and s.filter_ids(MetadataFilter(doc_type="sop"))
    s.close()
    with pytest.raises(ValueError):
        open_store(VectorStoreConfig(kind=VectorStoreKind.CHROMA), ":memory:")
