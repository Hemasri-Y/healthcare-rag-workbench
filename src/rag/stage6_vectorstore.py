"""Stage 6 — vector database & persistence: FAISS+SQLite, ChromaDB, Qdrant behind one interface.

Atomic rebuild = generation swap: generation N+1 is written completely, then ``manifest.json`` is replaced
with ``os.replace`` (atomic on POSIX). Any failure before the swap leaves generation N fully queryable.
Metadata filtering (therapeutic_area / doc_type / batch_lot / protocol_id) is native in every backend.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any, NamedTuple

import faiss
import numpy as np

from src.core.constants import L2_NORM_TOLERANCE, STORAGE_DIR, VectorStoreKind
from src.core.schemas import ChunkPayload, MetadataFilter, RebuildReport, VectorStoreConfig

log = logging.getLogger(__name__)
_FILTER_FIELDS = ("therapeutic_area", "doc_type", "batch_lot", "protocol_id")  # fixed allowlist (also SQL column names)
_PAYLOAD_FIELDS = tuple(ChunkPayload.model_fields)


class StoredCollection(NamedTuple):
    payloads: list[ChunkPayload]
    vectors: np.ndarray
    embedding_model: str
    config_fingerprint: str | None


# ------------------------------------------------------------------ shared client registry
_REGISTRY: dict[str, list[Any]] = {}  # key -> [client, refcount, closer]
_REG_LOCK = threading.Lock()


def _acquire(key: str, factory: Callable[[], Any], closer: Callable[[Any], None]) -> Any:
    with _REG_LOCK:
        if key in _REGISTRY:
            _REGISTRY[key][1] += 1
            return _REGISTRY[key][0]
        client = factory()
        _REGISTRY[key] = [client, 1, closer]
        return client


def _release(key: str) -> None:
    with _REG_LOCK:
        entry = _REGISTRY.get(key)
        if not entry:
            return
        entry[1] -= 1
        if entry[1] <= 0:
            del _REGISTRY[key]
            _safe_close(entry[0], entry[2])


def _safe_close(client: Any, closer: Callable[[Any], None]) -> None:
    try:
        closer(client)
    except Exception as exc:  # noqa: BLE001 - closing must never mask the caller's real outcome
        log.warning("vector client close failed: %s", type(exc).__name__)


def close_all_stores() -> None:
    with _REG_LOCK:
        entries = list(_REGISTRY.values())
        _REGISTRY.clear()
    for client, _refs, closer in entries:
        _safe_close(client, closer)


def _close_chroma(client: Any) -> None:
    import chromadb

    getattr(client, "close", lambda: client._system.stop())()
    chromadb.api.client.SharedSystemClient.clear_system_cache()


# ------------------------------------------------------------------ base class
class VectorStore(ABC):
    kind: VectorStoreKind

    def __init__(self, cfg: VectorStoreConfig, storage_dir: Path | str):
        self.collection = cfg.collection
        self.memory = str(storage_dir) == ":memory:"
        self.root: Path | None = None if self.memory else Path(storage_dir) / self.kind.value
        self._mem_manifest: dict | None = None
        if self.root:
            self.root.mkdir(parents=True, exist_ok=True)

    # ---- manifest (the atomic pointer)
    def _read_manifest(self) -> dict | None:
        if self.memory:
            return self._mem_manifest
        path = self.root / "manifest.json"  # type: ignore[operator]
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def _write_manifest(self, manifest: dict) -> None:
        if self.memory:
            self._mem_manifest = manifest
            return
        final = self.root / "manifest.json"  # type: ignore[operator]
        tmp = final.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(manifest, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, final)

    # ---- public API
    def rebuild(self, payloads: Sequence[ChunkPayload], vectors: np.ndarray, *, embedding_model: str,
                config_fingerprint: str | None = None) -> RebuildReport:
        vecs = np.ascontiguousarray(vectors, dtype=np.float32).reshape(len(payloads), -1) if len(payloads) else np.zeros((0, 1), np.float32)
        if len(vecs) != len(payloads):
            raise ValueError("payloads and vectors must have equal length")
        if len(vecs) and np.abs(np.linalg.norm(vecs, axis=1) - 1).max() > L2_NORM_TOLERANCE * 10:
            raise ValueError("vectors must be L2-normalised before they are stored")
        t0 = time.perf_counter()
        prev = self._read_manifest()
        gen = (prev["generation"] if prev else 0) + 1
        try:
            self._write_generation(gen, list(payloads), vecs)
            self._write_manifest({"generation": gen, "embedding_model": embedding_model, "fingerprint": config_fingerprint,
                                  "dim": int(vecs.shape[1]), "n": len(payloads)})
        except BaseException:
            self._drop_quietly(gen)
            raise
        for old in self._generations():
            if old != gen:
                self._drop_quietly(old)
        return RebuildReport(backend=self.kind, generation=gen, n_records=len(payloads), duration_ms=(time.perf_counter() - t0) * 1000,
                             swapped=True, previous_generation=prev["generation"] if prev else None)

    def _drop_quietly(self, gen: int) -> None:
        try:
            self._drop_generation(gen)
        except Exception as exc:  # noqa: BLE001
            log.warning("could not remove generation %d: %s", gen, type(exc).__name__)

    def load(self) -> StoredCollection | None:
        m = self._read_manifest()
        if not m:
            return None
        payloads, vectors = self._read_generation(m["generation"], m["dim"])
        return StoredCollection(payloads, vectors, m.get("embedding_model", ""), m.get("fingerprint"))

    def count(self) -> int:
        m = self._read_manifest()
        return self._count_generation(m["generation"]) if m else 0

    def info(self) -> dict:
        m = self._read_manifest() or {}
        size = sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file()) if self.root and self.root.exists() else 0
        return {"backend": self.kind.value, "generation": m.get("generation"), "n": self.count(), "path": str(self.root or ":memory:"),
                "dim": m.get("dim"), "embedding_model": m.get("embedding_model"), "fingerprint": m.get("fingerprint"), "size_bytes": size}

    def clear(self) -> None:
        for g in self._generations():
            self._drop_generation(g)
        if self.memory:
            self._mem_manifest = None
        elif (self.root / "manifest.json").exists():  # type: ignore[operator]
            (self.root / "manifest.json").unlink()  # type: ignore[operator]

    def __enter__(self) -> "VectorStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---- backend hooks
    @abstractmethod
    def _write_generation(self, gen: int, payloads: list[ChunkPayload], vectors: np.ndarray) -> None: ...
    @abstractmethod
    def _read_generation(self, gen: int, dim: int) -> tuple[list[ChunkPayload], np.ndarray]: ...
    @abstractmethod
    def _drop_generation(self, gen: int) -> None: ...
    @abstractmethod
    def _generations(self) -> list[int]: ...
    @abstractmethod
    def _count_generation(self, gen: int) -> int: ...
    @abstractmethod
    def filter_ids(self, flt: MetadataFilter | None) -> set[str]: ...
    @abstractmethod
    def get_payloads(self, chunk_ids: Sequence[str]) -> dict[str, ChunkPayload]: ...
    @abstractmethod
    def native_search(self, query_vec: np.ndarray, k: int, flt: MetadataFilter | None = None) -> list[tuple[str, float]]: ...
    @abstractmethod
    def close(self) -> None: ...


def _active_gen(store: VectorStore) -> int | None:
    m = store._read_manifest()
    return m["generation"] if m else None


def _hydrate(row: dict[str, Any]) -> ChunkPayload:
    return ChunkPayload(**{f: row.get(f) for f in _PAYLOAD_FIELDS if row.get(f) is not None})


# ------------------------------------------------------------------ FAISS + SQLite
class FaissSqliteStore(VectorStore):
    kind = VectorStoreKind.FAISS_SQLITE

    def __init__(self, cfg: VectorStoreConfig, storage_dir: Path | str):
        if str(storage_dir) == ":memory:":
            raise ValueError(":memory: storage is only supported by the qdrant backend")
        super().__init__(cfg, storage_dir)
        self._index_cache: tuple[int, Any] | None = None

    def _gdir(self, gen: int) -> Path:
        return self.root / f"g{gen}"  # type: ignore[operator]

    def _write_generation(self, gen: int, payloads: list[ChunkPayload], vectors: np.ndarray) -> None:
        d = self._gdir(gen)
        d.mkdir(parents=True)
        cols = ", ".join(f"{f} TEXT" if f not in ("token_count",) else f"{f} INTEGER" for f in _PAYLOAD_FIELDS)
        with closing(sqlite3.connect(d / "meta.sqlite")) as con:
            con.execute(f"CREATE TABLE chunks (pos INTEGER PRIMARY KEY, {cols})")
            marks = ",".join("?" * (len(_PAYLOAD_FIELDS) + 1))
            con.executemany(f"INSERT INTO chunks VALUES ({marks})",
                            [(i, *[getattr(p, f) for f in _PAYLOAD_FIELDS]) for i, p in enumerate(payloads)])
            for f in (*_FILTER_FIELDS, "chunk_id"):
                con.execute(f"CREATE INDEX idx_{f} ON chunks ({f})")
            con.commit()
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(d / "index.faiss"))
        np.save(d / "vectors.npy", vectors)
        self._index_cache = None

    def _read_generation(self, gen: int, dim: int) -> tuple[list[ChunkPayload], np.ndarray]:
        d = self._gdir(gen)
        with closing(sqlite3.connect(d / "meta.sqlite")) as con:
            con.row_factory = sqlite3.Row
            rows = [dict(r) for r in con.execute("SELECT * FROM chunks ORDER BY pos")]
        return [_hydrate(r) for r in rows], np.load(d / "vectors.npy")

    def _drop_generation(self, gen: int) -> None:
        shutil.rmtree(self._gdir(gen), ignore_errors=True)
        self._index_cache = None

    def _generations(self) -> list[int]:
        return sorted(int(p.name[1:]) for p in self.root.glob("g[0-9]*") if p.is_dir())  # type: ignore[union-attr]

    def _connect(self, gen: int) -> sqlite3.Connection:
        con = sqlite3.connect(self._gdir(gen) / "meta.sqlite")
        con.row_factory = sqlite3.Row
        return con

    def _count_generation(self, gen: int) -> int:
        with closing(self._connect(gen)) as con:
            return con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    @staticmethod
    def _where(flt: MetadataFilter | None) -> tuple[str, list[str]]:
        items = [(k, v) for k, v in (flt.as_dict() if flt else {}).items() if k in _FILTER_FIELDS]
        return (" WHERE " + " AND ".join(f"{k} = ?" for k, _ in items), [v for _, v in items]) if items else ("", [])

    def filter_ids(self, flt: MetadataFilter | None) -> set[str]:
        gen = _active_gen(self)
        if gen is None:
            return set()
        clause, params = self._where(flt)
        with closing(self._connect(gen)) as con:
            return {r[0] for r in con.execute(f"SELECT chunk_id FROM chunks{clause}", params)}

    def get_payloads(self, chunk_ids: Sequence[str]) -> dict[str, ChunkPayload]:
        gen, out = _active_gen(self), {}
        if gen is None:
            return out
        with closing(self._connect(gen)) as con:
            for i in range(0, len(chunk_ids), 500):
                part = list(chunk_ids[i : i + 500])
                for r in con.execute(f"SELECT * FROM chunks WHERE chunk_id IN ({','.join('?' * len(part))})", part):
                    out[r["chunk_id"]] = _hydrate(dict(r))
        return out

    def native_search(self, query_vec: np.ndarray, k: int, flt: MetadataFilter | None = None) -> list[tuple[str, float]]:
        gen = _active_gen(self)
        if gen is None or k <= 0:
            return []
        if self._index_cache is None or self._index_cache[0] != gen:
            self._index_cache = (gen, faiss.read_index(str(self._gdir(gen) / "index.faiss")))
        index = self._index_cache[1]
        clause, params = self._where(flt)
        with closing(self._connect(gen)) as con:
            allowed = [r[0] for r in con.execute(f"SELECT pos FROM chunks{clause}", params)]
            if not allowed:
                return []
            q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
            sp = faiss.SearchParameters(sel=faiss.IDSelectorBatch(np.asarray(allowed, dtype="int64"))) if flt and not flt.is_empty() else None
            scores, idx = index.search(q, min(k, index.ntotal), params=sp)
            pairs = [(int(i), float(s)) for s, i in zip(scores[0], idx[0]) if i >= 0]
            names = {r[0]: r[1] for r in con.execute(f"SELECT pos, chunk_id FROM chunks WHERE pos IN ({','.join('?' * len(pairs))})",
                                                    [p for p, _ in pairs])} if pairs else {}
        return [(names[p], s) for p, s in pairs]

    def close(self) -> None:
        self._index_cache = None


# ------------------------------------------------------------------ ChromaDB
class ChromaStore(VectorStore):
    kind = VectorStoreKind.CHROMA

    def __init__(self, cfg: VectorStoreConfig, storage_dir: Path | str):
        if str(storage_dir) == ":memory:":
            raise ValueError(":memory: storage is only supported by the qdrant backend")
        super().__init__(cfg, storage_dir)
        import chromadb

        self._key = f"chroma:{(self.root / 'db').resolve()}"  # type: ignore[operator]
        self._client = _acquire(self._key, lambda: chromadb.PersistentClient(path=str(self.root / "db")), _close_chroma)  # type: ignore[operator]
        self._open = True

    def _name(self, gen: int) -> str:
        return f"{self.collection}_g{gen}"

    def _write_generation(self, gen: int, payloads: list[ChunkPayload], vectors: np.ndarray) -> None:
        col = self._client.create_collection(self._name(gen), configuration={"hnsw": {"space": "cosine"}})
        step = max(1, min(self._client.get_max_batch_size(), 1000))
        for i in range(0, len(payloads), step):
            part = payloads[i : i + step]
            metas = [{**{k: v for k, v in p.model_dump(exclude={"text"}).items() if v is not None}, "pos": i + j} for j, p in enumerate(part)]
            col.add(ids=[p.chunk_id for p in part], embeddings=vectors[i : i + step], documents=[p.text for p in part], metadatas=metas)

    def _col(self, gen: int | None = None):
        gen = gen if gen is not None else _active_gen(self)
        return None if gen is None else self._client.get_collection(self._name(gen))

    def _read_generation(self, gen: int, dim: int) -> tuple[list[ChunkPayload], np.ndarray]:
        got = self._col(gen).get(include=["embeddings", "documents", "metadatas"])
        order = sorted(range(len(got["ids"])), key=lambda i: got["metadatas"][i]["pos"])
        payloads = [_hydrate({**got["metadatas"][i], "text": got["documents"][i]}) for i in order]
        vecs = np.asarray(got["embeddings"], dtype=np.float32)[order] if order else np.zeros((0, dim), np.float32)
        return payloads, vecs

    def _drop_generation(self, gen: int) -> None:
        if self._name(gen) in {c if isinstance(c, str) else c.name for c in self._client.list_collections()}:
            self._client.delete_collection(self._name(gen))

    def _generations(self) -> list[int]:
        pre = f"{self.collection}_g"
        names = [c if isinstance(c, str) else c.name for c in self._client.list_collections()]
        return sorted(int(n[len(pre):]) for n in names if n.startswith(pre) and n[len(pre):].isdigit())

    def _count_generation(self, gen: int) -> int:
        return self._col(gen).count()

    @staticmethod
    def _where(flt: MetadataFilter | None) -> dict | None:
        items = [{k: v} for k, v in (flt.as_dict() if flt else {}).items() if k in _FILTER_FIELDS]
        return None if not items else items[0] if len(items) == 1 else {"$and": items}

    def filter_ids(self, flt: MetadataFilter | None) -> set[str]:
        col = self._col()
        return set(col.get(where=self._where(flt), include=[])["ids"]) if col else set()

    def get_payloads(self, chunk_ids: Sequence[str]) -> dict[str, ChunkPayload]:
        col, out = self._col(), {}
        for i in range(0, len(chunk_ids) if col else 0, 500):
            got = col.get(ids=list(chunk_ids[i : i + 500]), include=["documents", "metadatas"])
            for cid, doc, meta in zip(got["ids"], got["documents"], got["metadatas"]):
                out[cid] = _hydrate({**meta, "text": doc})
        return out

    def native_search(self, query_vec: np.ndarray, k: int, flt: MetadataFilter | None = None) -> list[tuple[str, float]]:
        col = self._col()
        if col is None or k <= 0 or col.count() == 0:
            return []
        r = col.query(query_embeddings=[np.asarray(query_vec, np.float32).tolist()], n_results=min(k, col.count()),
                      where=self._where(flt), include=["distances"])
        return [(cid, 1.0 - float(d)) for cid, d in zip(r["ids"][0], r["distances"][0])]

    def close(self) -> None:
        if self._open:
            self._open = False
            _release(self._key)


# ------------------------------------------------------------------ Qdrant
class QdrantStore(VectorStore):
    kind = VectorStoreKind.QDRANT

    def __init__(self, cfg: VectorStoreConfig, storage_dir: Path | str):
        super().__init__(cfg, storage_dir)
        from qdrant_client import QdrantClient

        if self.memory:
            self._key, self._client = f"qdrant:memory:{id(self)}", None
            self._client = _acquire(self._key, lambda: QdrantClient(":memory:"), lambda c: c.close())
        else:
            self._key = f"qdrant:{(self.root / 'db').resolve()}"  # type: ignore[operator]
            self._client = _acquire(self._key, lambda: QdrantClient(path=str(self.root / "db")), lambda c: c.close())  # type: ignore[operator]
        self._open = True

    def _name(self, gen: int) -> str:
        return f"{self.collection}_g{gen}"

    def _write_generation(self, gen: int, payloads: list[ChunkPayload], vectors: np.ndarray) -> None:
        from qdrant_client import models as m

        self._client.create_collection(self._name(gen), vectors_config=m.VectorParams(size=int(vectors.shape[1]), distance=m.Distance.COSINE))
        for i in range(0, len(payloads), 256):
            part = payloads[i : i + 256]
            self._client.upsert(self._name(gen), points=[
                m.PointStruct(id=i + j, vector=vectors[i + j].tolist(), payload={**p.model_dump(), "pos": i + j}) for j, p in enumerate(part)])

    def _read_generation(self, gen: int, dim: int) -> tuple[list[ChunkPayload], np.ndarray]:
        rows: list[tuple[int, dict, list[float]]] = []
        offset = None
        while True:
            pts, offset = self._client.scroll(self._name(gen), limit=256, offset=offset, with_payload=True, with_vectors=True)
            rows += [(p.id, p.payload, p.vector) for p in pts]
            if offset is None:
                break
        rows.sort(key=lambda r: r[0])
        return [_hydrate(r[1]) for r in rows], (np.asarray([r[2] for r in rows], np.float32) if rows else np.zeros((0, dim), np.float32))

    def _drop_generation(self, gen: int) -> None:
        if self._client.collection_exists(self._name(gen)):
            self._client.delete_collection(self._name(gen))

    def _generations(self) -> list[int]:
        pre = f"{self.collection}_g"
        names = [c.name for c in self._client.get_collections().collections]
        return sorted(int(n[len(pre):]) for n in names if n.startswith(pre) and n[len(pre):].isdigit())

    def _count_generation(self, gen: int) -> int:
        return self._client.count(self._name(gen), exact=True).count

    @staticmethod
    def _filter(flt: MetadataFilter | None):
        from qdrant_client import models as m

        items = [(k, v) for k, v in (flt.as_dict() if flt else {}).items() if k in _FILTER_FIELDS]
        return m.Filter(must=[m.FieldCondition(key=k, match=m.MatchValue(value=v)) for k, v in items]) if items else None

    def filter_ids(self, flt: MetadataFilter | None) -> set[str]:
        gen, ids, offset = _active_gen(self), set(), None
        while gen is not None:
            pts, offset = self._client.scroll(self._name(gen), scroll_filter=self._filter(flt), limit=512, offset=offset,
                                              with_payload=["chunk_id"], with_vectors=False)
            ids |= {p.payload["chunk_id"] for p in pts}
            if offset is None:
                break
        return ids

    def get_payloads(self, chunk_ids: Sequence[str]) -> dict[str, ChunkPayload]:
        from qdrant_client import models as m

        gen, out = _active_gen(self), {}
        for i in range(0, len(chunk_ids) if gen is not None else 0, 200):
            flt = m.Filter(must=[m.FieldCondition(key="chunk_id", match=m.MatchAny(any=list(chunk_ids[i : i + 200])))])
            pts, _ = self._client.scroll(self._name(gen), scroll_filter=flt, limit=200, with_payload=True, with_vectors=False)
            out.update({p.payload["chunk_id"]: _hydrate(p.payload) for p in pts})
        return out

    def native_search(self, query_vec: np.ndarray, k: int, flt: MetadataFilter | None = None) -> list[tuple[str, float]]:
        gen = _active_gen(self)
        if gen is None or k <= 0 or self._count_generation(gen) == 0:
            return []
        res = self._client.query_points(self._name(gen), query=np.asarray(query_vec, np.float32).tolist(), limit=k,
                                        query_filter=self._filter(flt), with_payload=["chunk_id"]).points
        return [(p.payload["chunk_id"], float(p.score)) for p in res]

    def close(self) -> None:
        if self._open:
            self._open = False
            _release(self._key)


_BACKENDS: dict[VectorStoreKind, type[VectorStore]] = {
    VectorStoreKind.FAISS_SQLITE: FaissSqliteStore, VectorStoreKind.CHROMA: ChromaStore, VectorStoreKind.QDRANT: QdrantStore}


def open_store(cfg: VectorStoreConfig, storage_dir: Path | str = STORAGE_DIR) -> VectorStore:
    return _BACKENDS[cfg.kind](cfg, storage_dir)
