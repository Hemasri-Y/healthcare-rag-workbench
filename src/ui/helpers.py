"""UI logic kept out of app.py so it is unit-testable without a browser. Nothing here touches the API key except to pass it through."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.core.constants import (
    DEV_AUDIT_LOG, PROJECT_ROOT, ChunkStrategy, EmbeddingKind, IndexKind, TokenizerKind, TriageRoute, VectorStoreKind,
)
from src.core.schemas import (
    ChunkingConfig, EmbeddingConfig, IndexConfig, MetadataFilter, PipelineConfig, Stage1Config, TokenizationConfig, VectorStoreConfig,
)

CUSTOM_MODEL = "Custom…"
ROUTE_COLORS = {TriageRoute.DIRECT_GREETING: "blue", TriageRoute.RAG_PROTOCOL_LOOKUP: "green", TriageRoute.CLARIFICATION_NEEDED: "orange",
                TriageRoute.CLINICAL_BOUNDARY_BLOCK: "red"}
STAGE_LABELS = {
    ChunkStrategy.FIXED: "Fixed-size (512 tokens, 64 overlap)", ChunkStrategy.RECURSIVE_SECTION: "Recursive section / clinical header split",
    ChunkStrategy.SEMANTIC: "Semantic similarity breakpoint",
    TokenizerKind.TIKTOKEN_CL100K: "tiktoken cl100k_base", TokenizerKind.TIKTOKEN_O200K: "tiktoken o200k_base", TokenizerKind.HF_BGE: "HuggingFace subword (BGE)",
    TokenizerKind.HF_QWEN: "HuggingFace subword (Qwen)", TokenizerKind.BIOMEDICAL_PORTER: "Biomedical Porter stemmer + stopwords",
    EmbeddingKind.OPENROUTER: "OpenRouter text-embedding-3-small (needs key)", EmbeddingKind.LOCAL_BGE: "Local BGE-large (BAAI/bge-large-en-v1.5)",
    EmbeddingKind.HYBRID_BM25_BGE: "Hybrid sparse + dense (BM25 + BGE)",
    IndexKind.FLAT_IP: "Flat exact (IndexFlatIP)", IndexKind.HNSW: "HNSW graph (M=16, efConstruction=200)", IndexKind.HYBRID_RRF: "Hybrid RRF (BM25 + HNSW, k=60)",
    VectorStoreKind.FAISS_SQLITE: "FAISS (serialized index + SQLite metadata)", VectorStoreKind.CHROMA: "ChromaDB (persistent collection)", VectorStoreKind.QDRANT: "Qdrant (local disk + payload filters)",
}


def label(option: Any) -> str:
    return STAGE_LABELS.get(option, getattr(option, "value", str(option)))


def resolve_model(selection: str, custom: str) -> str:
    return custom.strip() if selection == CUSTOM_MODEL else selection


def build_pipeline_config(*, corpora: list, chunking: ChunkStrategy, tokenizer: TokenizerKind, embedding: EmbeddingKind, index: IndexKind, store: VectorStoreKind,
                          ef_search: int, top_k: int, threshold: float, chunk_tokens: int = 512, overlap_tokens: int = 64) -> tuple[PipelineConfig | None, str | None]:
    """Return (config, None) or (None, friendly error). Pydantic errors never surface as stack traces."""
    try:
        cfg = PipelineConfig(stage1=Stage1Config(corpora=corpora), stage2=ChunkingConfig(strategy=chunking, chunk_tokens=chunk_tokens, overlap_tokens=overlap_tokens),
                             stage3=TokenizationConfig(tokenizer=tokenizer), stage4=EmbeddingConfig(kind=embedding), stage5=IndexConfig(kind=index, ef_search=ef_search),
                             stage6=VectorStoreConfig(kind=store), top_k=top_k, abstain_threshold=threshold)
        return cfg, None
    except ValidationError as exc:
        return None, "; ".join(f"{'.'.join(map(str, e['loc'])) or 'config'}: {e['msg']}" for e in exc.errors())


def build_filter(therapeutic_area: str, doc_type: str, batch_lot: str, protocol_id: str) -> tuple[MetadataFilter | None, str | None]:
    try:
        return MetadataFilter(therapeutic_area=therapeutic_area.strip().lower() or None, doc_type=doc_type or None,
                              batch_lot=batch_lot.strip() or None, protocol_id=protocol_id.strip().upper() or None), None
    except ValidationError as exc:
        return None, "; ".join(e["msg"] for e in exc.errors())


def load_hook_module(name: str, root: Path = PROJECT_ROOT):
    """Load hooks/<name>.py by path (hooks are stdlib-only scripts)."""
    spec = importlib.util.spec_from_file_location(f"_hook_{name}", root / "hooks" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def read_audit_log(path: Path = DEV_AUDIT_LOG) -> tuple[list[dict], dict]:
    import json

    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows, load_hook_module("post_tool_audit").verify_chain(path)
