"""Shared Pydantic v2 schemas — the data contract between all pipeline stages and agents.

Rules: Pydantic v2 only (model_config / field_validator / model_validator / model_dump).
No schema stores API keys, raw prompts, or unredacted PHI.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.core.constants import (
    BATCH_LOT_STRICT_RE,
    CHUNK_OVERLAP_MAX_RATIO,
    CHUNK_OVERLAP_MIN_RATIO,
    DEFAULT_TOKEN_BUDGET,
    EMBEDDING_MODEL_LOCAL,
    EMBEDDING_MODEL_OPENROUTER,
    FIXED_CHUNK_OVERLAP_TOKENS,
    FIXED_CHUNK_TOKENS,
    HNSW_EF_CONSTRUCTION,
    HNSW_EF_SEARCH_DEFAULT,
    HNSW_M,
    MIN_SIMILARITY,
    RRF_K,
    ChunkStrategy,
    DocType,
    EmbeddingKind,
    IndexKind,
    Stage1Corpus,
    TokenizerKind,
    TriageRoute,
    VectorStoreKind,
)

_STRICT = ConfigDict(extra="forbid")


# =========================================================================== Stage 1
class RedactionReport(BaseModel):
    """What was redacted — counts by PHI type only. NEVER the redacted values."""

    model_config = _STRICT
    counts: dict[str, int] = Field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def merge(self, other: "RedactionReport") -> "RedactionReport":
        merged = dict(self.counts)
        for k, v in other.counts.items():
            merged[k] = merged.get(k, 0) + v
        return RedactionReport(counts=merged)


class DocumentMetadata(BaseModel):
    model_config = _STRICT
    doc_type: DocType
    source_name: str
    title: str | None = None
    protocol_id: str | None = None
    therapeutic_area: str | None = None
    batch_lot: str | None = None
    effective_date: str | None = None  # ISO-8601 date string (YYYY-MM-DD)


class NormalizedDocument(BaseModel):
    """Output of Stage 1: watermark/header-stripped, PHI-redacted text + extracted metadata."""

    model_config = _STRICT
    doc_id: str
    corpus: Stage1Corpus
    text: str
    metadata: DocumentMetadata
    redaction: RedactionReport = Field(default_factory=RedactionReport)
    stripped_boilerplate_lines: int = 0
    raw_char_count: int = 0


# =========================================================================== Stage 2
class Chunk(BaseModel):
    model_config = _STRICT
    chunk_id: str  # f"{doc_id}::{ordinal:04d}::{chunk_hash[:12]}"
    chunk_hash: str  # sha256 hex of whitespace-normalised text — content-addressed cache key
    doc_id: str
    ordinal: int
    text: str
    strategy: ChunkStrategy
    section_title: str | None = None
    start_char: int = 0
    end_char: int = 0
    token_count: int = 0  # cl100k_base count used by the chunker
    overlap_tokens: int = 0  # tokens shared with the PREVIOUS chunk (0 for the first / header splits)
    contains_table: bool = False
    contains_criteria: bool = False  # inclusion/exclusion criteria block kept intact
    metadata: DocumentMetadata


# =========================================================================== Stage 3
class TokenizedChunk(BaseModel):
    """Dual representation: subword ids (dense side) + stemmed lexical tokens (sparse/exact side)."""

    model_config = _STRICT
    chunk_id: str
    chunk_hash: str
    tokenizer: TokenizerKind
    tokenizer_name: str  # resolved concrete name (e.g. "cl100k_base" or "BAAI/bge-large-en-v1.5")
    degraded: bool = False  # True when the requested tokenizer was unavailable and a fallback was used
    subword_ids: list[int]
    token_count: int
    budget: int = DEFAULT_TOKEN_BUDGET
    over_budget: bool = False
    lexical_tokens: list[str]  # Porter-stemmed, stopword-filtered; codes/numerics kept verbatim
    exact_codes: list[str]  # drug / lot / protocol codes, upper-cased, verbatim


# =========================================================================== Stage 4
@dataclass
class EmbeddingBatch:
    """Dense vectors for a list of chunks. vectors are float32, shape (n, dim), L2-normalised."""

    chunk_ids: list[str]
    chunk_hashes: list[str]
    vectors: np.ndarray
    model: str
    dim: int
    cache_hits: int = 0
    cache_misses: int = 0
    api_calls: int = 0
    degraded: bool = False
    degraded_reason: str | None = None
    duration_ms: float = 0.0


# =========================================================================== Stage 5
class IndexStats(BaseModel):
    model_config = _STRICT
    kind: IndexKind
    n_vectors: int
    dim: int
    build_time_ms: float
    memory_bytes: int
    params: dict[str, Any] = Field(default_factory=dict)  # M, efConstruction, efSearch, rrf_k, bm25 params...


class Candidate(BaseModel):
    """A raw candidate from a Stage 5 index (before payload hydration / exact cosine rescoring)."""

    model_config = _STRICT
    chunk_id: str
    score: float  # index-native score (IP / BM25 / RRF fusion)
    rank: int
    source: Literal["dense", "bm25", "rrf"]
    dense_rank: int | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None


# =========================================================================== Stage 6
class MetadataFilter(BaseModel):
    """Exact-match metadata filter. Unset fields do not constrain."""

    model_config = _STRICT
    therapeutic_area: str | None = None
    doc_type: str | None = None
    batch_lot: str | None = None
    protocol_id: str | None = None

    @field_validator("batch_lot")
    @classmethod
    def _validate_lot(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = v.strip().upper()
        if not BATCH_LOT_STRICT_RE.match(v):
            raise ValueError("malformed batch lot identifier (expected LOT-XXXXX..)")
        return v

    def is_empty(self) -> bool:
        return not any(self.as_dict().values())

    def as_dict(self) -> dict[str, str]:
        return {k: v for k, v in self.model_dump().items() if v}


class ChunkPayload(BaseModel):
    """What the vector DB stores next to each vector (payload / SQLite row / Chroma metadata)."""

    model_config = _STRICT
    chunk_id: str
    chunk_hash: str
    doc_id: str
    text: str
    section_title: str | None = None
    doc_type: str
    source_name: str
    title: str | None = None
    protocol_id: str | None = None
    therapeutic_area: str | None = None
    batch_lot: str | None = None
    effective_date: str | None = None
    token_count: int = 0


class RebuildReport(BaseModel):
    model_config = _STRICT
    backend: VectorStoreKind
    generation: int
    n_records: int
    duration_ms: float
    swapped: bool  # True once the manifest pointer atomically switched to the new generation
    previous_generation: int | None = None


# ========================================================================== Retrieval
class SearchHit(BaseModel):
    model_config = _STRICT
    chunk_id: str
    score: float  # fusion / index score used for ranking
    cosine: float  # EXACT cosine(query_vec, chunk_vec) — the only value compared to the abstain threshold
    dense_rank: int | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    payload: ChunkPayload

    @property
    def source_id(self) -> str:
        """Human-meaningful citation id: protocol_id, else doc_id."""
        return self.payload.protocol_id or self.payload.doc_id


class RetrievalResult(BaseModel):
    model_config = _STRICT
    query: str  # already PHI-redacted by the caller
    hits: list[SearchHit] = Field(default_factory=list)
    abstained: bool = False
    abstain_reason: str | None = None
    max_cosine: float | None = None
    threshold: float = MIN_SIMILARITY
    filters_applied: dict[str, str] = Field(default_factory=dict)
    timings_ms: dict[str, float] = Field(default_factory=dict)


# =============================================================== Config (per-stage UI choices)
class Stage1Config(BaseModel):
    model_config = _STRICT
    corpora: list[Stage1Corpus] = Field(default_factory=lambda: list(Stage1Corpus))
    redact_phi: bool = True

    @field_validator("redact_phi")
    @classmethod
    def _redaction_mandatory(cls, v: bool) -> bool:
        if not v:
            raise ValueError("PHI redaction before chunking is mandatory and cannot be disabled")
        return v


class ChunkingConfig(BaseModel):
    model_config = _STRICT
    strategy: ChunkStrategy = ChunkStrategy.FIXED
    chunk_tokens: int = Field(default=FIXED_CHUNK_TOKENS, ge=64, le=2048)
    overlap_tokens: int = Field(default=FIXED_CHUNK_OVERLAP_TOKENS, ge=0)
    semantic_percentile: float = Field(default=90.0, ge=50.0, le=99.0)
    min_chunk_tokens: int = Field(default=48, ge=8)

    @model_validator(mode="after")
    def _overlap_band(self) -> "ChunkingConfig":
        ratio = self.overlap_tokens / self.chunk_tokens
        lo, hi = CHUNK_OVERLAP_MIN_RATIO - 1e-9, CHUNK_OVERLAP_MAX_RATIO + 1e-9
        if not (lo <= ratio <= hi):
            raise ValueError(
                f"overlap ratio {ratio:.3f} outside the mandatory "
                f"{CHUNK_OVERLAP_MIN_RATIO:.0%}-{CHUNK_OVERLAP_MAX_RATIO:.0%} band"
            )
        return self


class TokenizationConfig(BaseModel):
    model_config = _STRICT
    tokenizer: TokenizerKind = TokenizerKind.TIKTOKEN_CL100K
    token_budget: int = Field(default=DEFAULT_TOKEN_BUDGET, ge=32, le=8192)
    stem: bool = True
    remove_stopwords: bool = True


class EmbeddingConfig(BaseModel):
    model_config = _STRICT
    kind: EmbeddingKind = EmbeddingKind.LOCAL_BGE
    local_model: str = EMBEDDING_MODEL_LOCAL
    openrouter_model: str = EMBEDDING_MODEL_OPENROUTER
    batch_size: int = Field(default=32, ge=1, le=256)
    use_cache: bool = True
    allow_offline_fallback: bool = True  # deterministic HashingEmbedder fallback, flagged degraded


class IndexConfig(BaseModel):
    model_config = _STRICT
    kind: IndexKind = IndexKind.HNSW
    hnsw_m: int = Field(default=HNSW_M, ge=4, le=128)
    ef_construction: int = Field(default=HNSW_EF_CONSTRUCTION, ge=8, le=2000)
    ef_search: int = Field(default=HNSW_EF_SEARCH_DEFAULT, ge=1, le=2000)
    rrf_k: int = Field(default=RRF_K, ge=1, le=1000)
    fusion_depth: int = Field(default=50, ge=5, le=500)  # candidates pulled from each branch before RRF
    bm25_k1: float = 1.5
    bm25_b: float = 0.75


class VectorStoreConfig(BaseModel):
    model_config = _STRICT
    kind: VectorStoreKind = VectorStoreKind.FAISS_SQLITE
    collection: str = "hc_rag"


class PipelineConfig(BaseModel):
    """Complete user-selected configuration of all 6 stages."""

    model_config = _STRICT
    stage1: Stage1Config = Field(default_factory=Stage1Config)
    stage2: ChunkingConfig = Field(default_factory=ChunkingConfig)
    stage3: TokenizationConfig = Field(default_factory=TokenizationConfig)
    stage4: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    stage5: IndexConfig = Field(default_factory=IndexConfig)
    stage6: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    top_k: int = Field(default=5, ge=1, le=25)
    abstain_threshold: float = Field(default=MIN_SIMILARITY)

    @field_validator("abstain_threshold")
    @classmethod
    def _threshold_floor(cls, v: float) -> float:
        if v < MIN_SIMILARITY:
            raise ValueError(f"abstain_threshold may not be lowered below {MIN_SIMILARITY}")
        if v > 1.0:
            raise ValueError("abstain_threshold must be <= 1.0")
        return v

    def fingerprint(self) -> str:
        """Stable hash of everything that changes the *built* artifacts (not top_k / ef_search / threshold)."""
        d = self.model_dump(mode="json")
        d.pop("top_k", None)
        d.pop("abstain_threshold", None)
        d["stage5"].pop("ef_search", None)
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]

    def compat_warnings(self) -> list[str]:
        warns: list[str] = []
        if self.stage4.kind is EmbeddingKind.HYBRID_BM25_BGE and self.stage5.kind is not IndexKind.HYBRID_RRF:
            warns.append("Stage 4 'Hybrid BM25 + BGE' is selected but Stage 5 is not Hybrid RRF: the sparse branch is unused.")
        if self.stage5.kind is IndexKind.HYBRID_RRF and self.stage4.kind is not EmbeddingKind.HYBRID_BM25_BGE:
            warns.append("Stage 5 Hybrid RRF uses Stage 3 stemmed tokens for its BM25 branch even though Stage 4 is dense-only.")
        return warns


# ============================================================================== Agents
class TriageDecision(BaseModel):
    model_config = _STRICT
    route: TriageRoute
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    filters: MetadataFilter = Field(default_factory=MetadataFilter)
    missing_identifiers: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    rationale: str = ""  # short, MUST NOT echo PHI
    decided_by: Literal["llm", "deterministic_screen", "fallback_rules"] = "llm"


class LLMUsage(BaseModel):
    model_config = _STRICT
    model: str
    kind: Literal["chat", "embedding"] = "chat"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float | None = None
    latency_ms: float = 0.0


class Citation(BaseModel):
    model_config = _STRICT
    source_id: str
    chunk_id: str
    similarity: float
    title: str | None = None
    section_title: str | None = None


class ChatAnswer(BaseModel):
    model_config = _STRICT
    status: Literal["ok", "halted_no_api_key", "blocked", "clarification", "greeting", "abstained", "no_index", "error"]
    route: TriageRoute | None = None
    text: str
    disclaimer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    triage: TriageDecision | None = None
    phi_redaction: RedactionReport = Field(default_factory=RedactionReport)
    latency_ms: dict[str, float] = Field(default_factory=dict)
    usage: list[LLMUsage] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    react_iterations: int = 0
    error: str | None = None


# ============================================================================== Traces
class StageTrace(BaseModel):
    """One row of the Pipeline X-Ray: what a stage consumed/produced. JSON-serialisable, truncated."""

    model_config = _STRICT
    stage: int = Field(ge=1, le=6)
    name: str
    option: str
    duration_ms: float = 0.0
    summary: dict[str, Any] = Field(default_factory=dict)
    sample: dict[str, Any] = Field(default_factory=dict)  # small illustrative artifact (truncated text, ids, dims)
    warnings: list[str] = Field(default_factory=list)


class BuildReport(BaseModel):
    model_config = _STRICT
    config_fingerprint: str
    n_documents: int
    n_chunks: int
    traces: list[StageTrace]
    index_stats: IndexStats | None = None
    rebuild: RebuildReport | None = None
    degraded: list[str] = Field(default_factory=list)
    duration_ms: float = 0.0


# ============================================================================ Code review
class AuditCheck(BaseModel):
    model_config = _STRICT
    check_id: str
    category: Literal["static", "compliance", "synthetic_failure"]
    title: str
    status: Literal["pass", "fail", "warn", "skip"]
    severity: Literal["critical", "high", "medium", "low", "info"] = "info"
    evidence: str = ""  # file:line or observed behaviour — NEVER a secret/PHI value
    root_cause: str = ""
    remediation: str = ""
    skill_rule: str | None = None  # e.g. "healthcare-rag-architect: abstain < 0.40"


class AuditReport(BaseModel):
    model_config = _STRICT
    checks: list[AuditCheck]
    duration_ms: float = 0.0

    @property
    def passed(self) -> int:
        return sum(c.status == "pass" for c in self.checks)

    @property
    def failed(self) -> int:
        return sum(c.status == "fail" for c in self.checks)

    @property
    def warned(self) -> int:
        return sum(c.status == "warn" for c in self.checks)
