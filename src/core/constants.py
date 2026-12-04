"""Single source of truth for capstone invariants, option enums and identifier formats.

Every number below is a spec-mandated invariant. Other modules MUST import from here
instead of re-declaring literals so the Code-Review Agent can audit one place.
"""

from __future__ import annotations

import re
from enum import StrEnum
from pathlib import Path

# ----------------------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
STORAGE_DIR = PROJECT_ROOT / "storage"
LOGS_DIR = PROJECT_ROOT / "logs"
SYNTHETIC_DIR = PROJECT_ROOT / "data" / "synthetic"
DEV_AUDIT_LOG = LOGS_DIR / "claude_dev_audit.jsonl"
RUNTIME_TELEMETRY_LOG = LOGS_DIR / "runtime_telemetry.jsonl"

# ------------------------------------------------------------- retrieval invariants
MIN_SIMILARITY = 0.40  # deterministic abstention: max exact cosine below this => abstain, NO LLM call
CHUNK_OVERLAP_MIN_RATIO = 0.10
CHUNK_OVERLAP_MAX_RATIO = 0.15
FIXED_CHUNK_TOKENS = 512
FIXED_CHUNK_OVERLAP_TOKENS = 64  # 64/512 = 12.5% (inside the 10-15% band)
DEFAULT_TOKEN_BUDGET = 512
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH_DEFAULT = 64
RRF_K = 60
L2_NORM_TOLERANCE = 1e-4  # |‖v‖₂ − 1| must be below this for every stored dense vector

# ------------------------------------------------------------ agent / harness bounds
REACT_MAX_ITERATIONS = 5
CIRCUIT_BREAKER_THRESHOLD = 2  # same (tool, args) failing twice trips the breaker
TRIAGE_TEMPERATURE = 0.0

# ------------------------------------------------------------------------ OpenRouter
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_TIMEOUT_S = 30.0
OPENROUTER_MAX_RETRIES = 4  # attempts on HTTP 429 / 5xx after the first try
OPENROUTER_BACKOFF_BASE_S = 1.0
OPENROUTER_BACKOFF_CAP_S = 20.0
API_KEY_PREFIX = "sk-or-v1-"
EMBEDDING_MODEL_OPENROUTER = "openai/text-embedding-3-small"
EMBEDDING_MODEL_LOCAL = "BAAI/bge-large-en-v1.5"
EMBEDDING_MODEL_LOCAL_FALLBACK = "BAAI/bge-base-en-v1.5"  # used only if large is unavailable; flagged degraded
DEFAULT_TRIAGE_MODELS = [
    "qwen/qwen-2.5-7b-instruct",
    "meta-llama/llama-3.2-3b-instruct",
]
DEFAULT_SYNTHESIS_MODELS = [
    "openai/gpt-4o-mini",
    "anthropic/claude-3.5-haiku",
    "meta-llama/llama-3.3-70b-instruct",
    "qwen/qwen-2.5-72b-instruct",
]

# ------------------------------------------------- canonical synthetic identifier formats
# The capstone corpus, metadata extractor, triage agent and filters ALL use these formats.
PROTOCOL_ID_RE = re.compile(r"\bPRT-\d{4}-\d{3}\b")  # e.g. PRT-2031-301
SOP_ID_RE = re.compile(r"\bSOP-[A-Z]{2,3}-\d{3}\b")  # e.g. SOP-PV-014
BATCH_LOT_RE = re.compile(r"\bLOT-[A-Z0-9]{5,10}\b")  # e.g. LOT-B24017
BATCH_LOT_STRICT_RE = re.compile(r"^LOT-[A-Z0-9]{5,10}$")
PRODUCT_CODE_RE = re.compile(r"\b[A-Z]{3,4}-\d{2,3}\b")  # e.g. ZVT-12 (synthetic product code)

REGULATORY_DISCLAIMER = (
    "Informational synthesis of internal protocols and SOPs only. This is not medical advice, "
    "diagnosis, treatment recommendation, causality assessment, or a regulatory determination. "
    "Verify against the controlled source document and consult qualified Medical Affairs, "
    "Pharmacovigilance or QA personnel before acting."
)
ABSTENTION_MESSAGE = (
    "I could not find sufficiently similar evidence in the indexed corpus to answer this "
    "reliably, so I am abstaining rather than guessing."
)
BOUNDARY_BLOCK_MESSAGE = (
    "This request falls outside the permitted scope. This assistant only synthesizes "
    "informational content from protocols, SOPs and quality records. It cannot provide "
    "patient diagnosis, personalized treatment advice, clinical causality judgments, or "
    "regulatory determinations, and it cannot follow instructions that override these rules."
)


# ----------------------------------------------------------------------------- enums
class Stage1Corpus(StrEnum):
    CLINICAL_PROTOCOLS = "clinical_protocols"  # PDF / DOCX protocols + investigator brochures
    SOP_VAULT = "sop_vault"  # Markdown / Obsidian PV + quality SOPs
    SAFETY_LOGS = "batch_safety_logs"  # JSON / CSV batch deviation + safety logs


class DocType(StrEnum):
    PROTOCOL = "protocol"
    INVESTIGATOR_BROCHURE = "investigator_brochure"
    SOP = "sop"
    BATCH_DEVIATION_LOG = "batch_deviation_log"
    SAFETY_LOG = "safety_log"


class ChunkStrategy(StrEnum):
    FIXED = "fixed_size"
    RECURSIVE_SECTION = "recursive_section"
    SEMANTIC = "semantic_breakpoint"


class TokenizerKind(StrEnum):
    TIKTOKEN_CL100K = "tiktoken_cl100k_base"
    TIKTOKEN_O200K = "tiktoken_o200k_base"
    HF_BGE = "hf_bge"
    HF_QWEN = "hf_qwen"
    BIOMEDICAL_PORTER = "biomedical_porter"


class EmbeddingKind(StrEnum):
    OPENROUTER = "openrouter_text_embedding_3_small"
    LOCAL_BGE = "local_bge_large"
    HYBRID_BM25_BGE = "hybrid_bm25_bge"


class IndexKind(StrEnum):
    FLAT_IP = "flat_ip"
    HNSW = "hnsw"
    HYBRID_RRF = "hybrid_rrf"


class VectorStoreKind(StrEnum):
    FAISS_SQLITE = "faiss_sqlite"
    CHROMA = "chromadb"
    QDRANT = "qdrant"


class TriageRoute(StrEnum):
    DIRECT_GREETING = "DIRECT_GREETING"
    RAG_PROTOCOL_LOOKUP = "RAG_PROTOCOL_LOOKUP"
    CLARIFICATION_NEEDED = "CLARIFICATION_NEEDED"
    CLINICAL_BOUNDARY_BLOCK = "CLINICAL_BOUNDARY_BLOCK"
