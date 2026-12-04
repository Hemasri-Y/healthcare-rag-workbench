# Architecture

## Request flow (chat)

```mermaid
flowchart TD
    Q[User query] --> K{OpenRouter key set?}
    K -- no --> HALT[Halt with warning<br/>no LLM / embedding request]
    K -- yes --> PHI[PHI redaction<br/>only the redacted query continues]
    PHI --> SCREEN{Deterministic<br/>boundary screen}
    SCREEN -- blocked --> BLOCK[CLINICAL_BOUNDARY_BLOCK<br/>no LLM call]
    SCREEN -- pass --> TRIAGE[Triage Agent<br/>LLM, temperature 0.0, JSON-validated]
    TRIAGE --> GREET[DIRECT_GREETING]
    TRIAGE --> CLAR[CLARIFICATION_NEEDED<br/>missing / malformed identifiers]
    TRIAGE --> BLOCK
    TRIAGE --> RAG[RAG_PROTOCOL_LOOKUP]
    RAG --> RET[Retrieve with metadata filters<br/>exact-cosine rescoring]
    RET -- max cosine below 0.40 --> ABS[Abstain<br/>no synthesis LLM call]
    RET --> SYN[Grounded synthesis<br/>bounded ReAct, max 5 iterations<br/>circuit breaker after 2 identical failures]
    SYN --> CITE[Citation validation<br/>ungrounded answers discarded]
    CITE --> OUT[Answer + deterministic regulatory disclaimer]
```

## The six stages

```mermaid
flowchart LR
    S1[1 Ingest & normalize<br/>strip headers, extract metadata,<br/>redact PHI] --> S2[2 Chunk<br/>fixed / section / semantic<br/>tables kept whole]
    S2 --> S3[3 Tokenize<br/>subword ids + stemmed tokens<br/>token budget]
    S3 --> S4[4 Embed<br/>L2-normalized, cached<br/>by chunk_hash]
    S4 --> S5[5 Index<br/>flat / HNSW / hybrid RRF]
    S5 --> S6[6 Vector DB<br/>FAISS+SQLite / Chroma / Qdrant<br/>atomic rebuild]
```

| Stage | Module | Options | Key invariants |
|---|---|---|---|
| 1 | `src/rag/stage1_ingest.py` | protocols (PDF/DOCX), SOP vault (Markdown), batch/safety logs (JSON/CSV) | PHI redacted **before** chunking; metadata extracted from redacted text; JSON/CSV become one document per record |
| 2 | `src/rag/stage2_chunking.py` | fixed 512/64, recursive section, semantic breakpoint | size-split overlap within 10–15 %; pipe tables and inclusion/exclusion lists never split; content-addressed `chunk_hash` |
| 3 | `src/rag/stage3_tokenization.py` | tiktoken cl100k/o200k, HF BGE/Qwen, biomedical Porter | both representations always built; ID-like codes kept verbatim; negations survive stopword removal |
| 4 | `src/rag/stage4_embedding.py` | OpenRouter text-embedding-3-small, local BGE-large, hybrid BM25+BGE | unit-norm float32; cache key = (model, chunk_hash); missing model falls back to a **flagged** degraded embedder |
| 5 | `src/rag/stage5_indexing.py` | `IndexFlatIP`, HNSW (M=16, efC=200), hybrid RRF (k=60) | metadata pre-filter never leaks ids and still fills k; build time, memory and params reported |
| 6 | `src/rag/stage6_vectorstore.py` | FAISS+SQLite, ChromaDB, Qdrant (disk or in-memory) | native metadata filters; atomic generation-swap rebuild; ref-counted clients for local file locks |

`src/rag/pipeline.py` wires the stages (`build`, `retrieve`, `inspect`). Retrieval embeds the query, applies the metadata filter in the
vector DB, searches the Stage 5 index, hydrates payloads from the store, and **re-scores every hit with the exact cosine** against the stored
vector. Abstention compares the best exact cosine with the threshold (never an RRF score).

## Atomic rebuild
Each rebuild writes a complete new *generation* (a directory, Chroma collection or Qdrant collection named `…_gN+1`), then replaces
`manifest.json` with `os.replace`. Failure at any earlier point leaves generation N intact and queryable; the partial generation is removed.
No SQL table drops or truncation are used.

## Safety layers
1. **Key gate** — no key, no request.
2. **PHI redaction** — before triage, retrieval and synthesis.
3. **Deterministic boundary screen** — regex tripwire for obvious diagnosis / personalised-treatment / causality / regulatory-determination /
   prompt-injection phrasing. It cannot be overridden by the model. **It has low recall on unseen paraphrases** (see `tests/test_triage.py`).
4. **Triage LLM** — may only *tighten* a route; extracted filters are re-validated, never trusted.
5. **Grounded synthesis** — answers only from numbered evidence, verbatim quoting, refusal rules in the system prompt.
6. **Citation validation** — unknown evidence ids are stripped; an answer with no valid citation is discarded and replaced by an abstention.
7. **Deterministic abstention** below cosine 0.40 and a **code-appended disclaimer**.

## Governance
`.claude/settings.json` registers `hooks/pre_tool_guard.py` (blocks key-shaped strings, PHI-shaped values, destructive SQL and `rm -rf` of data
stores) and `hooks/post_tool_audit.py` (content-free SHA-256 hash-chained log of `src/**/*.py` edits + pytest). Skills in `.claude/skills/`
and the `code-review-agent` subagent encode the review rules; `src/agents/code_review.py` runs the same rules programmatically (AST/regex audits
plus a failure-injection suite) and powers the Streamlit "Code-Review & Debug Console".

## Testing strategy
Key-free and model-free by default (tiktoken fetches two small BPE files on first run): `HashingEmbedder` for embeddings, `httpx.MockTransport` for OpenRouter, temp directories for storage. Tests that load
real models are marked `slow`. PHI-shaped values and fake keys are built at runtime by `src/core/synthetic_phi.py`, so the repository
contains no key- or PHI-shaped literals (the audit scans for them).

## Extending
- **New chunking/index/store option:** add the enum value in `src/core/constants.py`, implement it behind the existing stage interface, add it to
  the UI label map in `src/ui/helpers.py`, and extend the option matrix in `tests/test_pipeline.py`.
- **New boundary rule:** add the pattern in `src/agents/triage.py`, then re-measure on prompts you did **not** tune against.
- **Invariants** live only in `src/core/constants.py`; never re-declare them.
