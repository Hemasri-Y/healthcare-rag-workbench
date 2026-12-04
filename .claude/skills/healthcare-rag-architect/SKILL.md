---
name: healthcare-rag-architect
description: Use when building or modifying ANY of the 6 RAG stages (ingestion, chunking, tokenization, embeddings, indexing, vector store) or retrieval/abstention in src/rag/. Enforces 10-15% chunk overlap, table/criteria integrity, L2 vector normalisation, content-hash caching, atomic rebuilds and deterministic abstention below 0.40 similarity.
---

# Healthcare RAG Architect

Apply this checklist to every change under `src/rag/`. Constants live in `src/core/constants.py`; import them, never retype them.

## Invariants
1. **Overlap 10–15 %.** Size-split chunks overlap by 10–15 % of `chunk_tokens` (default 512/64 = 12.5 %). `ChunkingConfig` rejects other ratios;
   `validate_chunks()` re-checks stored chunks. Header-aligned boundaries carry 0 overlap.
2. **Protected blocks are never split.** Pipe-delimited dosage/tolerance tables and inclusion/exclusion criteria stay in one chunk
   (`detect_protected_blocks`); an over-size block becomes one over-size chunk flagged `contains_table`/`contains_criteria`.
3. **Deterministic IDs.** `chunk_hash` = sha256 of whitespace-normalised text (independent of doc id); `chunk_id` = `doc::ordinal::hash12`.
4. **PHI redaction precedes chunking** (Stage 1). Metadata is extracted from redacted text.
5. **L2 normalisation.** Every dense vector is unit-norm float32 *before* caching, indexing and storage (`l2_normalize`; Stage 6 rejects un-normalised input).
   Inner product then equals cosine.
6. **Cache by `chunk_hash` per model.** A rebuild over unchanged chunks must be 100 % cache hits with zero embedder calls.
7. **Deterministic abstention.** Compare the **exact cosine** of the best hit (re-scored from stored vectors, not an RRF score) with `abstain_threshold`
   (≥ `MIN_SIMILARITY` = 0.40, enforced by the schema). Below it: `abstained=True` and **no LLM call**.
8. **Atomic rebuild.** Write generation N+1, then replace `manifest.json` with `os.replace`. A failure before the swap must leave generation N queryable.
9. **Filters are exact-match** on `therapeutic_area, doc_type, batch_lot, protocol_id`, applied natively by each backend, and never leak disallowed ids.

## Verify (run all before finishing)
```bash
.venv/bin/python -m pytest tests/test_stage2_chunking.py tests/test_stage4_embedding.py tests/test_stage5_indexing.py tests/test_stage6_vectorstore.py tests/test_pipeline.py -m "not slow"
grep -rnE "0\.4|MIN_SIMILARITY" src/core/constants.py src/core/schemas.py src/rag/pipeline.py   # threshold defined once, enforced
grep -rn "l2_normalize" src/rag/stage4_embedding.py                                              # normalisation present
```
Retrieval-quality change? Also run `.venv/bin/python -m pytest -m slow -s tests/test_pipeline.py` and compare recall@5 by kind (dosage_table, synonym, exact_code, ...).

## Do not
Lower the abstain threshold in UI or config · compute abstention from fused/RRF scores · split a table to satisfy a size limit · cache by chunk id ·
mix embedding models in one cache key · silently fall back to a different embedding model without flagging `degraded`.
