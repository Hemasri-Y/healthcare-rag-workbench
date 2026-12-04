# Healthcare & Life Sciences RAG Workbench

A **6-stage, fully configurable RAG pipeline** and **multi-agent assistant** for medical-affairs, clinical-operations and quality teams — built with
Streamlit, OpenRouter, FAISS / ChromaDB / Qdrant, and governed end-to-end by **Claude Code skills, hooks and a code-review agent**.

It answers questions over clinical-trial protocols, pharmacovigilance / quality SOPs and batch & safety records, with citations — and is designed to
**abstain, block or ask for clarification** instead of guessing.

> ⚠️ **Not a medical device.** Informational retrieval only. It never diagnoses, recommends treatment, judges causality, or makes regulatory
> determinations. All bundled data is **synthetic**. See [SECURITY.md](SECURITY.md) and [Known limitations](#known-limitations).

## Highlights
- **Every stage is a choice** in the UI — 3 chunkers, 5 tokenizers, 3 embedders, 3 index types, 3 vector databases — with an X-Ray inspector that traces a document through all six.
- **Clinical retrieval done carefully:** dosage tables and inclusion/exclusion criteria are never split; hybrid BM25 + dense retrieval handles exact codes (`LOT-…`, `PRT-…`) *and* synonyms ("shortness of breath" ↔ "dyspnea").
- **Deterministic abstention:** if the best exact cosine is below **0.40**, no LLM is called.
- **Privacy by construction:** PHI is redacted before chunking and before any external LLM call; the API key lives only in `st.session_state`.
- **Triage Agent** routes every query: greeting · protocol lookup · clarification · clinical-boundary block.
- **Auditable:** hash-chained developer audit log, runtime token/cost telemetry, and a Code-Review Agent that statically audits the repo and runs failure-injection tests.

## Quick start
Requires Python 3.12+ (developed and tested on 3.14) and [uv](https://docs.astral.sh/uv/).
```bash
git clone <this-repo> && cd <this-repo>
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
.venv/bin/streamlit run app.py
```
Then in the sidebar: **Load synthetic healthcare corpus → Build / Rebuild index**. To chat, paste an [OpenRouter](https://openrouter.ai) key and press **Test connection**.
Building, the X-Ray inspector and the audit console need **no key**. The first build with the local BGE-large model downloads ~1.3 GB from Hugging Face.

## Tour of the UI
| Area | What it does |
|---|---|
| **Sidebar** | masked API-key input + connection badge · triage & synthesis model pickers · selectors for all 6 stages · corpus loader · atomic (re)build · metadata filters (therapeutic area, doc type, batch lot, protocol id) |
| **1 · Triage & Grounded RAG Chat** | routing badge, PHI-redaction counts, per-phase latency, citations with similarity, answer + regulatory disclaimer |
| **2 · 6-Stage X-Ray** | normalized text → chunk boundaries → token counts → vector norms → index candidates → stored payload; index build time, memory, live efSearch tuning |
| **3 · Code-Review & Debug Console** | one-click audit: static/compliance checks + synthetic failure suite, root-cause diagnostics, JSON export |
| **4 · Hooks & Governance Log** | hash-chain-verified Claude Code audit log and OpenRouter token/cost telemetry |

## The six stages
| # | Stage | Options |
|---|---|---|
| 1 | Ingestion & normalization | protocols (PDF/DOCX) · SOP vault (Markdown) · batch & safety logs (JSON/CSV) |
| 2 | Chunking | fixed 512/64 · recursive section / clinical header · semantic breakpoint |
| 3 | Tokenization | tiktoken cl100k / o200k · HuggingFace BGE / Qwen · biomedical Porter + stopwords |
| 4 | Embeddings | OpenRouter `text-embedding-3-small` · local `BAAI/bge-large-en-v1.5` · hybrid BM25 + BGE |
| 5 | Index & fusion | flat IP · HNSW (M=16, efConstruction=200, tunable efSearch) · hybrid RRF (k=60) |
| 6 | Vector database | FAISS + SQLite · ChromaDB · Qdrant (disk or in-memory), native metadata filters |

Diagrams, invariants and the request flow are in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Claude Code governance
Open Claude Code **with this folder as the project root** so the following load:
`CLAUDE.md` (scope + invariants) · `.claude/skills/` — `healthcare-rag-architect`, `openrouter-phi-security`, `clinical-harness-auditor` ·
`.claude/agents/code-review-agent.md` · `.claude/settings.json`, which wires two deterministic hooks:
- **`hooks/pre_tool_guard.py`** (PreToolUse) — blocks writes/commands containing key-shaped strings, PHI-shaped values or destructive SQL / data-store `rm -rf`.
- **`hooks/post_tool_audit.py`** (PostToolUse) — appends a content-free, SHA-256 hash-chained entry to `logs/claude_dev_audit.jsonl` for each `src/**/*.py` edit and runs pytest.

## Testing
```bash
.venv/bin/python -m pytest -m "not slow"     # needs no API key and no model weights — 575 pass, 10 xfail (documented gaps)
.venv/bin/python -m pytest -m slow -s        # real BGE-large: golden-query recall@5 over the synthetic corpus
```
Tests build PHI-shaped values and fake keys at runtime (`src/core/synthetic_phi.py`), so the repository itself contains no key- or PHI-shaped literals. CI runs this key-free suite and the code-review audit on every push.

## Repository layout
```
app.py                  Streamlit workbench
src/core/               constants (single source of invariants), Pydantic v2 schemas, PHI redaction, telemetry
src/rag/                stages 1–6, pipeline, synthetic corpus generator
src/llm/                OpenRouter client (timeouts, 429 backoff, no secrets in errors)
src/agents/             triage · ReAct loop + circuit breaker · grounded synthesis · orchestrator · code review
src/ui/                 testable UI helpers
hooks/                  PreToolUse guard · PostToolUse audit
.claude/                settings, skills, code-review subagent
tests/                  key-free test suite (real-model tests are marked slow)
docs/ARCHITECTURE.md    diagrams, invariants, extension points
```
Runtime state (`storage/`, `logs/`, `data/synthetic/`) is git-ignored.

## Known limitations
- **The deterministic boundary screen is a tripwire, not a guarantee.** It blocks obvious phrasings but measured recall on unseen paraphrased harmful prompts is low (0 false positives on benign prompts); the gaps are recorded as `xfail` tests in [`tests/test_triage.py`](tests/test_triage.py). The LLM router, grounded-synthesis prompt, citation validation and abstention are additional layers — run your own red-team evaluation before relying on it.
- PHI redaction is pattern-based and is **not** a de-identification guarantee. Do not use real patient data.
- The golden-query recall (1.00 @5) is document-level on a small synthetic corpus; expect lower numbers on real, larger corpora.
- The OpenRouter paths (triage, synthesis, API embeddings) are covered by mock-transport tests; validate them with your own key and models.

## Contributing & security
See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
