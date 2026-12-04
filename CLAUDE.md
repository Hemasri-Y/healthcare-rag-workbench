# Healthcare & Life Sciences 6-Stage RAG + Multi-Agent Capstone

Streamlit workbench (`streamlit run app.py`) over a configurable 6-stage RAG pipeline, with a Triage Agent, a grounded
synthesizer and a Code-Review Agent. LLM access is via OpenRouter, using a key the user types into the sidebar.

## HARD SCOPE BOUNDARY — non-diagnostic, informational only
This system synthesises **internal protocols, SOPs and batch/safety records**. It must **never**:
- diagnose a patient or interpret an individual's symptoms/labs/images,
- recommend, personalise or adjust treatment or dosing for a person,
- judge clinical causality of an event, or
- make an autonomous regulatory determination (batch release, reportability, approval).

Such requests are routed to `CLINICAL_BOUNDARY_BLOCK`. When adding prompts, tools or UI text, keep this boundary: answer only from
retrieved evidence, quote dosages/tolerances verbatim, cite sources, abstain when evidence is weak. The deterministic regex screen in
`src/agents/triage.py` is a **tripwire for obvious phrasings only** (measured: it misses most unseen paraphrases — see `tests/test_triage.py`);
the LLM router, the grounded-synthesis prompt and citation validation are the other layers. Never describe the regex screen as complete.

## Layout
`src/core/` constants, schemas (Pydantic v2), PHI redaction, telemetry · `src/rag/` stages 1–6 + `pipeline.py` + synthetic `corpus.py` ·
`src/llm/` OpenRouter client · `src/agents/` triage, react_loop, synthesis, orchestrator, code_review · `hooks/` lifecycle hooks ·
`.claude/skills/` project skills · `.claude/agents/` code-review subagent · `tests/` · `docs/ARCHITECTURE.md` architecture & invariants · `app.py` UI.

## Commands
```bash
uv venv --python 3.14 .venv && uv pip install --python .venv/bin/python -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
.venv/bin/python -m pytest -m "not slow"          # key-free suite (pytest addopts already include -q)
.venv/bin/python -m pytest -m slow -s             # real BGE-large golden-query recall (needs cached model)
.venv/bin/streamlit run app.py
```

## Invariants (single source: `src/core/constants.py` — never re-declare these literals)
| Invariant | Value |
|---|---|
| Abstain when max exact cosine < | **0.40** (no LLM call; UI cannot lower it) |
| Chunk overlap of size-split chunks | **10–15 %** of `chunk_tokens` (512/64 = 12.5 %) |
| Dense vectors | **L2-normalised** float32, cached by `chunk_hash` |
| Hybrid fusion | RRF **k = 60** over BM25 + HNSW; HNSW **M = 16, efConstruction = 200** |
| ReAct loop | **max_iterations = 5**; same (tool, args) failing **2×** opens the circuit breaker |
| Tables / criteria / tolerances | never split across chunks |

## Security rules
- The OpenRouter key lives **only** in `st.session_state` (password input). Never `os.environ`, disk, logs, cache or git.
- Redact PHI **before** chunking and **before** any external LLM call. Logs/telemetry hold ids, counts, durations — never prompts, text or keys.
- Every HTTP call has a timeout; HTTP 429/5xx use exponential backoff; connections are closed deterministically.
- **Fixtures:** tests and the synthetic corpus build PHI-shaped values and fake keys at runtime via `src/core/synthetic_phi.py`.
  Do not paste key- or PHI-shaped literals into any file — the PreToolUse hook blocks them.
- Atomic index rebuild is a generation swap (`manifest.json` replaced with `os.replace`); no SQL table drops or truncation.

## Skills — invoke by situation
- `healthcare-rag-architect`: building/modifying any of the 6 stages or retrieval.
- `openrouter-phi-security`: building UI components or OpenRouter wrappers; anything touching keys, logs or PHI.
- `clinical-harness-auditor`: auditing triage routing, guardrails, ReAct bounds, circuit breaker, Pydantic schemas.

## Hooks (`.claude/settings.json`)
- `hooks/pre_tool_guard.py` (PreToolUse: Write/Edit/MultiEdit/Bash) — blocks key-shaped strings, PHI-shaped values, destructive SQL/`rm -rf` of data stores.
- `hooks/post_tool_audit.py` (PostToolUse: Write/Edit/MultiEdit) — for `src/**/*.py`: appends a SHA-256 hash-chained, content-free entry to
  `logs/claude_dev_audit.jsonl` and runs pytest (exit 2 on failure). Verify the chain with `hooks.post_tool_audit.verify_chain`.

## Review
Use the `code-review-agent` subagent (or the Streamlit "Code-Review & Debug Console") before declaring work done.
