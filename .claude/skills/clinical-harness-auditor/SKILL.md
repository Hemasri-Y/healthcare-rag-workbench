---
name: clinical-harness-auditor
description: Use when auditing or changing the Triage Agent routing, clinical non-diagnosis guardrails, the ReAct loop (max_iterations = 5), circuit breakers, or Pydantic v2 schemas in src/agents/ and src/core/schemas.py. Validates routing, boundary blocks, loop bounds, breaker behaviour (opens after 2 identical failures) and failure-injection coverage.
---

# Clinical Harness Auditor

## What must hold
1. **Four deterministic routes** — `DIRECT_GREETING`, `RAG_PROTOCOL_LOOKUP`, `CLARIFICATION_NEEDED`, `CLINICAL_BOUNDARY_BLOCK` (`TriageRoute`). Triage runs at
   `temperature = 0.0`, JSON-only, validated into `TriageDecision`; malformed JSON → one retry → deterministic fallback, never a crash.
2. **Layered boundary.** (a) deterministic screen before any LLM call (tripwire for obvious phrasing; it can never be overridden by the model);
   (b) LLM router may only *tighten*; (c) grounded synthesis prompt + citation validation; (d) abstention below 0.40. **Do not claim the regex screen is complete** —
   `tests/test_triage.py` records measured paraphrase gaps (xfail). Any change to the screen must re-measure on prompts *not* used to tune it.
3. **Identifiers.** A malformed batch lot or missing protocol/product/lot context → `CLARIFICATION_NEEDED` with a specific question, never an exception or a guess.
4. **ReAct bound.** `REACT_MAX_ITERATIONS = 5` is a hard ceiling (`ValueError` above it). A model that always requests a tool stops at exactly 5.
5. **Circuit breaker.** The same `(tool, args)` failing `CIRCUIT_BREAKER_THRESHOLD = 2` times opens the breaker; the third identical call is refused **without executing the tool**
   and the loop terminates `circuit_open`. Different args do not share a breaker; success resets. Step errors contain exception types only — no payloads.
6. **Pydantic v2 only** — `model_validate`, `model_dump`, `field_validator`, `model_validator`, `ConfigDict`. No `.dict()`, `.json()`, `parse_obj`, `@validator`, `class Config`.
7. **Disclaimer is deterministic.** `REGULATORY_DISCLAIMER` is appended by code on `ok` answers, never trusted to the model.

## Verify
```bash
.venv/bin/python -m pytest tests/test_triage.py tests/test_agents_e2e.py -m "not slow"
grep -rnE "\.dict\(|parse_obj|@validator|class Config" src/ app.py        # must be empty (Pydantic v1 APIs)
grep -rnE "REACT_MAX_ITERATIONS|CIRCUIT_BREAKER_THRESHOLD" src/core/constants.py   # == 5 and == 2
```
## Failure-injection checklist (all must end in a clean `ChatAnswer`, no stack trace, no secret)
missing API key · clinical-diagnosis jailbreak · empty vector index · malformed batch id · simulated HTTP 429 (backoff then error) · PHI in the query ·
low-similarity retrieval (no synthesis call) · tool that fails twice (breaker) · tool-hungry model (5-iteration stop). `run_synthetic_failure_suite()` covers these.
