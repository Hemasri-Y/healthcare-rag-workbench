---
name: openrouter-phi-security
description: Use when building or changing Streamlit UI components or the OpenRouter client wrapper, or anything that touches the API key, logging, telemetry, caching or PHI. Verifies st.session_state key isolation (type="password"), zero secrets/PHI on disk, in logs or in git, PHI redaction before external LLM calls, explicit timeouts, and exponential backoff on HTTP 429.
---

# OpenRouter & PHI Security

## Rules
1. **Key isolation.** The OpenRouter key is entered with `st.text_input(type="password")` and stored only in `st.session_state`. Never `os.environ`,
   files, `st.cache_*`, query params, logs, exceptions, `repr`, or telemetry. A "Clear key" action wipes it; with no key, **no LLM or embedding HTTP call is made**
   (`ApiKeyMissingError` is raised before any request) and the UI shows a clear warning.
2. **Zero PHI/secrets at rest.** Logs, telemetry (`logs/runtime_telemetry.jsonl`) and the dev audit chain hold ids, counts, durations, costs — never prompts, completions,
   chunk text, queries or keys. Chat history stores only the **redacted** query.
3. **Redact before egress.** `redact_phi()` runs on every query before triage, retrieval and synthesis. Only the redacted query leaves the process.
4. **Network hygiene.** Every HTTP call has an explicit timeout; HTTP 429/5xx use exponential backoff (cap + Retry-After); 401/403 are not retried; error
   messages carry status codes only.
5. **Connections.** SQLite/Chroma/Qdrant handles are closed deterministically (`closing`, `try/finally`, `close()`).
6. **Fixtures.** Tests build PHI-shaped values and fake keys at runtime (`src/core/synthetic_phi.py`); the PreToolUse hook blocks literal ones.
7. `.gitignore` must keep `.env*`, `storage/`, `logs/*`, `data/synthetic/`, and databases out of git.

## Verify
```bash
.venv/bin/python -m pytest tests/test_openrouter_client.py tests/test_hooks.py tests/test_agents_e2e.py -m "not slow"
grep -rn "type=\"password\"" app.py src/ui 2>/dev/null                    # key widget masked
grep -rnE "os\.environ|getenv" app.py src/ | grep -vi "CLAUDE_PROJECT_DIR"  # key must not travel via env
grep -rnE "timeout" src/llm/openrouter_client.py                           # explicit timeouts present
git status --short --ignored | grep -E "logs/|storage/|\.env"              # all ignored
```
Then run the Code-Review Agent audit (Streamlit tab 3 or `src.agents.code_review.run_full_audit()`): the secrets/PHI scan and key-handling checks must pass.
