# Contributing

## Setup
```bash
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
.venv/bin/python -m pytest -m "not slow"      # no API key or model weights needed (tiktoken fetches two small BPE files on first run)
```

## Ground rules
- **Invariants live in `src/core/constants.py`** (0.40 abstention, 10–15 % overlap, RRF k=60, HNSW 16/200, ReAct 5, breaker 2). Import them; never retype them.
- **No keys or PHI-shaped values in any file.** Build fixtures at runtime with `src/core/synthetic_phi.py`. The Claude Code PreToolUse hook and the
  code-review audit both enforce this.
- **No SQL table drops, truncation or unconditional deletes.** Rebuilds use generation swaps.
- Pydantic **v2** APIs only. Every HTTP call has a timeout. Close connections deterministically. No `print()` in library code.
- Changes to the boundary screen must be **re-measured on prompts you did not tune against**; do not describe the screen as complete.
- Add tests with the change (key-free by default; mark real-model tests `@pytest.mark.slow`).

## Before opening a PR
```bash
.venv/bin/python -m pytest -m "not slow"
.venv/bin/python -c "from src.agents.code_review import run_full_audit; r = run_full_audit(); print(r.passed, 'passed', r.failed, 'failed')"
```
Both must be clean. If you use Claude Code, open it with this folder as the project root so the skills and hooks in `.claude/` load.
