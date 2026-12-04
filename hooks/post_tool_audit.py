#!/usr/bin/env python3
"""PostToolUse audit & test-runner hook (stdlib only).

After a Write/Edit/MultiEdit of src/**/*.py: append a SHA-256 hash-chained entry to logs/claude_dev_audit.jsonl
(timestamp, file, tool, line delta — never content), then run pytest and exit 2 (feeding the summary back to Claude) on failure.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

GENESIS = "0" * 64
TEST_TIMEOUT_S = 300


def project_root() -> Path:
    return Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[1]).resolve()


def _digest(entry: dict) -> str:
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _last_hash(path: Path) -> str:
    if not path.exists():
        return GENESIS
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    try:
        return json.loads(lines[-1])["hash"] if lines else GENESIS
    except (ValueError, KeyError):
        return GENESIS


def append_audit_entry(log_path: Path, file: str, tool: str, line_delta: int, ts: str | None = None) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"ts": ts or datetime.now(UTC).isoformat(timespec="seconds"), "file": file, "tool": tool, "line_delta": line_delta,
             "prev_hash": _last_hash(log_path)}
    entry["hash"] = _digest(entry)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def verify_chain(path: Path | str) -> dict:
    """Recompute every hash and linkage. Detects edits, deletions and reordering."""
    path, prev, n = Path(path), GENESIS, 0
    if not path.exists():
        return {"ok": True, "entries": 0, "first_bad_index": None}
    for i, line in enumerate(ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()):
        try:
            e = json.loads(line)
            if e.get("prev_hash") != prev or e.get("hash") != _digest(e):
                return {"ok": False, "entries": i + 1, "first_bad_index": i}
            prev = e["hash"]
        except (ValueError, AttributeError):
            return {"ok": False, "entries": i + 1, "first_bad_index": i}
        n = i + 1
    return {"ok": True, "entries": n, "first_bad_index": None}


def _line_delta(root: Path, rel: str, current_lines: int) -> int:
    state = root / "logs" / ".line_counts.json"
    try:
        counts = json.loads(state.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        counts = {}
    delta = current_lines - int(counts.get(rel, 0))
    counts[rel] = current_lines
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps(counts, sort_keys=True), encoding="utf-8")
    return delta


def _run_pytest(root: Path) -> tuple[bool, str]:
    py = root / ".venv" / "bin" / "python"
    cmd = [str(py) if py.exists() else sys.executable, "-m", "pytest", "-x", "-q", "-m", "not slow", "-p", "no:cacheprovider"]
    try:
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=TEST_TIMEOUT_S, env={**os.environ, "CAPSTONE_AUDIT_ACTIVE": "1"})
    except subprocess.TimeoutExpired:
        return False, f"pytest timed out after {TEST_TIMEOUT_S}s"
    tail = [ln for ln in (proc.stdout + proc.stderr).strip().splitlines() if ln.strip()]
    return proc.returncode == 0, tail[-1] if tail else f"pytest exited {proc.returncode}"


def main() -> int:
    if os.environ.get("CAPSTONE_AUDIT_ACTIVE"):
        return 0  # re-entrancy guard: pytest -> hook -> pytest
    try:
        payload = json.load(sys.stdin)
    except (ValueError, OSError):
        return 0
    if not isinstance(payload, dict) or payload.get("tool_name") not in ("Write", "Edit", "MultiEdit"):
        return 0
    path = (payload.get("tool_input") or {}).get("file_path")
    root = project_root()
    try:
        rel = Path(path).resolve().relative_to(root).as_posix()
    except (TypeError, ValueError):
        return 0
    if not (rel.startswith("src/") and rel.endswith(".py")):
        return 0
    try:
        lines = len(Path(path).read_text(encoding="utf-8").splitlines())
    except OSError:
        return 0
    append_audit_entry(root / "logs" / "claude_dev_audit.jsonl", rel, payload["tool_name"], _line_delta(root, rel, lines))
    if os.environ.get("CAPSTONE_AUDIT_SKIP_TESTS") == "1":
        return 0
    ok, summary = _run_pytest(root)
    sys.stderr.write(f"post_tool_audit: {rel} audited; pytest: {summary}\n")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
