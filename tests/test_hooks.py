"""Hook tests. Every blockable string is assembled at runtime so this file itself passes the guard it tests."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from hooks import post_tool_audit as audit
from hooks import pre_tool_guard as guard
from src.core.synthetic_phi import fake_openrouter_key, fake_phi_bundle

ROOT = Path(__file__).resolve().parents[1]
PRE, POST = ROOT / "hooks" / "pre_tool_guard.py", ROOT / "hooks" / "post_tool_audit.py"
SQL = {"drop": "DR" + "OP TABLE patients;", "drop_db": "dr" + "op database prod", "trunc": "TRUNC" + "ATE TABLE audit", "delete_all": "DEL" + "ETE FROM visits;",
       "rm": "rm -r" + "f storage/", "rm2": "rm -r" + "f data/rag.sqlite"}


def _run(script, payload, env=None, raw=None):
    return subprocess.run([sys.executable, str(script)], input=raw if raw is not None else json.dumps(payload), capture_output=True, text=True,
                          env={**__import__("os").environ, **(env or {})}, timeout=60)


def _write(content, path="src/x.py"):
    return {"tool_name": "Write", "tool_input": {"file_path": path, "content": content}}


# ------------------------------------------------------------------ pre-tool guard
def test_blocks_openrouter_key_without_echoing_it():
    key = fake_openrouter_key(4)
    r = _run(PRE, _write(f'KEY = "{key}"'))
    assert r.returncode == 2 and "openrouter_api_key" in r.stderr and key not in r.stderr and key[:20] not in r.stderr


@pytest.mark.parametrize("kind", list(fake_phi_bundle(0)))
def test_blocks_every_phi_family(kind):
    value = fake_phi_bundle(7)[kind]
    r = _run(PRE, _write(f"note = '''{value}'''"))
    assert r.returncode == 2 and value not in r.stderr, kind


@pytest.mark.parametrize("name", list(SQL))
def test_blocks_destructive_sql_in_writes_and_bash(name):
    assert _run(PRE, _write(f"cur.execute('{SQL[name]}')")).returncode == 2
    assert _run(PRE, {"tool_name": "Bash", "tool_input": {"command": SQL[name]}}).returncode == 2


def test_edit_and_multiedit_are_scanned():
    key = fake_openrouter_key(5)
    assert _run(PRE, {"tool_name": "Edit", "tool_input": {"file_path": "a.py", "old_string": "x", "new_string": key}}).returncode == 2
    assert _run(PRE, {"tool_name": "MultiEdit", "tool_input": {"file_path": "a.py", "edits": [{"old_string": "a", "new_string": "ok"}, {"old_string": "b", "new_string": key}]}}).returncode == 2


@pytest.mark.parametrize("content", [
    "def f(x):\n    return x + 1\n", "# placeholder shown in docs: sk-or-v1-...", "DELETE FROM visits WHERE id = 3;", "Dose is 5 mg, pH 6.8-7.4, PRT-2031-301, LOT-B24017, SOP-PV-014.",
    "Effective 2026-01-15; version 3.2.1; call support", "git commit -m 'Co-Authored-By: Claude <noreply@anthropic.com>'",
])
def test_allows_benign_content(content):
    assert _run(PRE, _write(content)).returncode == 0


def test_unrelated_tools_and_garbage_input_fail_open():
    assert _run(PRE, {"tool_name": "Read", "tool_input": {"file_path": "x"}}).returncode == 0
    for raw in ["", "not json", "[1,2]", "{"]:
        assert _run(PRE, None, raw=raw).returncode == 0


def test_guard_and_repo_files_contain_no_blockable_literals():
    for path in [PRE, POST, Path(__file__), *ROOT.glob("src/**/*.py"), *ROOT.glob("tests/*.py"), ROOT / "CLAUDE.md", *ROOT.glob(".claude/**/*.md")]:
        if path.exists():
            hits = guard.scan_text(path.read_text(encoding="utf-8"))
            assert hits == [], f"{path.relative_to(ROOT)} would be blocked: {hits}"


# ------------------------------------------------------------------ audit chain
def test_chain_genesis_append_verify_and_tamper_detection(tmp_path):
    log = tmp_path / "a.jsonl"
    assert audit.verify_chain(log) == {"ok": True, "entries": 0, "first_bad_index": None}
    e0 = audit.append_audit_entry(log, "src/a.py", "Write", 10, ts="t0")
    audit.append_audit_entry(log, "src/b.py", "Edit", -2, ts="t1")
    audit.append_audit_entry(log, "src/c.py", "Write", 5, ts="t2")
    assert e0["prev_hash"] == "0" * 64 and audit.verify_chain(log) == {"ok": True, "entries": 3, "first_bad_index": None}
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    for field, new in [("file", "src/evil.py"), ("line_delta", 99), ("ts", "x"), ("tool", "Bash"), ("prev_hash", "f" * 64)]:
        bad = [dict(r) for r in rows]
        bad[1][field] = new
        log.write_text("\n".join(json.dumps(r) for r in bad) + "\n")
        assert audit.verify_chain(log)["first_bad_index"] == 1, field
    log.write_text("\n".join(json.dumps(r) for r in [rows[0], rows[2]]) + "\n")  # deletion
    assert not audit.verify_chain(log)["ok"]
    log.write_text("\n".join(json.dumps(r) for r in [rows[1], rows[0], rows[2]]) + "\n")  # reorder
    assert not audit.verify_chain(log)["ok"]


@pytest.fixture
def proj(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "notes.md").write_text("x")
    return tmp_path


def _post(proj, rel, tool="Write", env=None):
    return _run(POST, {"tool_name": tool, "tool_input": {"file_path": str(proj / rel)}}, env={"CLAUDE_PROJECT_DIR": str(proj), "CAPSTONE_AUDIT_SKIP_TESTS": "1", **(env or {})})


def test_audit_logs_src_python_only_with_line_deltas_and_no_content(proj):
    secret_body = "SECRET_BODY_MARKER = 1\n" * 4
    (proj / "src" / "m.py").write_text(secret_body)
    assert _post(proj, "src/m.py").returncode == 0
    (proj / "src" / "m.py").write_text(secret_body + "more = 2\n")
    _post(proj, "src/m.py", "Edit")
    log = proj / "logs" / "claude_dev_audit.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert [r["line_delta"] for r in rows] == [4, 1] and rows[0]["file"] == "src/m.py" and set(rows[0]) == {"ts", "file", "tool", "line_delta", "prev_hash", "hash"}
    assert "SECRET_BODY_MARKER" not in log.read_text() and audit.verify_chain(log)["ok"]


@pytest.mark.parametrize("rel", ["notes.md", "src/readme.txt", "tests/test_x.py"])
def test_non_src_or_non_python_is_noop(proj, rel):
    (proj / rel).parent.mkdir(exist_ok=True)
    (proj / rel).write_text("x = 1\n")
    assert _post(proj, rel).returncode == 0 and not (proj / "logs" / "claude_dev_audit.jsonl").exists()


def test_reentrancy_guard_and_bad_input(proj):
    (proj / "src" / "m.py").write_text("x = 1\n")
    assert _post(proj, "src/m.py", env={"CAPSTONE_AUDIT_ACTIVE": "1"}).returncode == 0 and not (proj / "logs").exists()
    assert _run(POST, None, raw="garbage").returncode == 0


def test_failing_pytest_exits_2_and_passing_exits_0(proj):
    (proj / "src" / "m.py").write_text("x = 1\n")
    (proj / "tests").mkdir()
    env = {"CAPSTONE_AUDIT_SKIP_TESTS": "0", "CLAUDE_PROJECT_DIR": str(proj)}
    (proj / "tests" / "test_a.py").write_text("def test_ok():\n    assert True\n")
    ok = _run(POST, {"tool_name": "Write", "tool_input": {"file_path": str(proj / "src/m.py")}}, env=env)
    assert ok.returncode == 0 and "pytest:" in ok.stderr
    (proj / "tests" / "test_a.py").write_text("def test_bad():\n    assert False\n")
    bad = _run(POST, {"tool_name": "Write", "tool_input": {"file_path": str(proj / "src/m.py")}}, env=env)
    assert bad.returncode == 2 and re.search(r"fail|error", bad.stderr, re.I)
