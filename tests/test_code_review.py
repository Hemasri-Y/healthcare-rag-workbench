import json
from pathlib import Path

import pytest

from src.agents.code_review import run_full_audit, run_static_audit, run_synthetic_failure_suite
from src.core.synthetic_phi import fake_openrouter_key, fake_phi_bundle

ROOT = Path(__file__).resolve().parents[1]


def _by_id(checks):
    return {c.check_id: c for c in checks}


def test_synthetic_failure_suite_all_pass_against_real_components():
    res = run_synthetic_failure_suite()
    assert {c.check_id for c in res} == {f"F0{i}" for i in range(1, 10)}
    assert [c.check_id for c in res if c.status != "pass"] == []
    assert all(c.category == "synthetic_failure" and c.skill_rule for c in res)


def test_real_repo_passes_every_check():
    report = run_full_audit()
    failing = [(c.check_id, c.evidence[:100]) for c in report.checks if c.status != "pass"]
    assert failing == [] and report.passed == len(report.checks) >= 24


def test_audit_is_deterministic_and_report_has_no_secrets():
    a, b = run_full_audit(), run_full_audit()
    assert [(c.check_id, c.status) for c in a.checks] == [(c.check_id, c.status) for c in b.checks]
    blob = a.model_dump_json()
    assert fake_openrouter_key(99) not in blob and all(v.split(": ")[-1] not in blob for v in fake_phi_bundle(1).values())


@pytest.fixture
def broken(tmp_path):
    """A deliberately bad project: every static check below must be able to FAIL."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src/bad.py").write_text(
        "import sqlite3, httpx\n"
        "def f(query):\n"
        "    con = sqlite3.connect('x.db')\n"
        "    con.execute('select 1')\n"
        "    print(query)\n"
        "    return httpx.get('http://example.com')\n"
        "class M:\n"
        "    def go(self):\n"
        "        return self.dict()\n")
    (tmp_path / "src/leak.py").write_text(f'KEY = "{fake_openrouter_key(3)}"\nSSN = "{fake_phi_bundle(2)["SSN"]}"\n')
    (tmp_path / "app.py").write_text("import streamlit as st\nkey = st.text_input('OpenRouter API key')\n")
    return tmp_path


def test_static_checks_can_fail_on_a_broken_project(broken):
    res = _by_id(run_static_audit(broken))
    for cid in ("S01", "S02", "S03", "S05", "S06", "S08", "C01", "C07"):
        assert res[cid].status == "fail", cid
    assert "leak.py" in res["S01"].evidence and fake_openrouter_key(3) not in json.dumps([c.model_dump() for c in res.values()])
    assert fake_phi_bundle(2)["SSN"] not in json.dumps([c.model_dump() for c in res.values()])


def test_masked_key_input_and_closed_connection_pass_on_a_good_project(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/ok.py").write_text("import sqlite3, httpx\nfrom contextlib import closing\ndef f():\n    with closing(sqlite3.connect('x')) as c:\n        c.execute('select 1')\n"
                                       "    return httpx.get('http://e', timeout=5)\n")
    (tmp_path / "app.py").write_text("import streamlit as st\nkey = st.text_input('OpenRouter API key', type='password')\n")
    res = _by_id(run_static_audit(tmp_path))
    assert all(res[c].status == "pass" for c in ("S01", "S02", "S03", "S05", "S06", "S07", "S08"))


def test_settings_wiring_check_requires_both_hooks_with_right_matchers(tmp_path):
    for d in ("hooks", ".claude"):
        (tmp_path / d).mkdir()
    (tmp_path / "hooks/pre_tool_guard.py").write_text("x=1")
    (tmp_path / "hooks/post_tool_audit.py").write_text("x=1")
    good = {"hooks": {"PreToolUse": [{"matcher": "Write|Edit|MultiEdit|Bash", "hooks": [{"type": "command", "command": "python3 hooks/pre_tool_guard.py"}]}],
                      "PostToolUse": [{"matcher": "Write|Edit|MultiEdit", "hooks": [{"type": "command", "command": "python3 hooks/post_tool_audit.py"}]}]}}
    (tmp_path / ".claude/settings.json").write_text(json.dumps(good))
    assert _by_id(run_static_audit(tmp_path))["C07"].status == "pass"
    good["hooks"]["PreToolUse"][0]["matcher"] = "Read"
    (tmp_path / ".claude/settings.json").write_text(json.dumps(good))
    assert _by_id(run_static_audit(tmp_path))["C07"].status == "fail"


def test_drifted_constant_is_detected(tmp_path):
    (tmp_path / "src/core").mkdir(parents=True)
    (tmp_path / "src/core/constants.py").write_text("MIN_SIMILARITY = 0.2\nREACT_MAX_ITERATIONS = 9\n")
    c = _by_id(run_static_audit(tmp_path))["C01"]
    assert c.status == "fail" and "MIN_SIMILARITY" in c.evidence and "REACT_MAX_ITERATIONS" in c.evidence
