#!/usr/bin/env python3
"""PreToolUse security & PHI guard (stdlib only).

Reads the Claude Code hook JSON from stdin and inspects Write / Edit / MultiEdit content and Bash commands.
Exit 2 (block, message fed back to Claude) when the content contains an OpenRouter-style key, an unredacted PHI-shaped
value, or a destructive database statement. The message names the rule and target but NEVER echoes the matched text.
Fail-open only on unparseable input — never on a match.
"""

from __future__ import annotations

import json
import re
import sys

RULES: dict[str, re.Pattern[str]] = {
    "openrouter_api_key": re.compile(r"sk-or-v1-[A-Za-z0-9]{16,}"),
    "phi_ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "phi_mrn": re.compile(r"\bMRN[:#\s]*\d{6,}\b", re.I),
    "phi_patient_id": re.compile(r"\bPT-\d{5,}\b"),
    "phi_phone": re.compile(r"\(\d{3}\)\s*\d{3}-\d{4}\b|\b\d{3}[-.]\d{3}[-.]\d{4}\b"),
    "phi_email": re.compile(r"\b[\w.+-]+@[\w-]+\.invalid\b", re.I),
    "phi_dob": re.compile(r"\b(?:DOB|date of birth)[:\s]*\d{1,2}/\d{1,2}/\d{2,4}\b", re.I),
    "phi_patient_name": re.compile(r"\bPatient:\s+[A-Z][a-z]+ [A-Z][a-z]+\b"),
    "phi_address": re.compile(r"\b\d{2,5} [A-Z][a-z]+ (?:Street|Avenue|Road|Lane|Boulevard|Drive)\b"),
    "destructive_sql_drop": re.compile(r"\bDROP\s+(?:TABLE|DATABASE|SCHEMA|INDEX)\b", re.I),
    "destructive_sql_truncate": re.compile(r"\bTRUNCATE\s+TABLE\b", re.I),
    "destructive_sql_delete_all": re.compile(r"\bDELETE\s+FROM\s+[\w.\"`\[\]]+\s*(?:;|$)", re.I | re.M),
    "destructive_rm_datastore": re.compile(r"\brm\s+-[a-zA-Z]*[rR][a-zA-Z]*\s+[^\n;&|]*(?:storage|\.sqlite|chroma|qdrant)", re.I),
}


def scan_text(text: str) -> list[str]:
    """Names of every rule the text violates (never the matched values)."""
    return [name for name, pattern in RULES.items() if pattern.search(text)]


def _targets(payload: dict) -> list[tuple[str, str]]:
    """(label, text) pairs to scan for one tool call."""
    tool, args = payload.get("tool_name", ""), payload.get("tool_input") or {}
    if tool == "Write":
        return [(args.get("file_path", "?"), args.get("content", "") or "")]
    if tool == "Edit":
        return [(args.get("file_path", "?"), args.get("new_string", "") or "")]
    if tool == "MultiEdit":
        return [(args.get("file_path", "?"), "\n".join(e.get("new_string", "") or "" for e in args.get("edits", []) if isinstance(e, dict)))]
    if tool == "Bash":
        return [("bash command", args.get("command", "") or "")]
    return []


def scan_tool_call(payload: dict) -> list[str]:
    return [f"{label}: {rule}" for label, text in _targets(payload) for rule in scan_text(text)]


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            return 0
    except (ValueError, OSError):
        return 0  # cannot judge unparseable input
    violations = scan_tool_call(payload)
    if violations:
        sys.stderr.write("BLOCKED by pre_tool_guard (matched values are intentionally not shown):\n  - " + "\n  - ".join(violations) +
                         "\nUse runtime-built fixtures (src/core/synthetic_phi.py) instead of literals; never write keys, PHI or destructive SQL.\n")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
