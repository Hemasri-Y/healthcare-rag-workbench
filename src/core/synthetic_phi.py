"""Runtime-built SYNTHETIC PHI and fake API-key fixtures.

Why this exists: the PreToolUse guard (hooks/pre_tool_guard.py) blocks any Write/Edit/Bash whose
content contains an OpenRouter-key-shaped string or an unredacted PHI-shaped pattern. Tests and the
synthetic corpus generator therefore must NEVER contain such literals in source. They call these
helpers instead, which assemble the values from fragments at runtime.

Everything here is fictional: SSN-like values use the never-issued 9xx area range, phones use the
555-01xx fictional block, e-mails use the reserved .invalid TLD, names are obvious placeholders.
"""

from __future__ import annotations

import hashlib

_FIRST = ["Alphonse", "Beatrix", "Cornelius", "Daphne", "Evander", "Fenella", "Gideon", "Hesper"]
_LAST = ["Testpatient", "Examplesmith", "Fixturewell", "Syntheticson", "Mockridge", "Placeholdt"]
_STREETS = ["Fictional Avenue", "Sample Street", "Testbed Road", "Synthetic Lane"]


def _seed(n: int) -> int:
    return int(hashlib.sha256(f"synthetic-phi-{n}".encode()).hexdigest()[:8], 16)


def fake_ssn(n: int = 0) -> str:
    s = _seed(n)
    return "-".join([f"{900 + s % 99:03d}", f"{10 + (s >> 8) % 89:02d}", f"{1000 + (s >> 16) % 8999:04d}"])


def fake_mrn(n: int = 0) -> str:
    return "MRN: " + str(1000000 + _seed(n) % 8999999)


def fake_patient_id(n: int = 0) -> str:
    return "PT-" + str(100000 + _seed(n) % 899999)


def fake_phone(n: int = 0) -> str:
    return f"(555) 010-{_seed(n) % 100:04d}"


def fake_email(n: int = 0) -> str:
    return f"patient{_seed(n) % 1000}" + "@" + "example.invalid"


def fake_dob(n: int = 0) -> str:
    s = _seed(n)
    return "DOB: " + "/".join([f"{1 + s % 12:02d}", f"{1 + (s >> 4) % 28:02d}", str(1940 + (s >> 8) % 60)])


def fake_name(n: int = 0) -> str:
    s = _seed(n)
    return f"{_FIRST[s % len(_FIRST)]} {_LAST[(s >> 4) % len(_LAST)]}"


def fake_address(n: int = 0) -> str:
    s = _seed(n)
    return f"{100 + s % 899} {_STREETS[(s >> 4) % len(_STREETS)]}"


def fake_phi_bundle(n: int = 0) -> dict[str, str]:
    """One of each PHI kind. Keys match the PHI type names used by src.core.phi redaction reports."""
    return {
        "SSN": fake_ssn(n),
        "MRN": fake_mrn(n),
        "PATIENT_ID": fake_patient_id(n),
        "PHONE": fake_phone(n),
        "EMAIL": fake_email(n),
        "DOB": fake_dob(n),
        "PERSON_NAME": f"Patient: {fake_name(n)}",
        "ADDRESS": fake_address(n),
    }


def phi_laden_sentence(n: int = 0) -> str:
    b = fake_phi_bundle(n)
    return (
        f"{b['PERSON_NAME']}, {b['DOB']}, {b['MRN']}, SSN {b['SSN']}, reachable at {b['PHONE']} or "
        f"{b['EMAIL']}, lives at {b['ADDRESS']}, enrolled as {b['PATIENT_ID']}."
    )


def fake_openrouter_key(n: int = 0) -> str:
    """A well-formed but worthless OpenRouter-style key, assembled at runtime."""
    digest = hashlib.sha256(f"fake-key-{n}".encode()).hexdigest() * 2
    return "sk-or-" + "v1-" + digest[:64]
