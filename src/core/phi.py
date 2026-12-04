"""PHI detection and redaction shared by Stage 1, the orchestrator and the guard-hook tests.

Public surface (contract section 2.1): ``PHI_TYPES``, ``PHI_PATTERNS``, ``redact_phi``, ``contains_phi``;
plus ``redact_phi_wrapped`` for text whose lines were soft-wrapped by a layout engine (PDF extraction, hard
wrapped Markdown).

Invariants
----------
* Every detected span is replaced by ``[REDACTED_<TYPE>]``; the :class:`RedactionReport` holds counts per
  type and never the redacted values.
* Detection is span based: all patterns run against the *original* text, overlapping spans are resolved
  leftmost-first then longest-first then by ``PHI_TYPES`` order, so a longer or more specific match always
  beats a shorter one that starts at the same place and no replacement can alter another pattern's input.
* Idempotent: placeholders contain no digits and no capitalised name tokens, so a second pass finds nothing.
* ``redact_phi`` preserves line structure: no pattern can match across a line break, so the output has the
  same number of newlines as the input. ``redact_phi_wrapped`` detects on a newline-for-space copy of the
  text (same length, so spans map back exactly) and therefore also finds values split by a soft wrap; a
  span that crosses a line break is replaced by its placeholder and the break disappears with it.
* Identifiers that are *not* PHI (protocol ids, SOP ids, batch lots, product codes, ISO effective dates,
  dosages and tolerances) are never matched: every date pattern is anchored to a birth-date label, phone
  and street patterns require their characteristic shape, and the name patterns require a patient label.
* Label-anchored families (MRN, DOB, person names, labelled ids and phones) keep their label inside the
  match, so the label is replaced together with the value.
* A full name found behind a patient label is also redacted wherever else it occurs in the same text.
"""

from __future__ import annotations

import re

from src.core.schemas import RedactionReport

PHI_TYPES: tuple[str, ...] = (
    "SSN",
    "MRN",
    "PATIENT_ID",
    "PHONE",
    "EMAIL",
    "DOB",
    "PERSON_NAME",
    "ADDRESS",
)

# A label must not be the tail of a longer word ("outpatient", "classn"); "_" is allowed before it so that
# structured keys such as "patient_dob" are recognised.
_LABEL_START = r"(?<![A-Za-z])"
# Separator between a label and its value; horizontal whitespace only so a match never spans lines.
# "|" lets key/value tables ("| MRN | 1234567 |") be recognised as well.
_SEP = r"[ \t]*(?:[:=#|][ \t]*)?"
_STRICT_SEP = r"[ \t]*[:=#|][ \t]*"

# ---------------------------------------------------------------------------------------------- SSN
_SSN = (
    _LABEL_START
    + r"(?i:SSN|social[ \t]+security(?:[ \t]+(?:number|no\.?|#))?)"
    + _SEP
    + r"\d{3}[ -]?\d{2}[ -]?\d{4}(?!\d)"
    + r"|(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"
)

# ---------------------------------------------------------------------------------------------- MRN
_MRN = (
    _LABEL_START
    + r"(?i:MRN|medical[ \t]+record(?:[ \t]+(?:number|no\.?|#))?)"
    + _SEP
    + r"(?:[A-Za-z]{1,3}-?)?\d{6,12}(?!\w)"
)

# ----------------------------------------------------------------------------------------- PATIENT_ID
_PATIENT_ID = (
    r"(?<![A-Za-z0-9])PT-\d{5,8}(?!\w)"
    + r"|"
    + _LABEL_START
    + r"(?i:patient[ _]+(?:id|identifier|number|no\.?))"
    + _STRICT_SEP
    + r"(?i:PT-)?(?=[A-Za-z0-9-]*\d)[A-Za-z0-9-]{4,16}(?!\w)"
)

# ---------------------------------------------------------------------------------------------- PHONE
# Unlabelled forms need parentheses or an explicit separator layout so that dose lists and counts are not
# mistaken for numbers; the dash/dot layout additionally refuses to be followed by a measurement unit.
_PHONE = (
    r"(?:\+?1[ .-]?)?\(\d{3}\)[ .-]?\d{3}[ .-]?\d{4}(?!\d)"
    + r"|(?<![\w.-])(?:\+?1[ .-])?\d{3}[.-]\d{3}[.-]\d{4}"
    + r"(?![\w-]|\.\d|[ \t]?(?:%|(?:mcg|[mµkunp]?g|mL|L|IU|U|mmol|mEq)\b))"
    + r"|(?<![\w-])\+\d{1,3}[ .-]\d{2,4}[ .-]\d{3,4}[ .-]\d{3,4}(?!\d)"
    + r"|"
    + _LABEL_START
    + r"(?i:phone|tel|telephone|mobile|fax)(?:[ \t]*(?i:no\.?|number|#))?"
    + _SEP
    + r"(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})?[ .-]?\d{3}[ .-]?\d{4}(?!\d)"
)

# ---------------------------------------------------------------------------------------------- EMAIL
_EMAIL = r"(?<![\w.%+-])[\w.%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?![\w-])"

# ------------------------------------------------------------------------------------------------ DOB
_MONTH = (
    r"(?i:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
    r"|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_DATE_VALUE = (
    r"(?:\d{1,2}[/.-]\d{1,2}[/.-](?:\d{4}|\d{2})"
    r"|\d{4}[/.-]\d{1,2}[/.-]\d{1,2}"
    r"|" + _MONTH + r"\.?[ \t]+\d{1,2}(?:st|nd|rd|th)?,?[ \t]+\d{4}"
    r"|\d{1,2}(?:st|nd|rd|th)?[ \t]+" + _MONTH + r"\.?,?[ \t]+\d{4})"
)
_DOB = (
    _LABEL_START
    + r"(?i:DOB|D\.O\.B\.?|date[ _]+of[ _]+birth|birth[ _]?date|birthday)"
    + r"[ \t]*(?:[:=|][ \t]*)?"
    + _DATE_VALUE
    + r"(?!\d)"
)

# ----------------------------------------------------------------------------------------- PERSON_NAME
# Words that routinely follow "Patient:" in clinical documents without being a name. Matched whole-word and
# case-insensitively, so a heading such as "Patient: population characteristics" or "Patient: NOT EVALUABLE" stays untouched.
_NON_NAME_WORDS = (
    "population|characteristics|information|identification|identifier|disposition|narrative|safety|eligibility"
    "|outcome|outcomes|status|number|profile|demographics|data|registry|counselling|counseling|consent|informed"
    "|case|cases|subject|subjects|visit|treatment|therapy|not|none|unknown|unspecified|withheld|anonymous"
    "|anonymised|anonymized|redacted|pending|deceased|female|male|adult|child|children|elderly|with|without"
    "|has|had|was|were|reports|reported|presents|presented|dob|mrn|ssn|id|age|sex|gender|group|arm|cohort"
    "|record|records|file|chart|history|care|education|monitoring|name|medication|dose|dosing|weight|height"
    "|experience|experienced|diagnosis|description|details|summary|enrolled|enrollment|screening"
    "|the|and|or|of|in|on|at|to|for|from|who|that|this|these|those|no|yes|na|tbd|tba"
)
_NAME_TOKEN = (
    r"(?!(?i:" + _NON_NAME_WORDS + r")(?![A-Za-z]))[A-Z][A-Za-z]+(?:['’-][A-Z][A-Za-z]+)*"
)
_FULL_NAME = (
    _NAME_TOKEN + r"(?:[ \t]+[A-Z]\.)?[ \t]+" + _NAME_TOKEN + r"(?:[ \t]+" + _NAME_TOKEN + r")?"
)
_LAST_FIRST = _NAME_TOKEN + r",[ \t]*" + _NAME_TOKEN
_PERSON_NAME = (
    _LABEL_START
    + r"(?:"
    # weak label: a bare "Patient:" must be followed by at least two name tokens (or "Last, First")
    + r"(?i:patient|pt\.?)[ \t]*[:=][ \t]*(?:"
    + _FULL_NAME
    + r"|"
    + _LAST_FIRST
    + r")"
    # strong label: an explicit name field (also a table cell) may hold a single token
    + r"|(?i:(?:patient|subject|participant)[ _]+name|name[ _]+of[ _]+(?:the[ _]+)?patient)[ \t]*[:=|][ \t]*(?:"
    + _FULL_NAME
    + r"|"
    + _LAST_FIRST
    + r"|"
    + _NAME_TOKEN
    + r")"
    # honorific followed by one to three name tokens
    + r"|(?:Mr|Mrs|Ms)\.[ \t]*"
    + _NAME_TOKEN
    + r"(?:[ \t]+"
    + _NAME_TOKEN
    + r"){0,2}"
    + r")"
)

# ------------------------------------------------------------------------------------------------ ADDRESS
# Full suffix words are case-insensitive; abbreviations must be Capitalised ("Ct", not the imaging "CT").
# "Trail" is deliberately absent ("21 CFR Part 11 Audit Trail"), and at least one capitalised street-name
# word must separate the house number from the suffix ("14 Dr." in running text is not an address).
_STREET_SUFFIX = (
    r"(?:(?i:Street|Avenue|Road|Boulevard|Lane|Drive|Court|Place|Terrace|Highway|Parkway|Circle|Way)\b"
    r"|(?:St|Ave|Rd|Blvd|Ln|Dr|Ct|Pl|Ter|Hwy|Pkwy|Cir)\b\.?)"
)
_ADDRESS = (
    r"(?<![\w.-])\d{1,6}[ \t]+(?:(?:N|S|E|W|NE|NW|SE|SW)\.?[ \t]+)?"
    + r"(?:[A-Z][A-Za-z'’-]*[ \t]+){1,3}"
    + _STREET_SUFFIX
    + r"(?:,?[ \t]+(?i:Apt|Apartment|Suite|Ste|Unit|Floor|Fl)\.?[ \t]*(?:#[ \t]*)?[A-Za-z0-9-]+)?"
    + r"(?:,[ \t]*[A-Z][A-Za-z.'’ \t-]{1,30},[ \t]*[A-Z]{2}[ \t]+\d{5}(?:-\d{4})?)?"
    + r"|(?<![A-Za-z])(?i:P\.?[ \t]?O\.?[ \t]*Box)[ \t]+\d{1,8}"
)

_SOURCES: dict[str, str] = {
    "SSN": _SSN,
    "MRN": _MRN,
    "PATIENT_ID": _PATIENT_ID,
    "PHONE": _PHONE,
    "EMAIL": _EMAIL,
    "DOB": _DOB,
    "PERSON_NAME": _PERSON_NAME,
    "ADDRESS": _ADDRESS,
}

PHI_PATTERNS: dict[str, re.Pattern[str]] = {name: re.compile(_SOURCES[name]) for name in PHI_TYPES}

_PRIORITY: dict[str, int] = {name: rank for rank, name in enumerate(PHI_TYPES)}
_PERSON_PREFIX = re.compile(r"^(?:[^:=|]*[:=|]|(?:Mr|Mrs|Ms)\.)[ \t]*")


def _placeholder(phi_type: str) -> str:
    return f"[REDACTED_{phi_type}]"


def _propagation_pattern(match_text: str) -> re.Pattern[str] | None:
    """Pattern finding further occurrences of a multi-token name captured behind a patient label."""
    name = _PERSON_PREFIX.sub("", match_text, count=1).strip()
    tokens = name.split()
    if len(tokens) < 2 or "," in name:
        return None
    joined = r"[ \t]+".join(re.escape(token) for token in tokens)
    return re.compile(r"(?<![A-Za-z])" + joined + r"(?![A-Za-z])")


def _find_spans(text: str) -> list[tuple[int, int, str]]:
    """Return non-overlapping ``(start, end, type)`` spans in text order."""
    candidates: list[tuple[int, int, str]] = []
    propagated: dict[str, re.Pattern[str]] = {}
    for phi_type in PHI_TYPES:
        for match in PHI_PATTERNS[phi_type].finditer(text):
            candidates.append((match.start(), match.end(), phi_type))
            if phi_type == "PERSON_NAME":
                pattern = _propagation_pattern(match.group(0))
                if pattern is not None:
                    propagated[pattern.pattern] = pattern
    for key in sorted(propagated):
        candidates.extend((m.start(), m.end(), "PERSON_NAME") for m in propagated[key].finditer(text))
    candidates.sort(key=lambda s: (s[0], -(s[1] - s[0]), _PRIORITY[s[2]]))
    resolved: list[tuple[int, int, str]] = []
    cursor = 0
    for start, end, phi_type in candidates:
        if start >= cursor:
            resolved.append((start, end, phi_type))
            cursor = end
    return resolved


def _replace_spans(text: str, spans: list[tuple[int, int, str]]) -> tuple[str, RedactionReport]:
    if not spans:
        return text, RedactionReport()
    parts: list[str] = []
    counts: dict[str, int] = {}
    cursor = 0
    for start, end, phi_type in spans:
        parts.append(text[cursor:start])
        parts.append(_placeholder(phi_type))
        counts[phi_type] = counts.get(phi_type, 0) + 1
        cursor = end
    parts.append(text[cursor:])
    ordered = {name: counts[name] for name in PHI_TYPES if name in counts}
    return "".join(parts), RedactionReport(counts=ordered)


def redact_phi(text: str) -> tuple[str, RedactionReport]:
    """Replace every PHI span with ``[REDACTED_<TYPE>]`` and report per-type counts (never the values)."""
    return _replace_spans(text, _find_spans(text))


_UNWRAP = str.maketrans({"\n": " ", "\r": " "})


def redact_phi_wrapped(text: str) -> tuple[str, RedactionReport]:
    """Like :func:`redact_phi`, but also finds values split across lines by a soft wrap.

    Use for prose whose line breaks come from a layout engine (PDF text extraction, hard-wrapped Markdown),
    never for ``key: value`` records where a line break separates two fields.
    """
    return _replace_spans(text, _find_spans(text.translate(_UNWRAP)))


def contains_phi(text: str) -> bool:
    """True when at least one PHI pattern matches ``text`` (equivalent to ``redact_phi(...)[1].total > 0``)."""
    return any(pattern.search(text) for pattern in PHI_PATTERNS.values())
