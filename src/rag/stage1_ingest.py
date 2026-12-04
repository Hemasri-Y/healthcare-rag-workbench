"""Stage 1 - ingestion, boilerplate stripping, PHI redaction and metadata extraction.

Public surface (contract section 2.4): ``ingest_file``, ``ingest_corpus``, ``normalize_text``,
``extract_metadata``, ``corpus_extensions``.

Invariants
----------
* PHI redaction (:func:`src.core.phi.redact_phi`) is applied to the full document text before it leaves this
  module, i.e. before any chunking, and the per-type counts are stored in ``NormalizedDocument.redaction``.
* Metadata is always extracted from the *redacted* text (or the redacted record / frontmatter), never from
  the raw source, so no PHI can be copied into ``DocumentMetadata``.
* Boilerplate removal only touches page furniture: lines repeated on at least half of the pages (and on at
  least two), page-number lines, bare page numbers at a page edge, and lines made up solely of watermark
  words. Lines that carry dosage numbers, tolerances, comparators, list markers or criteria wording are
  never removed as "repeated" lines.
* Word tables are rendered as contiguous pipe-delimited rows (``| a | b |``); JSON/CSV files yield one
  document per record, rendered as ``key: value`` lines.
* Output order and identifiers are deterministic: files are processed in sorted relative-path order and
  ``doc_id`` is the sanitised file stem (``<stem>#<row:04d>`` for records, with a disambiguating extension
  when two files in one corpus share a stem).
* Corrupt or unreadable files are skipped with a ``logging.warning`` that carries the file name only; an
  unsupported extension raises ``ValueError``; a missing or empty directory yields ``[]``.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import re
import unicodedata
import zipfile
import zlib
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader
from pypdf.errors import DependencyError as PyPdfDependencyError
from pypdf.errors import DeprecationError as PyPdfDeprecationError
from pypdf.errors import PyPdfError

from src.core.constants import (
    BATCH_LOT_RE,
    PROTOCOL_ID_RE,
    DocType,
    Stage1Corpus,
)
from src.core.phi import redact_phi
from src.core.schemas import DocumentMetadata, NormalizedDocument, RedactionReport

logger = logging.getLogger(__name__)

_EXTENSIONS: dict[Stage1Corpus, tuple[str, ...]] = {
    Stage1Corpus.CLINICAL_PROTOCOLS: (".docx", ".pdf"),
    Stage1Corpus.SOP_VAULT: (".md",),
    Stage1Corpus.SAFETY_LOGS: (".csv", ".json"),
}

# Everything a third-party parser may raise on truncated, bit-flipped or otherwise malformed input. Anything
# outside this tuple is a programming error and is allowed to propagate.
_READ_ERRORS: tuple[type[BaseException], ...] = (
    OSError,
    ValueError,  # includes UnicodeError and json.JSONDecodeError
    KeyError,
    IndexError,
    TypeError,
    AttributeError,  # python-docx on a package whose XML part is not well-formed
    NotImplementedError,  # pypdf on unsupported filters / encryption
    RecursionError,
    zipfile.BadZipFile,
    zlib.error,
    csv.Error,
    PyPdfError,
    PyPdfDeprecationError,
    PyPdfDependencyError,  # AES-encrypted PDF while `cryptography` is not installed
    PackageNotFoundError,
)

# ====================================================================================== text normalisation
_REPEAT_FRACTION = 0.5
_MIN_REPEAT_PAGES = 2
_MAX_TITLE_CHARS = 200
_TITLE_SCAN_LINES = 60

_CHAR_MAP = {
    **{ord(ch): None for ch in "\u200b\u200c\u200d\u2060\ufeff\u00ad"},  # zero-width characters, soft hyphen
    0xFB00: "ff",
    0xFB01: "fi",
    0xFB02: "fl",
    0xFB03: "ffi",
    0xFB04: "ffl",
}
_CONTROL_RE = re.compile(r"[\x00-\x08\x0e-\x1f\x7f]")
_ODD_SPACE_RE = re.compile(r"[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")
_MULTISPACE_RE = re.compile(r" {2,}")
_BLANK_RUN_RE = re.compile(r"\n{3,}")

_PAGE_NUMBER_RE = re.compile(
    r"^(?:(?:page|pg\.?|p\.)[ ]*\d+(?:[ ]*(?:of|/)[ ]*\d+)?|[-–—][ ]*\d+[ ]*[-–—])$",
    re.IGNORECASE,
)
_BARE_NUMBER_RE = re.compile(r"^\d{1,4}$")
_WATERMARK_WORDS = r"(?:CONFIDENTIAL|DRAFT|DO[ ]NOT[ ]COPY|DO[ ]NOT[ ]DISTRIBUTE)"
_WATERMARK_SEPARATORS = r"[\s\-–—_*=~.:|/\\\[\]()<>,&]"
_WATERMARK_RE = re.compile(
    rf"^{_WATERMARK_SEPARATORS}*(?:{_WATERMARK_WORDS}(?:{_WATERMARK_SEPARATORS}+|$))+$",
    re.IGNORECASE,
)

_DOSAGE_RE = re.compile(
    r"\d[\d.,]*[ ]?(?:%|(?:mg|mcg|µg|μg|ug|ng|pg|g|kg|ml|l|dl|iu|units?|u|mmol|mol|meq|mmhg)"
    r"(?![a-z]))",
    re.IGNORECASE,
)
_TOLERANCE_RE = re.compile(r"\bpH[ ]?\d|[<>≤≥]=?[ ]?\d", re.IGNORECASE)
_CRITERIA_WORD_RE = re.compile(
    r"\b(?:dos(?:e|es|age|ing)|inclusion|exclusion|criteri(?:a|on)|eligib\w*|contraindicat\w*"
    r"|tolerance|potency)\b",
    re.IGNORECASE,
)
_BULLET_RE = re.compile(
    r"^(?:[-*•·▪◦]|\(?\d{1,3}[.)]|\(?[A-Za-z][.)])[ ]+\S"
)
_DECORATION_END_RE = re.compile(r"[-–—*•_=~]$")


def _tidy_line(line: str) -> str:
    """Normalise characters and whitespace of one line, keeping its leading indentation."""
    line = unicodedata.normalize("NFC", line).translate(_CHAR_MAP)
    line = _CONTROL_RE.sub("", _ODD_SPACE_RE.sub(" ", line)).replace("\t", " ")
    body = line.lstrip(" ")
    indent = line[: len(line) - len(body)]
    return indent + _MULTISPACE_RE.sub(" ", body.rstrip())


def _line_key(line: str) -> str:
    """Comparison key under which "Page 1 of 9" and "Page 2 of 9" are the same running line."""
    return " ".join(re.sub(r"\d+", "#", line.lower()).split())


def _is_protected_content(line: str) -> bool:
    """Lines that must survive even when they repeat on many pages (dosage, tolerance, criteria)."""
    if _DOSAGE_RE.search(line) or _TOLERANCE_RE.search(line) or _CRITERIA_WORD_RE.search(line):
        return True
    return bool(_BULLET_RE.match(line)) and not _DECORATION_END_RE.search(line)


def _repeated_line_keys(pages: list[list[str]]) -> set[str]:
    """Keys of lines that appear on at least half of the pages (and on at least two pages)."""
    if len(pages) < _MIN_REPEAT_PAGES:
        return set()
    needed = max(_MIN_REPEAT_PAGES, math.ceil(len(pages) * _REPEAT_FRACTION))
    counts: Counter[str] = Counter()
    for lines in pages:
        keys = {
            _line_key(line)
            for line in lines
            if re.search(r"[A-Za-z]{3}", line) and not _is_protected_content(line.strip())
        }
        counts.update(keys)
    return {key for key, seen in counts.items() if seen >= needed}


def _strip_page(lines: list[str], repeated: set[str]) -> tuple[list[str], int]:
    """Drop page furniture from one page; returns the surviving lines and how many lines were removed."""
    filled = [i for i, line in enumerate(lines) if line.strip()]
    edges = {filled[0], filled[-1]} if filled else set()
    kept: list[str] = []
    removed = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped and _is_furniture(stripped, i in edges or _is_isolated(lines, i), repeated):
            removed += 1
        else:
            kept.append(line)
    return kept, removed


def _is_isolated(lines: list[str], index: int) -> bool:
    before = index == 0 or not lines[index - 1].strip()
    after = index == len(lines) - 1 or not lines[index + 1].strip()
    return before and after


def _is_furniture(line: str, at_boundary: bool, repeated: set[str]) -> bool:
    if _PAGE_NUMBER_RE.match(line) or _WATERMARK_RE.match(line):
        return True
    if _BARE_NUMBER_RE.match(line):
        return at_boundary
    return not _is_protected_content(line) and _line_key(line) in repeated


def normalize_text(raw: str, *, page_texts: list[str] | None = None) -> tuple[str, int]:
    """Clean extracted text and strip page furniture; returns ``(clean_text, stripped_line_count)``.

    ``page_texts`` (one string per page) is authoritative when given; otherwise ``raw`` is split into pages
    on form feeds. Running headers/footers/watermarks are lines repeated on >= 50% of the pages (and on at
    least two pages). Page-number lines and watermark-only lines are removed wherever they occur; a bare
    number line is removed only at the edge of its page or when set off by blank lines. Lines holding dosage
    numbers, tolerances, comparators, list markers or criteria wording are never removed as repeated lines.
    Blank-line runs are collapsed to a single blank line.
    """
    sources = list(page_texts) if page_texts is not None else raw.split("\f")
    pages = [[_tidy_line(line) for line in source.splitlines()] for source in sources]
    repeated = _repeated_line_keys(pages)
    kept_lines: list[str] = []
    stripped = 0
    for lines in pages:
        kept, removed = _strip_page(lines, repeated)
        kept_lines.extend(kept)
        stripped += removed
    text = _BLANK_RUN_RE.sub("\n\n", "\n".join(kept_lines)).strip()
    return text, stripped


# ====================================================================================== metadata helpers
_MONTHS = {
    name: number
    for number, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), start=1
    )
}
_MONTH_PATTERN = (
    r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_MIN_YEAR, _MAX_YEAR = 1900, 2200


def _iso(year: int, month: int, day: int) -> str | None:
    if not _MIN_YEAR <= year <= _MAX_YEAR:
        return None
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _month_number(name: str) -> int:
    return _MONTHS[name[:3].lower()]


def _day_first_or_us(match: re.Match[str]) -> str | None:
    first, second, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
    return _iso(year, second, first) if first > 12 else _iso(year, first, second)


_DATE_RULES: tuple[tuple[re.Pattern[str], Callable[[re.Match[str]], str | None]], ...] = (
    (
        re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)"),
        lambda m: _iso(int(m.group(1)), int(m.group(2)), int(m.group(3))),
    ),
    (re.compile(r"(?<!\d)(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})(?!\d)"), _day_first_or_us),
    (
        re.compile(rf"\b{_MONTH_PATTERN}\.?[ ]+(\d{{1,2}})(?:st|nd|rd|th)?,?[ ]+(\d{{4}})\b", re.IGNORECASE),
        lambda m: _iso(int(m.group(3)), _month_number(m.group(1)), int(m.group(2))),
    ),
    (
        re.compile(
            rf"\b(\d{{1,2}})(?:st|nd|rd|th)?[ .-]+(?:of[ ]+)?{_MONTH_PATTERN}\.?,?[ .-]+(\d{{4}})\b",
            re.IGNORECASE,
        ),
        lambda m: _iso(int(m.group(3)), _month_number(m.group(2)), int(m.group(1))),
    ),
    (
        re.compile(r"(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)"),
        lambda m: _iso(int(m.group(1)), int(m.group(2)), int(m.group(3))),
    ),
)


def _parse_date(value: str, *, anchored: bool = False) -> str | None:
    """Earliest recognisable date in ``value`` as ISO ``YYYY-MM-DD``; ``anchored`` requires it at index 0."""
    best: tuple[int, str] | None = None
    for pattern, build in _DATE_RULES:
        for match in pattern.finditer(value):
            iso = build(match)
            if iso is None or (anchored and match.start() != 0):
                continue
            if best is None or match.start() < best[0]:
                best = (match.start(), iso)
            break
    return best[1] if best else None


_EFFECTIVE_LABEL_RE = re.compile(
    r"\b(?:effective(?:[ \t]+date)?|date[ \t]+effective|effective[ \t]+on)\b[ \t*_:|=–—-]*"
    r"(?P<rest>[^\n]{0,60})",
    re.IGNORECASE,
)
_LABELLED_PROTOCOL_RE = re.compile(
    rf"\bprotocol(?:[ \t]+(?:number|no\.?|id|identifier))?[ \t]*[:#|=][ \t]*({PROTOCOL_ID_RE.pattern})",
    re.IGNORECASE,
)
_AREA_LABEL_RE = re.compile(
    r"\btherapeutic[ \t_]+area[ \t*_]*[:|=][ \t*_]*(?P<value>[^\n|.;]{2,60})",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t#]*$")

_PROTOCOL_KEYS = ("protocol_id", "protocol", "protocol_number", "protocol_no")
_BATCH_KEYS = (
    "batch_lot",
    "lot",
    "lot_number",
    "lot_no",
    "lot_id",
    "batch_id",
    "batch_number",
    "batch_no",
    "batch",
)
_EFFECTIVE_KEYS = ("effective_date", "effective", "effective_on", "date_effective")
_AREA_KEYS = ("therapeutic_area", "therapy_area", "therapeutic_category")
_TITLE_KEYS = ("title", "document_title")
_NO_VALUE = frozenset({"", "n/a", "na", "none", "tbd", "unknown", "-", "null"})

# Keyword map for documents that do not state their therapeutic area. Patterns are word-prefix matches.
_AREA_KEYWORDS: dict[str, str] = {
    "oncology": (
        r"oncolog|tumou?r|cancer|carcinoma|metasta|chemotherap|lymphoma|leuk(?:a)?emia|neoplas|melanoma"
        r"|sarcoma|myeloma|recist|neutropenia|malignan"
    ),
    "cardiology": (
        r"cardi[ao]|myocardi|heart|hypertens|arrhythm|atrial|angina|ejection fraction|blood pressure"
        r"|coronary|vascular"
    ),
    "neurology": (
        r"neurolog|neuropath|neurotox|neurodegenerat|seizure|epilep|migraine|parkinson|alzheimer"
        r"|multiple sclerosis|dementia|stroke"
    ),
    "immunology": (
        r"immunolog|autoimmun|rheumat|psoria|lupus|crohn|ulcerative colitis|atopic dermatitis"
        r"|immunosuppress|interleukin|cytokine"
    ),
    "respiratory": (
        r"respirat|asthma|copd\b|pulmonar|bronch|dyspn(?:o)?ea|shortness of breath|fev1|inhal"
        r"|cystic fibrosis|lung"
    ),
    "infectious disease": (
        r"infectio|infected|antibiotic|antiviral|antimicrobial|antibacterial|vaccin|hiv\b|hepatitis"
        r"|sepsis|pneumonia|bacteri|viral|virus|covid|tubercul|malaria|pathogen"
    ),
    "endocrinology": r"endocrin|diabet|insulin|glyc(?:a)?emi|hba1c|thyroid|obesity|glucose|hormon",
    "hematology": (
        r"h(?:a)?ematolog|an(?:a)?emia|thrombocytopeni|h(?:a)?emophilia|sickle|coagulat|platelet"
    ),
    "gastroenterology": r"gastro|bowel|cirrhosis|dyspepsia|gerd\b",
    "dermatology": r"dermatolog|eczema|acne|rosacea",
    "nephrology": r"nephro|kidney|dialysis|glomerul",
    "psychiatry": r"psychiatr|major depress|depressive|schizophren|bipolar|psychosis",
}
_AREA_PATTERNS: dict[str, re.Pattern[str]] = {
    area: re.compile(rf"\b(?:{keywords})", re.IGNORECASE) for area, keywords in _AREA_KEYWORDS.items()
}
_MIN_AREA_HITS = 2
_TAG_WEIGHT = 2

_DEVIATION_RE = re.compile(
    r"deviation|(?<![a-z])capa(?![a-z])|non[ _-]?conform|out[ _-]of[ _-]spec|(?<![a-z])oos(?![a-z])",
    re.IGNORECASE,
)
_SAFETY_RE = re.compile(
    r"safety|signal|adverse|pharmacovigilance|(?<![a-z])ae(?![a-z])|complaint", re.IGNORECASE
)
_BROCHURE_NAME_RE = re.compile(r"brochure|(?:^|[^a-z])ib(?:[^a-z]|$)", re.IGNORECASE)
_BROCHURE_TITLE_RE = re.compile(r"investigator['’]?s?[ \t]+brochure", re.IGNORECASE)
_BROCHURE_HEAD_LINES = 5


def _canonical_keys(mapping: Mapping[str, Any] | None) -> dict[str, Any]:
    """Lower-cased snake_case view of a mapping; the first of two colliding keys wins."""
    result: dict[str, Any] = {}
    for key, value in (mapping or {}).items():
        result.setdefault(re.sub(r"[^a-z0-9]+", "_", str(key).lower()).strip("_"), value)
    return result


def _scalar(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(_scalar(item) for item in value if _scalar(item))
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value).strip()


def _first_value(fields: Mapping[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = _scalar(fields.get(key))
        if value:
            return value
    return None


def _first_match(pattern: re.Pattern[str], *sources: str) -> str | None:
    for source in sources:
        match = pattern.search(source)
        if match:
            return match.group(0)
    return None


def _extract_protocol_id(text: str, fields: Mapping[str, Any], fields_text: str) -> str | None:
    value = _first_value(fields, _PROTOCOL_KEYS)
    if value:
        found = _first_match(PROTOCOL_ID_RE, value.upper())
        if found:
            return found
    labelled = _LABELLED_PROTOCOL_RE.search(text)
    if labelled:
        return labelled.group(1).upper()
    return _first_match(PROTOCOL_ID_RE, text, fields_text)


def _extract_batch_lot(text: str, fields: Mapping[str, Any], fields_text: str) -> str | None:
    value = _first_value(fields, _BATCH_KEYS)
    if value:
        found = _first_match(BATCH_LOT_RE, value.upper())
        if found:
            return found
    return _first_match(BATCH_LOT_RE, text, fields_text)


def _extract_effective_date(text: str, fields: Mapping[str, Any]) -> str | None:
    for key in _EFFECTIVE_KEYS:
        value = _scalar(fields.get(key))
        parsed = _parse_date(value) if value else None
        if parsed:
            return parsed
    for match in _EFFECTIVE_LABEL_RE.finditer(text):
        parsed = _parse_date(match.group("rest"), anchored=True)
        if parsed:
            return parsed
    return None


def _canonical_area(value: str) -> str | None:
    """Canonical lower-case therapeutic-area name for a stated value; unknown values are kept normalised."""
    cleaned = " ".join(re.sub(r"[_*]+", " ", value).lower().split()).strip(" .;:-")
    if cleaned in _NO_VALUE:
        return None
    for area, pattern in _AREA_PATTERNS.items():
        if pattern.search(cleaned):
            return area
    return cleaned[:80]


def _area_from_keywords(text: str, tags: str) -> str | None:
    """Unique best keyword-map area with at least ``_MIN_AREA_HITS`` weighted hits, else ``None``."""
    scores = {
        area: len(pattern.findall(text)) + _TAG_WEIGHT * len(pattern.findall(tags))
        for area, pattern in _AREA_PATTERNS.items()
    }
    best = max(scores.values())
    leaders = [area for area, score in scores.items() if score == best]
    return leaders[0] if best >= _MIN_AREA_HITS and len(leaders) == 1 else None


def _extract_therapeutic_area(text: str, fields: Mapping[str, Any]) -> str | None:
    stated = _first_value(fields, _AREA_KEYS)
    if stated:
        area = _canonical_area(stated)
        if area:
            return area
    labelled = _AREA_LABEL_RE.search(text)
    if labelled:
        area = _canonical_area(labelled.group("value"))
        if area:
            return area
    return _area_from_keywords(text, _scalar(fields.get("tags")))


def _clip_title(value: str) -> str | None:
    cleaned = " ".join(value.strip(" \t#>*_-•").split())
    return cleaned[:_MAX_TITLE_CHARS] if cleaned else None


def _extract_title(text: str, fields: Mapping[str, Any]) -> str | None:
    stated = _first_value(fields, _TITLE_KEYS)
    if stated:
        return _clip_title(stated)
    first_line: str | None = None
    for line in text.splitlines()[:_TITLE_SCAN_LINES]:
        stripped = line.strip()
        if not stripped:
            continue
        heading = _HEADING_RE.match(stripped)
        if heading:
            return _clip_title(heading.group(1))
        if first_line is None and any(ch.isalnum() for ch in stripped):
            first_line = stripped
    return _clip_title(first_line) if first_line else None


def _classify_doc_type(corpus: Stage1Corpus, source_name: str, text: str) -> DocType:
    name = Path(source_name).stem.lower()
    if corpus is Stage1Corpus.SOP_VAULT:
        return DocType.SOP
    if corpus is Stage1Corpus.CLINICAL_PROTOCOLS:
        head = "\n".join([line for line in text.splitlines() if line.strip()][:_BROCHURE_HEAD_LINES])
        if _BROCHURE_NAME_RE.search(name) or _BROCHURE_TITLE_RE.search(head):
            return DocType.INVESTIGATOR_BROCHURE
        return DocType.PROTOCOL
    name_says_deviation, name_says_safety = bool(_DEVIATION_RE.search(name)), bool(_SAFETY_RE.search(name))
    if name_says_deviation != name_says_safety:
        return DocType.BATCH_DEVIATION_LOG if name_says_deviation else DocType.SAFETY_LOG
    deviation_hits = len(_DEVIATION_RE.findall(text))
    safety_hits = len(_SAFETY_RE.findall(text))
    return DocType.BATCH_DEVIATION_LOG if deviation_hits > safety_hits else DocType.SAFETY_LOG


def extract_metadata(
    text: str,
    *,
    source_name: str,
    corpus: Stage1Corpus,
    frontmatter: dict | None = None,
) -> DocumentMetadata:
    """Derive :class:`DocumentMetadata` from (already redacted) text plus optional frontmatter/record fields.

    Frontmatter keys are matched case-insensitively with non-alphanumerics folded to ``_``. Dates are
    normalised to ISO ``YYYY-MM-DD`` (slashed dates are month-first unless the first number exceeds 12).
    ``therapeutic_area`` is canonicalised to lower case so labelled, frontmatter and keyword-map values agree.
    """
    fields = _canonical_keys(frontmatter)
    fields_text = "\n".join(value for value in (_scalar(v) for v in fields.values()) if value)
    return DocumentMetadata(
        doc_type=_classify_doc_type(corpus, source_name, text),
        source_name=source_name,
        title=_extract_title(text, fields),
        protocol_id=_extract_protocol_id(text, fields, fields_text),
        therapeutic_area=_extract_therapeutic_area(text, fields),
        batch_lot=_extract_batch_lot(text, fields, fields_text),
        effective_date=_extract_effective_date(text, fields),
    )


# =========================================================================================== file readers
@contextmanager
def _quiet_pypdf() -> Iterator[None]:
    """pypdf logs fragments of the PDF byte stream on malformed input; keep them out of our logs."""
    pdf_logger = logging.getLogger("pypdf")
    previous = pdf_logger.level
    pdf_logger.setLevel(logging.CRITICAL)
    try:
        yield
    finally:
        pdf_logger.setLevel(previous)


def _read_pdf_pages(path: Path) -> list[str]:
    with _quiet_pypdf(), path.open("rb") as handle:
        reader = PdfReader(handle)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("encrypted PDF")
        return [page.extract_text() or "" for page in reader.pages]


def _inline_text(text: str) -> str:
    return " ".join(text.split())


def _cell_text(cell: Any) -> str:
    parts = [_inline_text(paragraph.text) for paragraph in cell.paragraphs]
    for nested in cell.tables:
        parts.extend(" / ".join(_row_cells(row)) for row in nested.rows)
    return " ".join(part for part in parts if part).replace("|", "/")


def _row_cells(row: Any) -> list[str]:
    cells: list[str] = []
    previous: object | None = None
    for cell in row.cells:
        # python-docx returns the same underlying <w:tc> for every grid column a merged cell spans.
        if cell._tc is previous:
            continue
        previous = cell._tc
        cells.append(_cell_text(cell))
    return cells


def _table_block(table: Table) -> str:
    rows = ["| " + " | ".join(cells) + " |" for cells in (_row_cells(row) for row in table.rows) if any(cells)]
    return "\n".join(rows)


def _paragraph_marker(paragraph: Paragraph, number: int) -> tuple[str, bool]:
    """Heading/list prefix for a paragraph and whether it is a numbered-list item."""
    style = (getattr(paragraph.style, "name", "") or "").lower()
    if style == "title":
        return "# ", False
    heading = re.match(r"heading[ ]*(\d)", style)
    if heading:
        return "#" * min(int(heading.group(1)) or 1, 6) + " ", False
    if style.startswith("list number"):
        return f"{number}. ", True
    # A paragraph attached to a Word numbering definition is a list item whatever its style is called.
    properties = paragraph._p.pPr
    if style.startswith("list") or (properties is not None and properties.numPr is not None):
        return "- ", False
    return "", False


def _read_docx_text(path: Path) -> str:
    with path.open("rb") as handle:
        document = Document(handle)
        blocks: list[list[str]] = []
        in_list = False
        numbered = 0
        for item in document.iter_inner_content():
            if isinstance(item, Table):
                block = _table_block(item)
                if block:
                    blocks.append([block])
                in_list = False
                numbered = 0
                continue
            text = _inline_text(item.text)
            if not text:
                continue
            marker, is_numbered = _paragraph_marker(item, numbered + 1)
            numbered = numbered + 1 if is_numbered else 0
            is_item = bool(marker) and not marker.startswith("#")
            if is_item and in_list:
                blocks[-1].append(marker + text)
            else:
                blocks.append([marker + text])
            in_list = is_item
    return "\n\n".join("\n".join(block) for block in blocks)


def _read_text_file(path: Path) -> str:
    text = path.read_bytes().decode("utf-8-sig")
    if "\x00" in text:
        raise ValueError("binary content")
    return text.replace("\r\n", "\n").replace("\r", "\n")


_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\n(?:(?P<block>.*?)\n)?---[ \t]*(?:\n|\Z)", re.DOTALL)
_FM_KEY_VALUE_RE = re.compile(r"^([A-Za-z0-9_][A-Za-z0-9_ .-]*?)[ \t]*:[ \t]*(.*)$")
_FM_LIST_ITEM_RE = re.compile(r"^[ \t]*-[ \t]+(.*)$")
_WIKILINK_RE = re.compile(r"!?\[\[([^\[\]|#]+?)(?:#([^\[\]|]+))?(?:\|([^\[\]]+))?\]\]")
_OBSIDIAN_COMMENT_RE = re.compile(r"%%.*?%%", re.DOTALL)

FrontmatterValue = str | list[str]


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def _parse_frontmatter(block: str) -> dict[str, FrontmatterValue]:
    """Parse the YAML subset used by notes: ``key: value``, ``key: [a, b]`` and ``- item`` block lists."""
    parsed: dict[str, FrontmatterValue] = {}
    list_key: str | None = None
    for line in block.split("\n"):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        item = _FM_LIST_ITEM_RE.match(line)
        if item and list_key is not None:
            collected = parsed[list_key]
            if isinstance(collected, list):
                collected.append(_unquote(item.group(1)))
            continue
        pair = _FM_KEY_VALUE_RE.match(line)
        if pair is None:
            continue
        key, value = pair.group(1).strip(), pair.group(2).strip()
        list_key = None
        if not value:
            parsed[key] = []
            list_key = key
        elif value.startswith("[") and value.endswith("]"):
            parsed[key] = [_unquote(part) for part in value[1:-1].split(",") if part.strip()]
        else:
            parsed[key] = _unquote(value)
    return parsed


def _split_frontmatter(text: str) -> tuple[dict[str, FrontmatterValue], str]:
    match = _FRONTMATTER_RE.match(text)
    if match is None:
        return {}, text
    return _parse_frontmatter(match.group("block") or ""), text[match.end() :]


def _render_frontmatter(frontmatter: Mapping[str, FrontmatterValue]) -> list[str]:
    lines: list[str] = []
    for key, value in frontmatter.items():
        rendered = ", ".join(value) if isinstance(value, list) else value
        if rendered:
            lines.append(f"{key}: {rendered}")
    return lines


def _strip_wikilinks(text: str) -> str:
    def plain(match: re.Match[str]) -> str:
        target, heading, alias = match.group(1).strip(), match.group(2), match.group(3)
        if alias:
            return alias.strip()
        if heading and not heading.startswith("^"):
            return f"{target} {heading.strip()}"
        return target

    return _WIKILINK_RE.sub(plain, _OBSIDIAN_COMMENT_RE.sub("", text))


def _parse_key_value_lines(lines: list[str]) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in lines:
        key, separator, value = line.partition(": ")
        if separator:
            fields.setdefault(key.strip(), value.strip())
    return fields


# ------------------------------------------------------------------------------------------ record files
def _scalar_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _flatten(prefix: str, value: Any) -> Iterator[tuple[str, str]]:
    """Yield ``(key, text)`` pairs for a JSON-like value; empty values are dropped."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            name = " ".join(str(key).replace(":", "-").split())
            yield from _flatten(f"{prefix}.{name}" if prefix else name, item)
    elif isinstance(value, list):
        if all(not isinstance(item, (Mapping, list)) for item in value):
            text = "; ".join(_inline_text(_scalar_text(item)) for item in value if _scalar_text(item))
            if text:
                yield prefix, text
        else:
            for index, item in enumerate(value):
                yield from _flatten(f"{prefix}[{index}]", item)
    else:
        text = _inline_text(_scalar_text(value))
        if text:
            yield prefix, text


def _read_json_records(path: Path) -> list[Mapping[str, Any]]:
    payload = json.loads(_read_text_file(path))
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        raise ValueError("JSON must be a list of objects or an object with a 'records' list")
    return records


def _read_csv_records(path: Path) -> list[Mapping[str, Any]]:
    rows = csv.DictReader(io.StringIO(_read_text_file(path)), restkey="extra_fields")
    return [dict(row) for row in rows]


# ================================================================================================ assembly
def corpus_extensions(corpus: Stage1Corpus) -> tuple[str, ...]:
    """Lower-case file extensions (with dot, sorted) ingested for ``corpus``."""
    return _EXTENSIONS[corpus]


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def _apply_redaction(text: str, redact: bool) -> tuple[str, RedactionReport]:
    return redact_phi(text) if redact else (text, RedactionReport())


@dataclass(frozen=True)
class _Source:
    """One file being ingested: where it came from and under which stem its documents are identified."""

    path: Path
    corpus: Stage1Corpus
    stem: str
    redact: bool


def _document(
    source: _Source,
    *,
    doc_id: str,
    text: str,
    report: RedactionReport,
    metadata: DocumentMetadata,
    stripped: int,
    raw_chars: int,
) -> NormalizedDocument:
    return NormalizedDocument(
        doc_id=doc_id,
        corpus=source.corpus,
        text=text,
        metadata=metadata,
        redaction=report,
        stripped_boilerplate_lines=stripped,
        raw_char_count=raw_chars,
    )


def _page_document(source: _Source, raw: str, pages: list[str] | None) -> list[NormalizedDocument]:
    cleaned, stripped = normalize_text(raw, page_texts=pages)
    if not cleaned:
        _warn_skipped(source.path, "no extractable text")
        return []
    text, report = _apply_redaction(cleaned, source.redact)
    metadata = extract_metadata(text, source_name=source.path.name, corpus=source.corpus)
    return [
        _document(
            source,
            doc_id=source.stem,
            text=text,
            report=report,
            metadata=metadata,
            stripped=stripped,
            raw_chars=len(raw),
        )
    ]


def _markdown_document(source: _Source, raw: str) -> list[NormalizedDocument]:
    frontmatter, body = _split_frontmatter(raw)
    clean_body, stripped = normalize_text(_strip_wikilinks(body))
    header = _render_frontmatter(frontmatter)
    if not header and not clean_body:
        _warn_skipped(source.path, "no extractable text")
        return []
    composed = "\n".join([*header, *([""] if header and clean_body else []), *([clean_body] if clean_body else [])])
    text, report = _apply_redaction(composed, source.redact)
    # Redaction never adds or removes line breaks, so the header keeps its line count and can be re-read
    # from the redacted text: metadata is therefore built from redacted frontmatter values only.
    lines = text.split("\n")
    redacted_frontmatter = _parse_key_value_lines(lines[: len(header)])
    redacted_body = "\n".join(lines[len(header) :]).strip("\n")
    metadata = extract_metadata(
        redacted_body, source_name=source.path.name, corpus=source.corpus, frontmatter=redacted_frontmatter
    )
    return [
        _document(
            source,
            doc_id=source.stem,
            text=text,
            report=report,
            metadata=metadata,
            stripped=stripped,
            raw_chars=len(raw),
        )
    ]


def _record_documents(source: _Source, records: list[Mapping[str, Any]]) -> list[NormalizedDocument]:
    documents: list[NormalizedDocument] = []
    for index, record in enumerate(records):
        rendered = "\n".join(f"{key}: {value}" for key, value in _flatten("", record))
        if not rendered:
            continue
        text, report = _apply_redaction(rendered, source.redact)
        fields = _parse_key_value_lines(text.split("\n"))
        metadata = extract_metadata(
            text, source_name=source.path.name, corpus=source.corpus, frontmatter=fields
        )
        documents.append(
            _document(
                source,
                doc_id=f"{source.stem}#{index:04d}",
                text=text,
                report=report,
                metadata=metadata,
                stripped=0,
                raw_chars=len(rendered),
            )
        )
    return documents


def _warn_skipped(path: Path, reason: str) -> None:
    logger.warning("Skipping file %s: %s", path.name, reason)


_READERS: dict[str, Callable[[Path], Any]] = {
    ".pdf": _read_pdf_pages,
    ".docx": _read_docx_text,
    ".md": _read_text_file,
    ".json": _read_json_records,
    ".csv": _read_csv_records,
}
_BUILDERS: dict[str, Callable[[_Source, Any], list[NormalizedDocument]]] = {
    ".pdf": lambda source, pages: _page_document(source, "\n".join(pages), pages),
    ".docx": lambda source, text: _page_document(source, text, None),
    ".md": _markdown_document,
    ".json": _record_documents,
    ".csv": _record_documents,
}


def _ingest_source(source: _Source) -> list[NormalizedDocument]:
    suffix = source.path.suffix.lower()
    if suffix not in corpus_extensions(source.corpus):
        raise ValueError(f"unsupported extension {suffix or '(none)'!r} for corpus {source.corpus.value}")
    try:
        payload = _READERS[suffix](source.path)
    except _READ_ERRORS as exc:
        _warn_skipped(source.path, f"unreadable ({type(exc).__name__})")
        return []
    return _BUILDERS[suffix](source, payload)


def ingest_file(path: Path, corpus: Stage1Corpus, *, redact: bool = True) -> list[NormalizedDocument]:
    """Ingest one file into normalised, PHI-redacted documents (one per record for JSON/CSV).

    Raises ``ValueError`` for an extension the corpus does not support; a corrupt or unreadable file is
    skipped (``[]``) with a warning that names the file only.
    """
    file_path = Path(path)
    return _ingest_source(_Source(file_path, corpus, _safe_name(file_path.stem), redact))


def _discover(root: Path, extensions: tuple[str, ...]) -> list[Path]:
    files = [
        path
        for path in root.rglob("*")
        if path.suffix.lower() in extensions
        and path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(root).parts)
    ]
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())


def _assign_stems(root: Path, files: list[Path]) -> dict[Path, str]:
    """Unique ``doc_id`` stems: the sanitised file stem, extended only where two files would collide."""
    base = {path: _safe_name(path.stem) for path in files}
    shared = Counter(base.values())
    assigned: dict[Path, str] = {}
    used: set[str] = set()
    for path in files:
        stem = base[path]
        if shared[stem] > 1:
            stem = _safe_name(path.relative_to(root).as_posix().replace("/", "_"))
        candidate, suffix = stem, 2
        while candidate in used:
            candidate, suffix = f"{stem}-{suffix}", suffix + 1
        used.add(candidate)
        assigned[path] = candidate
    return assigned


def ingest_corpus(corpus: Stage1Corpus, source_dir: Path | str, *, redact: bool = True) -> list[NormalizedDocument]:
    """Ingest every supported file below ``source_dir`` (sorted, hidden folders skipped).

    A missing or empty directory returns ``[]``; unreadable files are skipped with a filename-only warning.
    """
    root = Path(source_dir)
    if not root.is_dir():
        logger.info("Stage 1 corpus %s: source directory not found", corpus.value)
        return []
    files = _discover(root, corpus_extensions(corpus))
    stems = _assign_stems(root, files)
    documents: list[NormalizedDocument] = []
    skipped = 0
    for path in files:
        produced = _ingest_source(_Source(path, corpus, stems[path], redact))
        skipped += 0 if produced else 1
        documents.extend(produced)
    logger.info(
        "Stage 1 corpus %s: files=%d documents=%d skipped_files=%d",
        corpus.value,
        len(files),
        len(documents),
        skipped,
    )
    return documents
