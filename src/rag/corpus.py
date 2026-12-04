"""Deterministic synthetic healthcare corpus generator (contract section 2.5).

Everything produced here is FICTIONAL. The drugs (Zelvotrin, Korvalen, Pulmerix, Glycenta), the sponsor,
the sites, every protocol / SOP / batch identifier and every number were invented to exercise a retrieval
pipeline. Each generated file states that it is synthetic.

Invariants
----------
* Same ``seed`` => byte-identical files (PDF creation date, DOCX core properties and ZIP member
  timestamps are pinned; all randomness comes from ``random.Random`` seeded from the ``seed``).
* The "anchor" content that :func:`golden_queries` points at is seed-independent. The seed only varies
  the extra batch / safety-signal records, the injected synthetic PHI values and the monitoring-visit
  details, so the golden probes are valid for every seed.
* Synthetic PHI is built at runtime through :mod:`src.core.synthetic_phi`; this file contains no
  PHI-shaped or key-shaped literal.
* Synonym probes are lexically disjoint from the corpus: the lay (or technical) term a probe query uses
  never occurs anywhere in the generated files.
* All text is ASCII, hence latin-1 safe for the PDF core fonts.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import logging
import math
import os
import random
import zipfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, assert_never

from docx import Document
from docx.shared import Mm
from fpdf import FPDF
from fpdf.fonts import FontFace

from src.core.constants import SYNTHETIC_DIR, Stage1Corpus
from src.core.synthetic_phi import phi_laden_sentence

__all__ = [
    "corpus_summary",
    "golden_queries",
    "materialize_synthetic_corpus",
    "synthetic_phi_indices",
]

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------------ constants
_FIXED_TIMESTAMP: Final = dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc)
_ZIP_EPOCH: Final = (2025, 1, 1, 0, 0, 0)
_AUTHOR: Final = "Synthetic Corpus Generator"
_SPONSOR: Final = "Fictional BioPharma Research Ltd (synthetic sponsor)"
_FOOTER_TEXT: Final = "SYNTHETIC - FICTIONAL DATA - NOT FOR CLINICAL, MANUFACTURING OR REGULATORY USE"
_WATERMARK: Final = "DO NOT COPY - SYNTHETIC"
_SYNTHETIC_NOTICE: Final = (
    "SYNTHETIC DATA NOTICE: this document is entirely fictional. The product, sponsor, sites, identifiers "
    "and every value in it were invented to test retrieval software. It contains no real-world data and "
    "must never be used for clinical, manufacturing or regulatory decisions."
)
_DATA_ORIGIN: Final = "SYNTHETIC - fictional record, no real batch, product or person"

# Synthetic PHI slots: slot i of seed s uses src.core.synthetic_phi index s * stride + i.
_PHI_INDEX_STRIDE: Final = 1000
_PHI_SLOTS: Final[tuple[str, ...]] = (
    "protocol_zelvotrin",
    "protocol_korvalen",
    "protocol_pulmerix",
    "protocol_glycenta",
    "brochure_zelvotrin",
    "sop_pv_014",
    "sop_qa_031",
    "sop_mi_009",
    "deviation_b24018",
    "deviation_b24210",
    "deviation_b24311",
    "signal_c50220",
    "signal_c50302",
)

_DEVIATION_LOG_NAME: Final = "batch_deviation_log.json"
_SAFETY_SIGNALS_NAME: Final = "safety_signals.csv"


# ---------------------------------------------------------------------------------- block model
@dataclass(frozen=True, slots=True)
class Heading:
    """``level`` 0 is the document title, 1 a section, 2 a subsection."""

    text: str
    level: int = 1


@dataclass(frozen=True, slots=True)
class Para:
    text: str


@dataclass(frozen=True, slots=True)
class Notice:
    """A highlighted paragraph (block quote in Markdown, italic in PDF / DOCX)."""

    text: str


@dataclass(frozen=True, slots=True)
class Items:
    items: tuple[str, ...]
    numbered: bool = False


@dataclass(frozen=True, slots=True)
class Fields:
    """``Label: value`` lines, one per pair."""

    pairs: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class Table:
    """A captioned table. Invariant: every row has ``len(header)`` cells and ``widths`` matches."""

    caption: str
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    widths: tuple[int, ...]

    def __post_init__(self) -> None:
        width = len(self.header)
        if len(self.widths) != width or any(len(row) != width for row in self.rows):
            raise ValueError("table rows and widths must match the header width")
        if any("|" in cell for cell in (*self.header, *(c for row in self.rows for c in row))):
            raise ValueError("table cells must not contain the pipe character")


type Block = Heading | Para | Notice | Items | Fields | Table


@dataclass(frozen=True, slots=True)
class _Artifact:
    corpus: Stage1Corpus
    filename: str
    data: bytes


class _Builder:
    """Collects blocks and numbers sections (``n.``) and subsections (``n.m``)."""

    def __init__(self, *, number_sections: bool) -> None:
        self._blocks: list[Block] = []
        self._number_sections = number_sections
        self._section = 0
        self._subsection = 0

    def title(self, text: str) -> None:
        self._blocks.append(Heading(text, 0))

    def section(self, title: str) -> None:
        self._section += 1
        self._subsection = 0
        label = f"{self._section}. {title}" if self._number_sections else title
        self._blocks.append(Heading(label, 1))

    def subsection(self, title: str) -> None:
        self._subsection += 1
        self._blocks.append(Heading(f"{self._section}.{self._subsection} {title}", 2))

    def paras(self, *texts: str) -> None:
        self._blocks.extend(Para(text) for text in texts)

    def notice(self, text: str) -> None:
        self._blocks.append(Notice(text))

    def items(self, items: Sequence[str], *, numbered: bool = False) -> None:
        self._blocks.append(Items(tuple(items), numbered))

    def fields(self, pairs: Sequence[tuple[str, str]]) -> None:
        self._blocks.append(Fields(tuple(pairs)))

    def table(self, table: Table) -> None:
        self._blocks.append(table)

    def build(self) -> tuple[Block, ...]:
        return tuple(self._blocks)


# ------------------------------------------------------------------------------- synthetic PHI
def synthetic_phi_indices(seed: int) -> tuple[int, ...]:
    """Indices ``n`` such that every value of ``fake_phi_bundle(n)`` is injected into the corpus for ``seed``.

    Additive helper (not in the contract) so tests and audits can assert redaction of exactly the
    injected values. Distinct seeds yield disjoint index sets.
    """
    _require_seed(seed)
    return tuple(seed * _PHI_INDEX_STRIDE + slot for slot in range(len(_PHI_SLOTS)))


def _phi_sentence(seed: int, slot: str) -> str:
    return phi_laden_sentence(seed * _PHI_INDEX_STRIDE + _PHI_SLOTS.index(slot))


def _phi_fragments(seed: int, slot: str) -> tuple[str, ...]:
    """The PHI sentence split into short lines so no value is split by a PDF line wrap."""
    return tuple(_phi_sentence(seed, slot).rstrip(".").split(", "))


def _require_seed(seed: object) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int")


# -------------------------------------------------------------------------------- PDF rendering
def _latin1(text: str) -> str:
    """Return ``text`` unchanged, or raise ``ValueError`` naming the offending code point only."""
    try:
        text.encode("latin-1")
    except UnicodeEncodeError as exc:
        raise ValueError(f"non latin-1 character U+{ord(text[exc.start]):04X} in synthetic corpus text") from exc
    return text


class _SyntheticPdf(FPDF):
    """A4 document with a running header, diagonal watermark and a ``Page x of y`` footer on every page."""

    def __init__(self, running_header: str) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self._running_header = running_header

    def header(self) -> None:
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(80, 80, 80)
        self.set_xy(self.l_margin, 8)
        self.cell(0, 5, self._running_header, align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(150, 150, 150)
        self.line(self.l_margin, 14, self.w - self.r_margin, 14)
        with self.local_context(fill_opacity=0.10):
            self.set_font("Helvetica", "B", 44)
            self.set_text_color(120, 120, 120)
            with self.rotation(45, x=self.w / 2, y=self.h / 2):
                self.text((self.w - self.get_string_width(_WATERMARK)) / 2, self.h / 2, _WATERMARK)
        self.set_text_color(0, 0, 0)
        self.set_y(22)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(80, 80, 80)
        self.cell(0, 5, f"Page {self.page_no()} of {{nb}}", align="C")
        self.set_text_color(0, 0, 0)


def _reserve(pdf: FPDF, height: float) -> None:
    """Start a new page when fewer than ``height`` mm remain (keeps headings with their content)."""
    if pdf.get_y() + height > pdf.page_break_trigger:
        pdf.add_page()


def _draw_block(pdf: FPDF, block: Block) -> None:
    match block:
        case Heading(text=text, level=0):
            pdf.set_font("Helvetica", "B", 15)
            pdf.multi_cell(0, 8, _latin1(text), align="C", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
        case Heading(text=text, level=1):
            _reserve(pdf, 30)
            pdf.ln(3)
            pdf.set_font("Helvetica", "B", 11.5)
            pdf.multi_cell(0, 6, _latin1(text), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        case Heading(text=text):
            _reserve(pdf, 22)
            pdf.ln(1.5)
            pdf.set_font("Helvetica", "B", 10)
            pdf.multi_cell(0, 5.5, _latin1(text), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(0.5)
        case Para(text=text):
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 5, _latin1(text), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.5)
        case Notice(text=text):
            pdf.set_font("Helvetica", "I", 9)
            pdf.multi_cell(0, 4.6, _latin1(text), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.5)
        case Items(items=items, numbered=numbered):
            pdf.set_font("Helvetica", "", 10)
            for index, item in enumerate(items, start=1):
                label = f"{index}." if numbered else "-"
                pdf.set_x(pdf.l_margin + 4)
                pdf.multi_cell(pdf.epw - 4, 5, _latin1(f"{label} {item}"), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.5)
        case Fields(pairs=pairs):
            pdf.set_font("Helvetica", "", 10)
            for label, value in pairs:
                pdf.multi_cell(0, 5, _latin1(f"{label}: {value}"), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.5)
        case Table(caption=caption, header=header, rows=rows, widths=widths):
            _reserve(pdf, 36)
            pdf.set_font("Helvetica", "B", 9)
            pdf.multi_cell(0, 5, _latin1(caption), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
            pdf.set_font("Helvetica", "", 8.5)
            style = FontFace(emphasis="BOLD", fill_color=(225, 225, 225))
            with pdf.table(col_widths=widths, text_align="LEFT", line_height=4.4, headings_style=style) as table:
                for row in (header, *rows):
                    table.row([_latin1(cell) for cell in row])
            pdf.ln(3)
        case _:
            assert_never(block)


def _render_pdf(*, title: str, running_header: str, blocks: Sequence[Block]) -> bytes:
    """Render ``blocks`` to PDF bytes. Deterministic: the creation date is pinned."""
    pdf = _SyntheticPdf(_latin1(running_header))
    pdf.set_creation_date(_FIXED_TIMESTAMP)
    pdf.set_title(_latin1(title))
    pdf.set_author(_AUTHOR)
    pdf.set_creator(_AUTHOR)
    pdf.set_subject("SYNTHETIC fictional clinical document")
    pdf.alias_nb_pages()
    pdf.set_margins(left=20, top=22, right=20)
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()
    for block in blocks:
        _draw_block(pdf, block)
    return bytes(pdf.output())


# ------------------------------------------------------------------------------- DOCX rendering
def _normalise_zip(data: bytes) -> bytes:
    """Re-pack a ZIP with pinned member timestamps and attributes so equal content gives equal bytes."""
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as source, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as target:
        for info in source.infolist():
            member = zipfile.ZipInfo(info.filename, date_time=_ZIP_EPOCH)
            member.compress_type = zipfile.ZIP_DEFLATED
            member.external_attr = 0o600 << 16
            target.writestr(member, source.read(info.filename))
    return out.getvalue()


def _render_docx(*, title: str, running_header: str, blocks: Sequence[Block]) -> bytes:
    """Render ``blocks`` to DOCX bytes (real Word tables). Deterministic: properties and ZIP are pinned."""
    document = Document()
    props = document.core_properties
    props.author = _AUTHOR
    props.last_modified_by = _AUTHOR
    props.title = _latin1(title)
    props.subject = "SYNTHETIC fictional clinical document"
    props.comments = "SYNTHETIC - fictional data generated for software testing"
    props.created = _FIXED_TIMESTAMP
    props.modified = _FIXED_TIMESTAMP
    props.revision = 1
    section = document.sections[0]
    section.header.paragraphs[0].text = _latin1(running_header)
    section.footer.paragraphs[0].text = _FOOTER_TEXT
    for block in blocks:
        match block:
            case Heading(text=text, level=level):
                document.add_heading(_latin1(text), level=level)
            case Para(text=text):
                document.add_paragraph(_latin1(text))
            case Notice(text=text):
                document.add_paragraph().add_run(_latin1(text)).italic = True
            case Items(items=items, numbered=numbered):
                for index, item in enumerate(items, start=1):
                    if numbered:
                        paragraph = document.add_paragraph(_latin1(f"{index}. {item}"))
                        paragraph.paragraph_format.left_indent = Mm(6)
                    else:
                        document.add_paragraph(_latin1(item), style="List Bullet")
            case Fields(pairs=pairs):
                for label, value in pairs:
                    document.add_paragraph(_latin1(f"{label}: {value}"))
            case Table(caption=caption, header=header, rows=rows):
                document.add_paragraph().add_run(_latin1(caption)).bold = True
                grid = document.add_table(rows=1, cols=len(header))
                grid.style = "Table Grid"
                for cell, text in zip(grid.rows[0].cells, header, strict=True):
                    cell.paragraphs[0].add_run(_latin1(text)).bold = True
                for row in rows:
                    for cell, text in zip(grid.add_row().cells, row, strict=True):
                        cell.text = _latin1(text)
            case _:
                assert_never(block)
    buffer = io.BytesIO()
    document.save(buffer)
    return _normalise_zip(buffer.getvalue())


# --------------------------------------------------------------------------- Markdown rendering
def _markdown_lines(block: Block) -> list[str]:
    match block:
        case Heading(text=text, level=level):
            return ["#" * (level + 1) + " " + text]
        case Para(text=text):
            return [text]
        case Notice(text=text):
            return [f"> {text}"]
        case Items(items=items, numbered=numbered):
            return [f"{i}. {item}" if numbered else f"- {item}" for i, item in enumerate(items, start=1)]
        case Fields(pairs=pairs):
            lines: list[str] = []
            for label, value in pairs:
                lines.extend([f"{label}: {value}", ""])
            return lines[:-1]
        case Table(caption=caption, header=header, rows=rows):
            lines = [f"**{caption}**", "", "| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
            lines.extend("| " + " | ".join(row) + " |" for row in rows)
            return lines
        case _:
            assert_never(block)


def _render_markdown(*, frontmatter: Sequence[tuple[str, str]], blocks: Sequence[Block]) -> bytes:
    lines = ["---", *(f"{key}: {value}" for key, value in frontmatter), "---", ""]
    for block in blocks:
        lines.extend(_markdown_lines(block))
        lines.append("")
    return ("\n".join(lines).rstrip("\n") + "\n").encode("ascii")


# ============================================================================ clinical protocols
@dataclass(frozen=True, slots=True)
class _ProtocolSpec:
    """Seed-independent content of one protocol; only PHI and monitoring details depend on the seed."""

    stem: str
    extension: str
    protocol_id: str
    drug: str
    product_code: str
    area: str
    phase: str
    version: str
    effective_iso: str
    effective_text: str
    title: str
    synopsis: tuple[tuple[str, str], ...]
    background: tuple[str, ...]
    primary_objectives: tuple[str, ...]
    secondary_objectives: tuple[str, ...]
    design: tuple[str, ...]
    assessments: Table
    inclusion: tuple[str, ...]
    exclusion: tuple[str, ...]
    dosing: tuple[str, ...]
    dose_table: Table
    modification_intro: tuple[str, ...]
    modification_table: Table
    concomitant: tuple[str, ...]
    safety_specific: tuple[str, ...]
    statistics: tuple[str, ...]
    phi_slot: str


def _monitoring_visit(seed: int, protocol_id: str) -> tuple[int, str]:
    """Seed-dependent (site number, ISO visit date) for the informal monitoring note."""
    rng = random.Random(f"{seed}:monitoring:{protocol_id}")
    site = rng.randrange(101, 160)
    visit = dt.date(2025, 1, 6) + dt.timedelta(days=rng.randrange(0, 300))
    return site, visit.isoformat()


def _zelvotrin_protocol() -> _ProtocolSpec:
    return _ProtocolSpec(
        stem="PRT-2031-301_zelvotrin_phase3_protocol",
        extension=".pdf",
        protocol_id="PRT-2031-301",
        drug="Zelvotrin",
        product_code="ZVT-12",
        area="oncology",
        phase="Phase 3",
        version="2.0",
        effective_iso="2025-03-12",
        effective_text="2025-03-12",
        title=(
            "A Phase 3, Randomized, Open-Label, Multicenter Study of Zelvotrin (ZVT-12) Versus Investigator's "
            "Choice Therapy in Adults With Previously Treated Advanced Solid Tumors"
        ),
        synopsis=(
            ("Population", "Adults with advanced or metastatic solid tumors that progressed after standard therapy"),
            ("Planned enrollment", "Approximately 420 subjects randomized 2:1 at about 60 sites"),
            ("Study design", "Randomized, open-label, active-controlled, multicenter"),
            ("Primary endpoint", "Progression-free survival by blinded independent central review (RECIST v1.1)"),
            ("Key secondary endpoints", "Overall survival, objective response rate, duration of response, safety"),
            ("Treatment duration", "Until progression, unacceptable toxicity or withdrawal of consent"),
        ),
        background=(
            "Zelvotrin (ZVT-12) is a fictional, orally administered, selective inhibitor of the invented tyrosine "
            "kinase target KZ-3, which is over-expressed in several advanced solid tumors. In the synthetic "
            "Phase 1 dose-escalation study Zelvotrin was given once daily on Days 1 to 21 of each 28-day cycle at "
            "doses from 2.5 mg to 12.5 mg. The maximum tolerated dose was not reached and the recommended "
            "Phase 3 starting dose was set at 7.5 mg once daily.",
            "Subjects whose disease has progressed after at least one line of standard therapy have limited "
            "options, and response rates to single-agent cytotoxic regimens are low. In the synthetic Phase 2 "
            "study the objective response rate was 24% and the median progression-free survival was 5.8 months, "
            "with neutropenia the most frequent Grade 3 or higher adverse event. This study will determine "
            "whether Zelvotrin improves progression-free survival compared with investigator's choice therapy.",
        ),
        primary_objectives=(
            "To compare progression-free survival, assessed by blinded independent central review per RECIST "
            "v1.1, between Zelvotrin and investigator's choice therapy.",
        ),
        secondary_objectives=(
            "To compare overall survival between the treatment arms.",
            "To estimate the objective response rate and the duration of response.",
            "To characterize the safety and tolerability of Zelvotrin, including the incidence of Grade 3 or "
            "higher neutropenia.",
            "To characterize trough plasma concentrations of Zelvotrin at steady state.",
        ),
        design=(
            "This is a randomized (2:1), open-label, multicenter Phase 3 study. Approximately 420 subjects will "
            "be randomized to Zelvotrin or investigator's choice therapy and stratified by tumor type, ECOG "
            "performance status (0 versus 1) and number of prior lines of therapy (1 versus 2 or more).",
            "Treatment is given in 28-day cycles and continues until radiographic progression, unacceptable "
            "toxicity, withdrawal of consent or sponsor termination. Tumor assessments occur every 8 weeks for "
            "the first 48 weeks and every 12 weeks thereafter. An independent data monitoring committee reviews "
            "unblinded safety data every 6 months.",
        ),
        assessments=Table(
            "Table 1. Schedule of assessments",
            ("Assessment", "Screening", "Cycle 1 Day 1", "Cycle 1 Day 15", "Day 1 of later cycles"),
            (
                ("Informed consent", "X", "-", "-", "-"),
                ("Physical examination", "X", "X", "-", "X"),
                ("Hematology and chemistry", "X", "X", "X", "X"),
                ("12-lead ECG", "X", "X", "-", "Every 2 cycles"),
                ("Tumor imaging", "X", "-", "-", "Every 8 weeks"),
                ("Adverse event review", "X", "X", "X", "X"),
            ),
            (30, 14, 18, 18, 20),
        ),
        inclusion=(
            "Written informed consent obtained before any study-specific procedure.",
            "Age 18 years or older at the time of consent.",
            "Histologically or cytologically confirmed advanced or metastatic solid tumor that progressed after "
            "at least one prior line of standard therapy.",
            "ECOG performance status of 0 or 1.",
            "Measurable disease according to RECIST v1.1.",
            "Adequate bone marrow function: ANC 1.5 x 10^9/L or higher, platelets 100 x 10^9/L or higher and "
            "hemoglobin 9.0 g/dL or higher.",
            "Adequate hepatic function: total bilirubin up to 1.5 x ULN and ALT and AST up to 2.5 x ULN (up to "
            "5 x ULN with liver metastases).",
            "Estimated creatinine clearance of 50 mL/min or higher.",
            "Life expectancy of at least 12 weeks.",
            "Women of childbearing potential must have a negative pregnancy test and agree to use highly "
            "effective contraception during the study and for 6 months after the last dose.",
        ),
        exclusion=(
            "Prior treatment with Zelvotrin or any agent targeting KZ-3.",
            "Use of strong CYP3A4 inhibitors or inducers within 14 days (or 5 half-lives) before the first dose.",
            "Symptomatic or untreated brain metastases.",
            "QTcF above 470 ms on the screening ECG.",
            "Chemotherapy, radiotherapy or major surgery within 21 days before randomization.",
            "Active hepatitis B or hepatitis C infection.",
            "Clinically significant cardiac disease, including NYHA class III or IV cardiac failure.",
            "Active infection requiring intravenous antibiotics.",
            "Known hypersensitivity to Zelvotrin or any of its excipients.",
            "Pregnancy or lactation.",
        ),
        dosing=(
            "Zelvotrin is supplied as 2.5 mg and 5 mg film-coated tablets (product code ZVT-12). Subjects take "
            "Zelvotrin orally once daily with food at about the same time each day on Days 1 to 21 of each "
            "28-day cycle. Tablets must be swallowed whole. A missed dose may be taken within 8 hours of the "
            "scheduled time; otherwise it is skipped and recorded as missed.",
        ),
        dose_table=Table(
            "Table 2. Zelvotrin dose levels",
            ("Dose level", "Zelvotrin dose", "Tablet configuration", "Schedule"),
            (
                ("Level +1", "10 mg once daily", "two 5 mg tablets", "Days 1-21 of each 28-day cycle"),
                ("Level 0 (starting)", "7.5 mg once daily", "one 5 mg and one 2.5 mg tablet", "Days 1-21 of each 28-day cycle"),
                ("Level -1", "5 mg once daily", "one 5 mg tablet", "Days 1-21 of each 28-day cycle"),
                ("Level -2", "2.5 mg once daily", "one 2.5 mg tablet", "Days 1-21 of each 28-day cycle"),
            ),
            (20, 22, 29, 29),
        ),
        modification_intro=(
            "Dose modifications follow NCI CTCAE v5.0 grading. Level +1 may be used only after written sponsor "
            "approval. Dose re-escalation after a reduction is not permitted. A subject who needs a reduction "
            "below Level -2 must permanently discontinue Zelvotrin, as must a subject whose treatment "
            "interruption exceeds 28 consecutive days unless the medical monitor approves resumption in writing. "
            "For non-hematologic Grade 3 toxicity hold Zelvotrin until recovery to Grade 1 or baseline and "
            "resume one dose level lower.",
        ),
        modification_table=Table(
            "Table 3. Zelvotrin dose modifications for hematologic toxicity",
            ("Adverse event", "Action with Zelvotrin", "Dose on resumption"),
            (
                ("Neutropenia Grade 3 (ANC 0.5 to < 1.0 x 10^9/L)", "Hold until ANC 1.0 x 10^9/L or higher", "Reduce by one dose level"),
                ("Neutropenia Grade 4 (ANC < 0.5 x 10^9/L)", "Hold until ANC 1.0 x 10^9/L or higher; check counts twice weekly", "Reduce by one dose level"),
                ("Febrile neutropenia (temperature 38.5 C or higher with ANC < 1.0 x 10^9/L)", "Hold; hospital admission for assessment", "Reduce by one dose level once resolved"),
                ("Thrombocytopenia Grade 3 (platelets 25 to < 50 x 10^9/L)", "Hold until platelets 75 x 10^9/L or higher", "Reduce by one dose level"),
                ("Thrombocytopenia Grade 4 (platelets < 25 x 10^9/L)", "Hold until platelets 75 x 10^9/L or higher", "Reduce by two dose levels or discontinue"),
                ("Anemia Grade 3 (hemoglobin < 8.0 g/dL)", "Hold until hemoglobin 9.0 g/dL or higher; transfuse per local practice", "Same dose; reduce one level if it recurs"),
            ),
            (38, 36, 26),
        ),
        concomitant=(
            "Strong inhibitors or inducers of CYP3A4 are prohibited from 14 days before the first dose until 30 "
            "days after the last dose. Granulocyte colony-stimulating factors may be used after the first "
            "occurrence of Grade 4 neutropenia or febrile neutropenia. Other investigational agents are not "
            "permitted. Supportive care, including anti-nausea medicines and loperamide, is allowed.",
        ),
        safety_specific=(
            "Adverse events of special interest (AESI) for Zelvotrin are Grade 3 or higher neutropenia, febrile "
            "neutropenia, ALT or AST elevation above 3 x ULN with total bilirubin above 2 x ULN, QTcF "
            "prolongation above 500 ms and interstitial lung disease. New or worsening cough or dyspnea should "
            "prompt chest imaging and sponsor notification.",
        ),
        statistics=(
            "The primary analysis of progression-free survival will be performed when approximately 300 events "
            "have been observed, giving 90% power to detect a hazard ratio of 0.65 at a two-sided significance "
            "level of 0.05. Progression-free survival will be compared with a stratified log-rank test and the "
            "hazard ratio estimated with a stratified Cox model. Safety analyses include all subjects who "
            "received at least one dose.",
        ),
        phi_slot="protocol_zelvotrin",
    )


def _korvalen_protocol() -> _ProtocolSpec:
    return _ProtocolSpec(
        stem="PRT-2032-205_korvalen_phase2_protocol",
        extension=".pdf",
        protocol_id="PRT-2032-205",
        drug="Korvalen",
        product_code="KRV-40",
        area="cardiology",
        phase="Phase 2",
        version="1.3",
        effective_iso="2025-06-02",
        effective_text="June 2, 2025",
        title=(
            "A Phase 2, Randomized, Double-Blind, Placebo-Controlled, Dose-Ranging Study of Korvalen (KRV-40) in "
            "Adults With Chronic Cardiac Failure and Reduced Left Ventricular Ejection Fraction"
        ),
        synopsis=(
            ("Population", "Adults aged 18 to 85 years with chronic cardiac failure, NYHA class II or III"),
            ("Planned enrollment", "240 subjects, 80 per arm"),
            ("Study design", "Randomized, double-blind, placebo-controlled, three parallel arms"),
            ("Primary endpoint", "Change from baseline to Week 12 in log-transformed NT-proBNP"),
            ("Key secondary endpoints", "Six-minute walk distance, exertional dyspnea (Borg CR10), NYHA class change"),
            ("Treatment duration", "12 weeks of double-blind treatment plus 4 weeks of follow-up"),
        ),
        background=(
            "Korvalen (KRV-40) is a fictional, orally administered, selective modulator of the invented "
            "neurohormonal receptor NHR-2, intended to reduce ventricular wall stress in chronic cardiac failure "
            "with reduced ejection fraction. In a synthetic Phase 1 study in healthy volunteers Korvalen showed "
            "dose-proportional exposure from 2.5 mg to 20 mg and an elimination half-life of about 11 hours, "
            "which supports twice-daily dosing.",
            "Despite guideline-directed medical therapy many subjects with reduced ejection fraction remain "
            "symptomatic with exertional dyspnea and have frequent hospital admissions. This Phase 2 study "
            "evaluates two Korvalen dosing strategies against placebo for effects on NT-proBNP, functional "
            "capacity and symptoms, and characterizes the hypotension, hyperkalemia and renal signals seen in "
            "nonclinical studies.",
        ),
        primary_objectives=(
            "To evaluate the dose-response of Korvalen on the change from baseline in NT-proBNP at Week 12.",
        ),
        secondary_objectives=(
            "To assess the change in six-minute walk distance at Week 12.",
            "To assess exertional dyspnea using the Borg CR10 scale after the walk test.",
            "To characterize the incidence of symptomatic hypotension, hyperkalemia (serum potassium above 5.5 "
            "mmol/L) and creatinine increases of more than 30% from baseline.",
        ),
        design=(
            "Eligible subjects are randomized 1:1:1 to Korvalen titrated to 10 mg twice daily, Korvalen fixed at "
            "5 mg twice daily, or matching placebo, on top of stable background therapy. Randomization is "
            "stratified by atrial fibrillation status and baseline NYHA class.",
            "Study visits occur at screening and at Weeks 0, 1, 2, 4, 8 and 12, with a follow-up call at Week 16. "
            "Blood pressure, serum potassium and creatinine are checked at Weeks 1 and 2 after every "
            "up-titration. An independent data monitoring committee reviews unblinded safety data after 60 and "
            "150 subjects have completed Week 4.",
        ),
        assessments=Table(
            "Table 1. Schedule of assessments",
            ("Assessment", "Screening", "Week 0", "Week 2", "Week 4", "Week 12"),
            (
                ("Orthostatic blood pressure and pulse rate", "X", "X", "X", "X", "X"),
                ("Serum potassium and creatinine", "X", "X", "X", "X", "X"),
                ("NT-proBNP", "X", "X", "-", "-", "X"),
                ("Six-minute walk test", "X", "X", "-", "-", "X"),
                ("Echocardiogram", "X", "-", "-", "-", "X"),
                ("Adverse event review", "-", "X", "X", "X", "X"),
            ),
            (36, 14, 12, 12, 12, 14),
        ),
        inclusion=(
            "Written informed consent obtained before any study-specific procedure.",
            "Age 18 to 85 years inclusive.",
            "Left ventricular ejection fraction of 40% or less on echocardiography within 6 months before "
            "screening.",
            "NYHA functional class II or III symptoms at screening and at Week 0.",
            "Stable guideline-directed background therapy for at least 4 weeks before screening.",
            "NT-proBNP of at least 600 pg/mL at screening (at least 900 pg/mL if atrial fibrillation is present).",
            "Seated systolic blood pressure of at least 100 mmHg at screening.",
            "Estimated glomerular filtration rate (eGFR) of at least 30 mL/min/1.73 m2 and serum potassium of 5.0 "
            "mmol/L or less.",
            "Women of childbearing potential must use highly effective contraception.",
        ),
        exclusion=(
            "Myocardial infarction within 90 days before screening.",
            "Stroke or other acute cerebrovascular event within 90 days before screening.",
            "Symptomatic hypotension or seated systolic blood pressure below 100 mmHg.",
            "Serum potassium above 5.0 mmol/L, or use of potassium-sparing diuretics or potassium supplements.",
            "Planned cardiac surgery, device implantation or transplantation during the study.",
            "Acute decompensated cardiac failure requiring intravenous therapy within 30 days before screening.",
            "Severe renal impairment (eGFR below 30 mL/min/1.73 m2) or dialysis.",
            "Second- or third-degree atrioventricular block without a pacemaker.",
            "Known hypersensitivity to Korvalen or any of its excipients.",
            "Pregnancy or lactation.",
        ),
        dosing=(
            "Korvalen is supplied as 2.5 mg, 5 mg and 10 mg film-coated tablets (product code KRV-40) with "
            "matching placebo. Subjects take study drug twice daily, about 12 hours apart, with or without food. "
            "Titration steps in Table 2 are advanced only when the criteria in the last column are met at the "
            "visit; otherwise the subject stays on the current step and is reassessed after one week. Subjects "
            "in the fixed-dose arm take 5 mg twice daily from Week 0.",
        ),
        dose_table=Table(
            "Table 2. Korvalen titration schedule",
            ("Titration step", "Korvalen dose", "Study weeks", "Criteria to advance"),
            (
                ("Step 1 (initiation)", "2.5 mg twice daily", "Weeks 0-2", "Not applicable"),
                ("Step 2", "5 mg twice daily", "Weeks 2-4", "Systolic blood pressure 100 mmHg or higher, potassium 5.0 mmol/L or lower, creatinine rise below 30%"),
                ("Step 3 (target)", "10 mg twice daily", "Weeks 4-12", "Same criteria as Step 2"),
            ),
            (22, 22, 16, 40),
        ),
        modification_intro=(
            "Dose modifications follow Table 3. Systolic blood pressure, serum potassium and creatinine must be "
            "re-measured at Weeks 1 and 2 after every up-titration. Re-escalation after a reduction requires "
            "medical monitor approval.",
        ),
        modification_table=Table(
            "Table 3. Korvalen dose modification rules",
            ("Event", "Threshold", "Action with Korvalen"),
            (
                ("Symptomatic hypotension", "Systolic blood pressure below 90 mmHg with symptoms", "Reduce by one titration step; reassess within 7 days"),
                ("Hyperkalemia", "Serum potassium 5.6 to 5.9 mmol/L", "Reduce by one titration step and repeat potassium within 3 days"),
                ("Severe hyperkalemia", "Serum potassium 6.0 mmol/L or higher", "Hold Korvalen, treat per local practice and contact the medical monitor"),
                ("Creatinine increase", "More than 30% above baseline", "Hold until creatinine is within 30% of baseline, then resume one step lower"),
                ("Bradycardia", "Pulse rate below 50 beats per minute with symptoms", "Reduce by one titration step and obtain a 12-lead ECG"),
            ),
            (22, 34, 44),
        ),
        concomitant=(
            "Potassium-sparing diuretics and potassium supplements are prohibited. Background therapy doses "
            "should remain stable throughout the study unless a change is needed for subject safety, in which "
            "case the investigator informs the medical monitor within one business day.",
        ),
        safety_specific=(
            "Adverse events of special interest (AESI) for Korvalen are symptomatic hypotension, hyperkalemia, "
            "worsening renal function, ventricular arrhythmia, myocardial infarction and worsening dyspnea. Each "
            "AESI is reported on the AESI form in addition to the usual adverse event record.",
        ),
        statistics=(
            "With 80 subjects per arm the study has 85% power to detect a 20% greater reduction in NT-proBNP "
            "than placebo (two-sided significance level 0.05, coefficient of variation 0.75). The primary "
            "analysis uses an analysis of covariance model on log-transformed values with baseline NT-proBNP "
            "and stratification factors as covariates.",
        ),
        phi_slot="protocol_korvalen",
    )


def _pulmerix_protocol() -> _ProtocolSpec:
    return _ProtocolSpec(
        stem="PRT-2033-112_pulmerix_phase2b_protocol",
        extension=".pdf",
        protocol_id="PRT-2033-112",
        drug="Pulmerix",
        product_code="PLX-08",
        area="respiratory",
        phase="Phase 2b",
        version="2.1",
        effective_iso="2025-09-15",
        effective_text="15 September 2025",
        title=(
            "A Phase 2b, Randomized, Double-Blind, Placebo-Controlled, Parallel-Group Study of Pulmerix (PLX-08) "
            "Inhalation Powder in Adults With Moderate Persistent Asthma"
        ),
        synopsis=(
            ("Population", "Adults aged 18 to 65 years with moderate persistent asthma on medium-dose inhaled corticosteroid"),
            ("Planned enrollment", "480 subjects, 120 per arm"),
            ("Study design", "Randomized, double-blind, placebo-controlled, four parallel arms"),
            ("Primary endpoint", "Change from baseline in trough FEV1 at Week 12"),
            ("Key secondary endpoints", "ACQ-5 score, moderate or severe exacerbation rate, rescue medication use"),
            ("Treatment duration", "12 weeks of treatment plus 2 weeks of follow-up"),
        ),
        background=(
            "Pulmerix (PLX-08) is a fictional, once-daily, long-acting inhaled bronchodilator formulated as a dry "
            "powder and delivered through a single-dose inhaler. In the synthetic Phase 2a study Pulmerix 200 mcg "
            "once daily increased trough FEV1 by 180 mL versus placebo after 4 weeks, and the effect was "
            "maintained over 24 hours.",
            "A substantial proportion of subjects with moderate persistent asthma remain inadequately controlled "
            "despite inhaled corticosteroid. This study characterizes the dose-response of three Pulmerix "
            "strengths on lung function and asthma control and evaluates the incidence of paradoxical "
            "bronchospasm, oropharyngeal candidiasis and tachycardia.",
        ),
        primary_objectives=(
            "To evaluate the dose-response of Pulmerix on the change from baseline in trough FEV1 at Week 12.",
        ),
        secondary_objectives=(
            "To assess asthma control using the five-item Asthma Control Questionnaire (ACQ-5).",
            "To compare the rate of moderate or severe asthma exacerbations.",
            "To assess the use of rescue bronchodilator, recorded daily in an electronic diary.",
        ),
        design=(
            "After a 2-week run-in on stable inhaled corticosteroid, eligible subjects are randomized 1:1:1:1 to "
            "Pulmerix 100 mcg, 200 mcg, 400 mcg or placebo, each inhaled once daily in the evening for 12 weeks. "
            "Randomization is stratified by baseline FEV1 (below or above 65% of predicted).",
            "Spirometry is performed at the same time of day at every visit, with trough values taken 24 hours "
            "after the previous evening dose. Subjects record peak flow and rescue use every day in the "
            "electronic diary.",
        ),
        assessments=Table(
            "Table 1. Schedule of assessments",
            ("Assessment", "Screening", "Week 0", "Week 4", "Week 8", "Week 12"),
            (
                ("Spirometry (FEV1)", "X", "X", "X", "X", "X"),
                ("Reversibility testing", "X", "-", "-", "-", "-"),
                ("ACQ-5", "X", "X", "X", "X", "X"),
                ("12-lead ECG and pulse rate", "X", "X", "-", "-", "X"),
                ("Oropharyngeal examination", "-", "X", "X", "X", "X"),
                ("Adverse event review", "-", "X", "X", "X", "X"),
            ),
            (36, 14, 12, 12, 12, 14),
        ),
        inclusion=(
            "Written informed consent obtained before any study-specific procedure.",
            "Age 18 to 65 years inclusive.",
            "Physician-diagnosed asthma for at least 12 months.",
            "Pre-bronchodilator FEV1 of 50% to 80% of predicted at screening.",
            "Reversibility: an increase in FEV1 of at least 12% and 200 mL after a short-acting bronchodilator.",
            "ACQ-5 score of at least 1.5 at screening.",
            "Non-smoker for at least 12 months with a history of less than 10 pack-years.",
            "Stable medium-dose inhaled corticosteroid for at least 4 weeks before screening.",
        ),
        exclusion=(
            "Fever (oral temperature of 38.0 C or higher) or an acute respiratory tract infection within 4 weeks "
            "before screening.",
            "History of life-threatening asthma, including intubation or intensive care admission in the past 5 "
            "years.",
            "Asthma exacerbation requiring systemic corticosteroids within 6 weeks before screening.",
            "Chronic obstructive pulmonary disease or other significant chronic lung disease.",
            "Current smoking or vaping.",
            "Clinically significant cardiac disease or QTcF above 450 ms on the screening ECG.",
            "Known hypersensitivity to lactose or milk protein (the dry powder contains lactose).",
            "Use of non-selective beta-blockers.",
            "Pregnancy or lactation.",
        ),
        dosing=(
            "Pulmerix is supplied as 100 mcg, 200 mcg and 400 mcg inhalation powder strengths (product code "
            "PLX-08) in single-dose inhalers with matching placebo. Subjects inhale one dose in the evening at "
            "about the same time each day and rinse the mouth with water, without swallowing, afterwards. Doses "
            "are not to be repeated if a subject is unsure whether the dose was taken.",
        ),
        dose_table=Table(
            "Table 2. Pulmerix treatment arms",
            ("Arm", "Pulmerix dose", "Inhaler strength", "Administration"),
            (
                ("Arm A", "100 mcg once daily", "one 100 mcg inhalation", "Evening, oral inhalation"),
                ("Arm B", "200 mcg once daily", "one 200 mcg inhalation", "Evening, oral inhalation"),
                ("Arm C", "400 mcg once daily", "one 400 mcg inhalation", "Evening, oral inhalation"),
                ("Arm D", "Placebo once daily", "matching placebo inhalation", "Evening, oral inhalation"),
            ),
            (14, 26, 32, 28),
        ),
        modification_intro=(
            "Dose reductions are carried out by the unblinded pharmacist so that the blind is maintained. "
            "Subjects who stop study drug for safety reasons remain in the study for follow-up assessments "
            "unless they withdraw consent.",
        ),
        modification_table=Table(
            "Table 3. Pulmerix dose modification rules",
            ("Event", "Criterion", "Action with Pulmerix"),
            (
                ("Paradoxical bronchospasm", "FEV1 fall of 15% or more within 30 minutes after dosing", "Stop study drug immediately, give rescue bronchodilator and discontinue permanently"),
                ("Oropharyngeal candidiasis", "Confirmed by clinical examination", "Continue Pulmerix, start local antifungal treatment and reassess at the next visit"),
                ("Tachycardia", "Resting pulse above 110 beats per minute on two occasions", "Reduce to the next lower strength through the unblinded pharmacist"),
                ("Exacerbation needing systemic corticosteroids", "Course of up to 7 days", "Interrupt study drug during the course and resume at the same strength afterwards"),
                ("Hoarseness", "Persisting for more than 14 days", "Continue dosing, reinforce mouth rinsing and refer for examination"),
            ),
            (28, 32, 40),
        ),
        concomitant=(
            "Rescue bronchodilator is permitted as needed and is recorded in the electronic diary. Long-acting "
            "bronchodilators other than study drug, leukotriene modifiers and biologic therapy for asthma are "
            "prohibited during the study.",
        ),
        safety_specific=(
            "Adverse events of special interest (AESI) for Pulmerix are paradoxical bronchospasm, severe asthma "
            "exacerbation, cardiovascular events and oropharyngeal candidiasis. Any exacerbation requiring "
            "hospital admission is also an SAE.",
        ),
        statistics=(
            "With 120 subjects per arm the study has 90% power to detect a 120 mL difference in trough FEV1 "
            "between Pulmerix 400 mcg and placebo (standard deviation 330 mL, two-sided significance level 0.05). "
            "The primary analysis uses a mixed model for repeated measures with treatment, visit, baseline FEV1 "
            "and stratification factors.",
        ),
        phi_slot="protocol_pulmerix",
    )


def _glycenta_protocol() -> _ProtocolSpec:
    return _ProtocolSpec(
        stem="PRT-2034-410_glycenta_phase3_protocol",
        extension=".docx",
        protocol_id="PRT-2034-410",
        drug="Glycenta",
        product_code="GLC-22",
        area="endocrinology",
        phase="Phase 3",
        version="1.0",
        effective_iso="2025-11-03",
        effective_text="November 3, 2025",
        title=(
            "A Phase 3, Randomized, Double-Blind, Placebo-Controlled Study of Once-Weekly Glycenta (GLC-22) "
            "Injection as Add-On Therapy in Adults With Type 2 Diabetes Mellitus"
        ),
        synopsis=(
            ("Population", "Adults aged 18 to 75 years with type 2 diabetes inadequately controlled on metformin"),
            ("Planned enrollment", "600 subjects randomized 1:1"),
            ("Study design", "Randomized, double-blind, placebo-controlled, parallel-group"),
            ("Primary endpoint", "Change from baseline in HbA1c at Week 26"),
            ("Key secondary endpoints", "HbA1c below 7.0%, body weight, fasting plasma glucose, hypoglycemia incidence"),
            ("Treatment duration", "26 weeks plus 4 weeks of follow-up"),
        ),
        background=(
            "Glycenta (GLC-22) is a fictional, once-weekly, subcutaneously injected glucose-dependent insulin "
            "secretagogue supplied as a 10 mg/mL solution in single-dose prefilled pens. In the synthetic Phase "
            "2 study, Glycenta 10 mg once weekly reduced HbA1c by 1.4 percentage points from baseline versus 0.3 "
            "with placebo after 16 weeks.",
            "Many subjects with type 2 diabetes do not reach glycemic targets on metformin alone. This study "
            "evaluates the efficacy and safety of a three-step weekly dose escalation of Glycenta and "
            "characterizes gastrointestinal tolerability and the incidence of hypoglycemia.",
        ),
        primary_objectives=(
            "To demonstrate superiority of Glycenta over placebo in the change from baseline in HbA1c at Week 26.",
        ),
        secondary_objectives=(
            "To compare the proportion of subjects reaching HbA1c below 7.0%.",
            "To compare changes in body weight and fasting plasma glucose.",
            "To characterize the incidence and severity of hypoglycemia and gastrointestinal adverse events.",
        ),
        design=(
            "Subjects with HbA1c from 7.5% to 10.5% on stable metformin complete a 2-week placebo run-in and are "
            "then randomized 1:1 to Glycenta or placebo, injected once weekly into the abdomen, thigh or upper "
            "arm. Randomization is stratified by baseline HbA1c (below or above 8.5%).",
            "For pharmacokinetic sampling, 2.5 mL of venous blood is collected into a K2-EDTA tube at each time "
            "point. Self-measured plasma glucose is recorded in a diary, and any value below 70 mg/dL is "
            "reported as a hypoglycemia event.",
        ),
        assessments=Table(
            "Table 1. Schedule of assessments",
            ("Assessment", "Screening", "Week 0", "Week 8", "Week 16", "Week 26"),
            (
                ("HbA1c", "X", "X", "X", "X", "X"),
                ("Fasting plasma glucose", "X", "X", "X", "X", "X"),
                ("Body weight", "X", "X", "X", "X", "X"),
                ("Pharmacokinetic sample (2.5 mL blood)", "-", "X", "X", "-", "X"),
                ("Lipase and amylase", "X", "X", "-", "-", "X"),
                ("Adverse event review", "-", "X", "X", "X", "X"),
            ),
            (36, 14, 12, 12, 12, 14),
        ),
        inclusion=(
            "Written informed consent obtained before any study-specific procedure.",
            "Age 18 to 75 years inclusive.",
            "Type 2 diabetes mellitus diagnosed at least 6 months before screening.",
            "HbA1c of 7.5% to 10.5% at screening.",
            "Stable metformin of at least 1500 mg per day for at least 90 days before screening.",
            "Body mass index of 25 to 40 kg/m2.",
            "Estimated glomerular filtration rate (eGFR) of at least 45 mL/min/1.73 m2.",
        ),
        exclusion=(
            "History of acute or chronic pancreatitis.",
            "Severe hypoglycemia requiring third-party assistance within 6 months before screening.",
            "Personal or family history of medullary thyroid carcinoma.",
            "Proliferative diabetic retinopathy requiring treatment.",
            "eGFR below 45 mL/min/1.73 m2 or dialysis.",
            "Use of any other glucose-lowering medicine besides metformin within 90 days before screening.",
            "Pregnancy or lactation.",
        ),
        dosing=(
            "Glycenta is supplied as a 10 mg/mL solution in single-dose prefilled pens delivering 0.25 mL, 0.5 "
            "mL or 1.0 mL (product code GLC-22), with matching placebo pens. Subjects inject once weekly on the "
            "same day of the week, with or without food, and rotate injection sites. Dose escalation follows "
            "Table 2; a missed dose may be injected up to 3 days late, otherwise it is skipped.",
        ),
        dose_table=Table(
            "Table 2. Glycenta dose-escalation schedule",
            ("Study weeks", "Glycenta dose", "Pen strength", "Administration"),
            (
                ("Weeks 1-4", "2.5 mg (0.25 mL) once weekly", "10 mg/mL pen", "Subcutaneous, same day each week"),
                ("Weeks 5-8", "5 mg (0.5 mL) once weekly", "10 mg/mL pen", "Subcutaneous, same day each week"),
                ("Weeks 9-26", "10 mg (1.0 mL) once weekly", "10 mg/mL pen", "Subcutaneous, same day each week"),
            ),
            (16, 32, 20, 32),
        ),
        modification_intro=(
            "Glycenta is escalated only if the previous step was tolerated. A subject who cannot tolerate a step "
            "returns to the previous dose for 2 weeks before escalation is attempted again. Table 3 lists the "
            "required actions for hypoglycemia, gastrointestinal events and pancreatic safety signals.",
        ),
        modification_table=Table(
            "Table 3. Glycenta dose modification rules",
            ("Event", "Criterion", "Action with Glycenta"),
            (
                ("Hypoglycemia Grade 2", "Plasma glucose 54 to < 70 mg/dL with symptoms", "Review diet and metformin dose and continue Glycenta at the current step"),
                ("Severe hypoglycemia", "Event requiring assistance from another person", "Hold Glycenta and resume one step lower after 1 week"),
                ("Persistent nausea or vomiting", "Lasting more than 3 days", "Hold until resolved and resume at the same step; reduce one step if it recurs"),
                ("Suspected pancreatitis", "Severe abdominal pain with lipase above 3 x ULN", "Permanently discontinue Glycenta"),
                ("Injection site reaction Grade 3", "Induration or ulceration at the injection site", "Hold, rotate sites and discontinue if it recurs"),
            ),
            (28, 32, 40),
        ),
        concomitant=(
            "Metformin must remain at a stable dose. Insulin, sulfonylureas and other glucose-lowering agents "
            "are prohibited. Short courses of systemic corticosteroids (up to 7 days) are allowed and recorded.",
        ),
        safety_specific=(
            "Adverse events of special interest (AESI) for Glycenta are severe hypoglycemia, acute pancreatitis, "
            "thyroid neoplasms and serious injection site reactions. Any plasma glucose below 54 mg/dL is "
            "reported to the sponsor within 24 hours of becoming aware.",
        ),
        statistics=(
            "With 300 subjects per arm the study has 95% power to detect a 0.5 percentage point difference in "
            "HbA1c change between Glycenta and placebo (standard deviation 1.1, two-sided significance level "
            "0.05). The primary analysis uses a mixed model for repeated measures with baseline HbA1c, "
            "treatment, visit and stratification factors.",
        ),
        phi_slot="protocol_glycenta",
    )


def _protocol_specs() -> tuple[_ProtocolSpec, ...]:
    return (_zelvotrin_protocol(), _korvalen_protocol(), _pulmerix_protocol(), _glycenta_protocol())


def _protocol_blocks(spec: _ProtocolSpec, seed: int) -> tuple[Block, ...]:
    """Standard protocol layout: ALL-CAPS section titles, numbered subsections, criteria lists, tables."""
    site, visit_date = _monitoring_visit(seed, spec.protocol_id)
    b = _Builder(number_sections=False)
    b.title(f"CLINICAL STUDY PROTOCOL {spec.protocol_id}")
    b.paras(spec.title)
    b.notice(_SYNTHETIC_NOTICE)
    b.fields(
        (
            ("Protocol Number", spec.protocol_id),
            ("Investigational Product", f"{spec.drug} (product code {spec.product_code})"),
            ("Phase", spec.phase),
            ("Therapeutic Area", spec.area),
            ("Version", spec.version),
            ("Effective Date", spec.effective_text),
            ("Sponsor", _SPONSOR),
        )
    )
    b.section("SYNOPSIS")
    b.fields(spec.synopsis)
    b.section("BACKGROUND AND RATIONALE")
    b.paras(*spec.background)
    b.section("OBJECTIVES")
    b.subsection("Primary Objective")
    b.items(spec.primary_objectives)
    b.subsection("Secondary Objectives")
    b.items(spec.secondary_objectives)
    b.section("STUDY DESIGN")
    b.paras(*spec.design)
    b.table(spec.assessments)
    b.section("INCLUSION CRITERIA")
    b.paras("Subjects must meet ALL of the following criteria to be eligible for enrollment:")
    b.items(spec.inclusion, numbered=True)
    b.section("EXCLUSION CRITERIA")
    b.paras("Subjects meeting ANY of the following criteria are not eligible for enrollment:")
    b.items(spec.exclusion, numbered=True)
    b.section("DOSAGE AND ADMINISTRATION")
    b.subsection("Dose Levels and Schedule")
    b.paras(*spec.dosing)
    b.table(spec.dose_table)
    b.subsection("Dose Modifications")
    b.paras(*spec.modification_intro)
    b.table(spec.modification_table)
    b.subsection("Concomitant Therapy")
    b.paras(*spec.concomitant)
    b.section("SAFETY REPORTING")
    b.paras(
        "All adverse events (AEs) are collected from the first dose of study treatment until 30 days after the "
        "last dose and graded using NCI CTCAE v5.0. The investigator records seriousness, severity, action "
        "taken with study treatment and outcome for every event.",
        f"Every serious adverse event (SAE) must be reported by the investigator to the Sponsor Safety Desk "
        f"within 24 hours of becoming aware of it, using the SAE form, whether or not it is considered related "
        f"to {spec.drug}. Follow-up information is due within 5 calendar days of receipt, and deaths must be "
        f"reported together with the available clinical summary.",
        "The sponsor submits expedited reports of suspected unexpected serious adverse reactions (SUSARs) to "
        "regulatory authorities and ethics committees according to SOP-PV-014: 7 calendar days for fatal or "
        "life-threatening events and 15 calendar days for all other events.",
        "Pregnancy in a subject, or in the partner of a male subject, must be reported on the pregnancy form "
        "within 24 hours of becoming aware and followed until the outcome is known.",
        *spec.safety_specific,
    )
    b.section("STATISTICAL CONSIDERATIONS")
    b.paras(*spec.statistics)
    b.section("ETHICS AND REGULATORY")
    b.paras(
        "This study will be conducted in accordance with the principles of the Declaration of Helsinki, ICH E6 "
        "Good Clinical Practice and applicable regulations. The protocol, informed consent form and every "
        "amendment require approval from the responsible ethics committee before implementation. All data in "
        "this document are synthetic."
    )
    b.section("APPENDIX A: INVESTIGATOR NOTES")
    b.paras(
        f"Informal site monitoring note from the visit to Site {site} on {visit_date}. Contact details were "
        "pasted into the visit log in error and must be removed before the note is archived:"
    )
    b.items(_phi_fragments(seed, spec.phi_slot))
    return b.build()


def _running_header(spec: _ProtocolSpec) -> str:
    return f"SYNTHETIC - FICTIONAL DATA | CONFIDENTIAL | {spec.protocol_id} Protocol v{spec.version}"


# ============================================================================ investigator brochure
_BROCHURE_STEM: Final = "IB_ZVT-12_zelvotrin_investigator_brochure"


def _brochure_blocks(seed: int) -> tuple[Block, ...]:
    b = _Builder(number_sections=False)
    b.title("INVESTIGATOR'S BROCHURE - Zelvotrin (ZVT-12)")
    b.paras("Zelvotrin (ZVT-12) Film-Coated Tablets, Edition 4.0")
    b.notice(_SYNTHETIC_NOTICE)
    b.fields(
        (
            ("Product", "Zelvotrin (product code ZVT-12)"),
            ("Document Type", "Investigator's Brochure"),
            ("Edition", "4.0"),
            ("Therapeutic Area", "oncology"),
            ("Related Protocol", "PRT-2031-301"),
            ("Effective Date", "2025-04-22"),
            ("Sponsor", _SPONSOR),
        )
    )
    b.section("SUMMARY")
    b.paras(
        "Zelvotrin (ZVT-12) is a fictional, orally administered, selective inhibitor of the invented kinase "
        "target KZ-3. This Investigator's Brochure summarizes the synthetic nonclinical, pharmacokinetic and "
        "clinical safety information relevant to the conduct of study PRT-2031-301. As of the data cut-off, 312 "
        "subjects have received at least one dose of Zelvotrin in the synthetic clinical program.",
        "Zelvotrin is dosed once daily on Days 1 to 21 of each 28-day cycle. The most frequent adverse "
        "reactions are neutropenia, diarrhea, nausea and fatigue (Table 3). Investigators should read the dose "
        "modification guidance in Table 4 before treating any subject.",
    )
    b.section("PHYSICAL, CHEMICAL AND PHARMACEUTICAL PROPERTIES")
    b.paras(
        "The Zelvotrin drug substance is a crystalline, slightly hygroscopic solid that is practically "
        "insoluble in water and soluble in acidic media. Tablets are supplied in 2.5 mg and 5 mg strengths and "
        "must be stored below 25 C in the original blister pack, protected from moisture. The recommended "
        "starting dose in the Phase 3 study is 7.5 mg orally once a day, made up of one 5 mg and one 2.5 mg "
        "tablet."
    )
    b.table(
        Table(
            "Table 1. Zelvotrin tablet presentations",
            ("Strength", "Description", "Pack", "Storage"),
            (
                ("2.5 mg", "Round, pale yellow, film-coated tablet", "Blister of 21 tablets", "Store below 25 C"),
                ("5 mg", "Oval, light orange, film-coated tablet", "Blister of 21 tablets", "Store below 25 C"),
            ),
            (14, 40, 24, 22),
        )
    )
    b.section("NONCLINICAL STUDIES")
    b.paras(
        "In synthetic repeat-dose toxicology studies the target organs were the bone marrow (reversible "
        "decreases in circulating neutrophils), the liver (minimal hepatocellular hypertrophy) and the "
        "gastrointestinal tract. No effect on fertility was observed. Embryo-fetal toxicity occurred at "
        "exposures below the clinical exposure, so highly effective contraception is required."
    )
    b.section("CLINICAL PHARMACOLOGY")
    b.paras(
        "After oral administration Zelvotrin is absorbed with a median time to peak concentration of 3 hours. "
        "A high-fat meal increased Cmax by 18% without a clinically relevant change in AUC, and Zelvotrin is "
        "therefore taken with food. Elimination is mainly hepatic through CYP3A4."
    )
    b.table(
        Table(
            "Table 2. Pharmacokinetics of Zelvotrin 7.5 mg in adults (mean values)",
            ("Parameter", "Single dose", "Steady state (Day 15)"),
            (
                ("Cmax (ng/mL)", "182", "241"),
                ("Tmax (h)", "3.0", "3.0"),
                ("AUC0-24 (ng*h/mL)", "2140", "2780"),
                ("Elimination half-life (h)", "14.2", "14.8"),
                ("Accumulation ratio", "Not applicable", "1.3"),
            ),
            (40, 30, 30),
        )
    )
    b.section("CLINICAL SAFETY")
    b.paras(
        "Safety data come from 312 subjects treated with Zelvotrin at 5 mg to 10 mg once daily. Most adverse "
        "reactions were Grade 1 or 2. Treatment was permanently discontinued for adverse reactions in 8% of "
        "subjects."
    )
    b.table(
        Table(
            "Table 3. Most frequent adverse reactions (n = 312)",
            ("Adverse reaction", "All grades", "Grade 3 or higher"),
            (
                ("Neutropenia", "31%", "17%"),
                ("Diarrhea", "24%", "2%"),
                ("Nausea", "22%", "1%"),
                ("Fatigue", "21%", "2%"),
                ("Rash", "15%", "2%"),
                ("Alopecia", "12%", "0%"),
                ("ALT increased", "9%", "3%"),
                ("Dyspnea", "8%", "2%"),
            ),
            (40, 30, 30),
        )
    )
    b.section("DOSE MODIFICATION GUIDANCE")
    b.paras(
        "Hematologic toxicity is managed according to the study protocol. Table 4 gives the recommended dose "
        "modifications for non-hematologic adverse reactions. Dose levels are 10 mg, 7.5 mg, 5 mg and 2.5 mg "
        "daily; re-escalation after a reduction is not permitted."
    )
    b.table(
        Table(
            "Table 4. Recommended dose modifications for non-hematologic adverse reactions",
            ("Adverse reaction", "Severity (CTCAE v5.0)", "Recommended action"),
            (
                ("Hepatotoxicity", "Grade 3: ALT or AST above 5 x ULN", "Hold Zelvotrin until Grade 1 or baseline, then resume one dose level lower"),
                ("Hepatotoxicity with jaundice", "ALT or AST above 3 x ULN with total bilirubin above 2 x ULN", "Permanently discontinue Zelvotrin"),
                ("QTcF prolongation", "QTcF above 500 ms or an increase above 60 ms from baseline", "Hold, correct electrolytes and repeat the ECG; discontinue permanently if it recurs"),
                ("Diarrhea", "Grade 3", "Hold until Grade 1, start antidiarrheal treatment and resume one dose level lower"),
                ("Rash", "Grade 3", "Hold until Grade 1, then resume one dose level lower"),
                ("Interstitial lung disease", "Any Grade 2 or higher", "Permanently discontinue Zelvotrin"),
            ),
            (22, 33, 45),
        )
    )
    b.section("DRUG INTERACTIONS")
    b.paras(
        "Strong CYP3A4 inhibitors increased Zelvotrin exposure 2.4-fold in a synthetic interaction study. "
        "Co-administration should be avoided; if it cannot be avoided, reduce Zelvotrin to 5 mg once daily and "
        "repeat the ECG on Day 8. Strong CYP3A4 inducers reduced exposure by 60% and are not recommended. "
        "Drug interaction queries are handled under SOP-PV-021."
    )
    b.section("GUIDANCE FOR INVESTIGATORS")
    b.items(
        (
            "Check blood counts before every cycle and twice weekly after a Grade 3 or 4 neutropenia event.",
            "Obtain a 12-lead ECG at screening, Cycle 1 Day 1 and every second cycle.",
            "Advise subjects to take tablets with food and to avoid grapefruit products.",
            "Instruct women of childbearing potential to use highly effective contraception.",
        )
    )
    b.section("SAFETY REPORTING")
    b.paras(
        "Serious adverse events must be reported to the Sponsor Safety Desk within 24 hours of becoming aware "
        "of them, whether or not they are considered related to Zelvotrin. Expedited reporting to authorities "
        "follows SOP-PV-014."
    )
    b.section("APPENDIX A: INVESTIGATOR NOTES")
    b.paras("Informal note left in the shared brochure review folder; contact details must be removed before filing:")
    b.items(_phi_fragments(seed, "brochure_zelvotrin"))
    return b.build()


# ===================================================================================== SOP vault
@dataclass(frozen=True, slots=True)
class _SopSpec:
    sop_id: str
    slug: str
    title: str
    area: str
    effective_iso: str
    effective_text: str
    version: str
    owner: str
    tags: tuple[str, ...]


def _sop_artifact(spec: _SopSpec, blocks: Sequence[Block]) -> _Artifact:
    frontmatter = (
        ("sop_id", spec.sop_id),
        ("title", spec.title),
        ("therapeutic_area", spec.area),
        ("effective_date", spec.effective_iso),
        ("version", spec.version),
        ("status", "effective"),
        ("synthetic", "true"),
        ("tags", "[" + ", ".join(spec.tags) + "]"),
    )
    return _Artifact(
        Stage1Corpus.SOP_VAULT,
        f"{spec.sop_id}_{spec.slug}.md",
        _render_markdown(frontmatter=frontmatter, blocks=blocks),
    )


def _sop_header(b: _Builder, spec: _SopSpec) -> None:
    b.title(f"{spec.sop_id}: {spec.title}")
    b.notice(_SYNTHETIC_NOTICE)
    b.fields(
        (
            ("Document ID", spec.sop_id),
            ("Version", spec.version),
            ("Effective Date", spec.effective_text),
            ("Therapeutic Area", spec.area),
            ("Owner", spec.owner),
        )
    )


def _sop_pv_014(seed: int) -> _Artifact:
    spec = _SopSpec(
        "SOP-PV-014", "case_intake_sae_reporting", "Case Intake and Serious Adverse Event Reporting Timelines",
        "oncology", "2025-02-10", "2025-02-10", "3.0", "Head of Pharmacovigilance",
        ("pharmacovigilance", "sae", "timelines", "case-intake"),
    )
    b = _Builder(number_sections=True)
    _sop_header(b, spec)
    b.section("Purpose")
    b.paras(
        "This procedure defines how Pharmacovigilance receives, triages and reports individual case safety "
        "reports (ICSRs) for the fictional products in the portfolio, including Zelvotrin (ZVT-12) studied in "
        "[[PRT-2031-301]]. It sets the reporting clocks that start on the day the sponsor first becomes aware "
        "of a case."
    )
    b.section("Scope")
    b.paras(
        "The procedure applies to all case processors, safety physicians and clinical operations staff who "
        "receive adverse event information from investigators, healthcare professionals, study participants, "
        "partners or the literature. Related procedures: [[SOP-PV-021]] for drug-drug interaction handling, "
        "[[SOP-QA-031]] for product complaints that carry an adverse event, [[SOP-QA-044]] for deviations and "
        "[[SOP-MI-009]] for medical information."
    )
    b.section("Definitions")
    b.items(
        (
            "Day 0: the first calendar day on which any sponsor employee or contractor holds the four minimum "
            "criteria: an identifiable reporter, an identifiable subject, a suspect product and an adverse event.",
            "Serious adverse event (SAE): any untoward medical occurrence that results in death, is "
            "life-threatening, requires inpatient hospitalization or prolongs it, causes persistent disability, "
            "is a congenital anomaly, or is otherwise a medically important event.",
            "SUSAR: a suspected unexpected serious adverse reaction, assessed against the current reference "
            "safety information in the Investigator's Brochure.",
        )
    )
    b.section("Seriousness assessment")
    b.paras("Table 1 shows worked examples of how the seriousness criteria are applied during intake.")
    b.table(
        Table(
            "Table 1. Seriousness assessment examples",
            ("Reported event", "Seriousness criterion", "Serious?"),
            (
                ("Dyspnea at rest requiring hospitalization", "Inpatient hospitalization", "Yes"),
                ("Grade 2 nausea managed at home", "None", "No"),
                ("Neutropenia with sepsis requiring intensive care", "Life-threatening", "Yes"),
                ("Elective admission for a planned procedure", "None (planned)", "No"),
                ("Persistent disabling peripheral neuropathy", "Persistent disability", "Yes"),
            ),
            (50, 30, 20),
        )
    )
    b.section("Reporting timelines")
    b.paras("All clocks in Table 2 are counted from Day 0 unless stated otherwise.")
    b.table(
        Table(
            "Table 2. Reporting clocks",
            ("Report type", "Recipient", "Deadline"),
            (
                ("Initial serious adverse event report from the site", "Sponsor Safety Desk", "Within 24 hours of awareness"),
                ("Follow-up information on an open SAE", "Sponsor Safety Desk", "Within 5 calendar days of receipt"),
                ("Fatal or life-threatening SUSAR", "Regulatory authorities and ethics committees", "Initial report within 7 calendar days of Day 0; complete report within 8 further calendar days"),
                ("Other serious unexpected related event", "Regulatory authorities and ethics committees", "Within 15 calendar days of Day 0"),
                ("Pregnancy exposure", "Sponsor Safety Desk", "Within 24 hours of awareness"),
                ("Non-serious adverse event", "Clinical database", "Entered within 10 business days of the visit"),
            ),
            (36, 30, 34),
        )
    )
    b.section("Procedure")
    b.items(
        (
            "Record the date and time of receipt and assign the next sequential case number in the safety "
            "database. Day 0 is the date on which the four minimum criteria are first available to the sponsor.",
            "Check the four minimum criteria. If any is missing, request it from the reporter within 1 business "
            "day and keep the case open as non-valid until it arrives.",
            "Code the reported terms with the current MedDRA version and record seriousness criteria, onset "
            "date, outcome and any action taken with the study drug.",
            "Confirm that the investigator has sent the SAE form to the Sponsor Safety Desk within 24 hours of "
            "awareness; a late report is documented as a deviation under [[SOP-QA-044]].",
            "Ask the safety physician to assess expectedness against the reference safety information and to "
            "record the company causality assessment.",
            "For a fatal or life-threatening SUSAR submit the initial expedited report within 7 calendar days of "
            "Day 0 and the complete report within 8 further calendar days; for any other SUSAR submit within 15 "
            "calendar days of Day 0.",
            "Send follow-up information within 5 calendar days of receipt and reconcile the safety database "
            "with the clinical database every month.",
            "Close the case when the final outcome is known, file the source documents in the trial master file "
            "and retain them for at least 25 years.",
        ),
        numbered=True,
    )
    b.section("Worked intake example")
    b.paras(
        "The following free-text field was copied from an intake form and is kept as a training example. "
        "Contact details found in free text must be redacted before any further use. "
        + _phi_sentence(seed, "sop_pv_014")
    )
    b.section("Related documents")
    b.items(
        (
            "[[SOP-PV-021]] Drug-drug interaction identification and handling",
            "[[SOP-QA-031]] Product complaint handling",
            "[[SOP-QA-044]] Deviation management and CAPA",
            "[[PRT-2031-301]] Zelvotrin Phase 3 protocol",
        )
    )
    return _sop_artifact(spec, b.build())


def _sop_pv_021() -> _Artifact:
    spec = _SopSpec(
        "SOP-PV-021", "drug_interaction_handling", "Drug-Drug Interaction Identification and Handling",
        "cardiology", "2025-05-19", "2025-05-19", "2.1", "Clinical Pharmacology Lead",
        ("pharmacovigilance", "drug-interaction", "clinical-pharmacology"),
    )
    b = _Builder(number_sections=True)
    _sop_header(b, spec)
    b.section("Purpose")
    b.paras(
        "This procedure describes how potential drug-drug interactions between study products and "
        "concomitant medicines are identified, classified, communicated to investigators and followed up. It "
        "supports the protocols [[PRT-2032-205]] and [[PRT-2031-301]]."
    )
    b.section("Interaction classes")
    b.paras("Table 1 lists the interaction classes that are managed under this procedure.")
    b.table(
        Table(
            "Table 1. Managed interaction classes",
            ("Concomitant medicine class", "Study product", "Handling category", "Required action"),
            (
                ("Strong CYP3A4 inhibitors", "Zelvotrin (ZVT-12)", "Avoid", "If unavoidable reduce Zelvotrin to 5 mg once daily and repeat the ECG on Day 8"),
                ("Potassium-sparing diuretics and potassium supplements", "Korvalen (KRV-40)", "Prohibited in the study", "In practice check serum potassium within 7 days of co-administration and hold at 5.6 mmol/L or above"),
                ("Non-selective beta-blockers", "Pulmerix (PLX-08)", "Avoid", "Opposes the bronchodilator effect; inform the investigator"),
                ("Acid-suppressing agents", "Zelvotrin (ZVT-12)", "Monitor", "No dose change; record in the concomitant medication log"),
            ),
            (24, 20, 18, 38),
        )
    )
    b.section("Response timelines")
    b.table(
        Table(
            "Table 2. Interaction query timelines",
            ("Request type", "Acknowledgement", "Review outcome"),
            (
                ("Routine interaction query from a study site", "Same business day", "Interaction review completed within 2 business days"),
                ("Urgent safety-related query", "Within 4 hours", "Written advice on the same business day"),
                ("Quarterly interaction database refresh", "Not applicable", "Completed in the first month of each quarter"),
            ),
            (36, 24, 40),
        )
    )
    b.section("Procedure")
    b.items(
        (
            "Log the query with the requester, study, product and the concomitant medicine by generic name.",
            "Look the co-medication up in the interaction database, which is refreshed every quarter, and "
            "assign one handling category: contraindicated, avoid, monitor or no action.",
            "Make sure every routine query is reviewed within 2 business days and every urgent safety-related "
            "query on the same business day.",
            "Send written advice to the investigator and the medical monitor; the advice states the category, "
            "the monitoring needed and the source of the interaction data.",
            "If the interaction contributed to an adverse event, open a case under [[SOP-PV-014]].",
            "Propose updates to the Investigator's Brochure at its next revision when a new interaction is "
            "confirmed.",
        ),
        numbered=True,
    )
    b.section("Limits of this procedure")
    b.paras(
        "Interaction advice is informational and addresses the study population as a whole. It does not "
        "replace the judgement of the treating physician and is never personalized to an individual "
        "subject."
    )
    b.section("Related documents")
    b.items(
        (
            "[[SOP-PV-014]] Case intake and serious adverse event reporting timelines",
            "[[PRT-2032-205]] Korvalen Phase 2 protocol",
            "[[PRT-2031-301]] Zelvotrin Phase 3 protocol",
        )
    )
    return _sop_artifact(spec, b.build())


def _sop_qa_031(seed: int) -> _Artifact:
    spec = _SopSpec(
        "SOP-QA-031", "product_complaint_handling", "Product Complaint Handling",
        "respiratory", "2025-07-08", "8 July 2025", "4.0", "Head of Quality Assurance",
        ("quality", "complaints", "device"),
    )
    b = _Builder(number_sections=True)
    _sop_header(b, spec)
    b.section("Purpose")
    b.paras(
        "This procedure sets out how product quality complaints about clinical supplies and marketed products "
        "are received, classified, investigated and answered. It applies to every fictional product, for "
        "example the Pulmerix (PLX-08) inhaler."
    )
    b.section("Complaint classification")
    b.table(
        Table(
            "Table 1. Complaint classes",
            ("Class", "Examples", "Triage target"),
            (
                ("Critical", "Suspected tampering; particulate matter in an injectable; dose counter failure that could under-deliver a Pulmerix dose", "Quality Assurance Head informed within 24 hours of classification"),
                ("Major", "Damaged inhaler mouthpiece; illegible label; missing leaflet", "Investigation assigned the same week"),
                ("Minor", "Cosmetic carton damage with no impact on the product", "Trended quarterly"),
            ),
            (14, 52, 34),
        )
    )
    b.section("Timelines")
    b.table(
        Table(
            "Table 2. Complaint handling timelines",
            ("Step", "Deadline"),
            (
                ("Acknowledge receipt to the complainant", "Within 2 business days"),
                ("Classify the complaint and assign an investigator", "Within 3 business days; critical complaints on the day of receipt"),
                ("Forward a complaint that includes an adverse event to Pharmacovigilance", "On the same business day"),
                ("Complete the investigation and send the reply", "Within 25 calendar days"),
                ("Trend review at the Quality Council", "Every quarter"),
            ),
            (55, 45),
        )
    )
    b.section("Procedure")
    b.items(
        (
            "Register the complaint with product code, batch lot, quantity and the date the complainant first "
            "noticed the problem.",
            "Confirm that every complaint is acknowledged within 2 business days of receipt.",
            "Ask for the complaint sample and the packaging; keep them in quarantine until the investigation is "
            "closed.",
            "Check retained samples and the batch record for the lot concerned, and raise a deviation under "
            "[[SOP-QA-044]] if a manufacturing cause is suspected.",
            "If the complainant reports an adverse event, forward it to Pharmacovigilance on the same business "
            "day so that it is processed under [[SOP-PV-014]].",
            "Send the final reply to the complainant and file the closed investigation in the quality system.",
        ),
        numbered=True,
    )
    b.section("Example call record")
    b.paras(
        "A caller described a device fault and left these details, which must be redacted before the record is "
        "used for trending. " + _phi_sentence(seed, "sop_qa_031")
    )
    b.section("Related documents")
    b.items(
        (
            "[[SOP-QA-044]] Deviation management and CAPA",
            "[[SOP-PV-014]] Case intake and serious adverse event reporting timelines",
            "[[PRT-2033-112]] Pulmerix Phase 2b protocol",
        )
    )
    return _sop_artifact(spec, b.build())


def _sop_qa_044() -> _Artifact:
    spec = _SopSpec(
        "SOP-QA-044", "deviation_capa", "Deviation Management and Corrective and Preventive Action",
        "endocrinology", "2025-08-25", "2025-08-25", "5.2", "Head of Quality Assurance",
        ("quality", "deviation", "capa", "batch-disposition"),
    )
    b = _Builder(number_sections=True)
    _sop_header(b, spec)
    b.section("Purpose")
    b.paras(
        "This procedure defines how deviations from approved manufacturing and testing instructions are "
        "detected, classified, investigated and closed, and how corrective and preventive actions (CAPA) are "
        "raised. A deviation is raised whenever a result falls outside its registered tolerance or an "
        "instruction is not followed, for example when the pH of a Glycenta (GLC-22) solution is outside its "
        "registered range."
    )
    b.section("Deviation classes")
    b.table(
        Table(
            "Table 1. Deviation classes and investigation targets",
            ("Class", "Definition", "Notification", "Investigation closure"),
            (
                ("Critical", "Potential harm to subjects or an out-of-tolerance result on a critical quality attribute", "Quality Assurance Head within 24 hours", "Within 30 calendar days"),
                ("Major", "Out-of-tolerance result or significant departure with no immediate risk to subjects", "Quality Assurance Manager within 2 business days", "Within 45 calendar days"),
                ("Minor", "Documentation or timing event with no impact on product quality", "Logged only", "Within 60 calendar days"),
            ),
            (12, 40, 26, 22),
        )
    )
    b.section("Batch disposition")
    b.table(
        Table(
            "Table 2. Batch disposition options",
            ("Disposition", "Meaning"),
            (
                ("Released after QA review", "Result inside tolerance; Quality Assurance accepted the documentation justification"),
                ("Quarantined pending retest", "Batch held while a confirmatory test or inspection is completed"),
                ("Reworked", "Batch reprocessed under a validated reprocessing instruction and retested"),
                ("Rejected", "Batch not released and sent for destruction"),
            ),
            (28, 72),
        )
    )
    b.section("Procedure")
    b.items(
        (
            "Log every deviation in the quality system within 1 business day of detection and place the "
            "affected batch on QA hold immediately.",
            "Classify the deviation within 2 business days using Table 1.",
            "Notify the Quality Assurance Head within 24 hours of classification for a Critical deviation, and "
            "inform Medical Safety if any exposure of subjects is possible. A Critical investigation must be "
            "closed within 30 calendar days.",
            "Determine the root cause with a documented method such as a fishbone diagram or the five whys.",
            "Define CAPA with an owner and a due date, and check CAPA effectiveness 90 days after "
            "implementation.",
            "Record the batch disposition decision from Table 2 with a written justification approved by "
            "Quality Assurance. Rework is allowed only under a validated reprocessing instruction.",
            "Close the deviation when all CAPA are implemented or scheduled and the disposition is recorded.",
        ),
        numbered=True,
    )
    b.section("Related documents")
    b.items(
        (
            "[[SOP-PV-014]] Case intake and serious adverse event reporting timelines",
            "[[SOP-QA-031]] Product complaint handling",
        )
    )
    return _sop_artifact(spec, b.build())


def _sop_mi_009(seed: int) -> _Artifact:
    spec = _SopSpec(
        "SOP-MI-009", "medical_information_response", "Medical Information Response",
        "oncology", "2025-10-06", "October 6, 2025", "2.0", "Medical Information Manager",
        ("medical-information", "response-letters", "timelines"),
    )
    b = _Builder(number_sections=True)
    _sop_header(b, spec)
    b.section("Purpose")
    b.paras(
        "This procedure governs how Medical Information answers unsolicited questions from healthcare "
        "professionals about fictional products such as Zelvotrin (ZVT-12). Answers are limited to approved "
        "documents on file."
    )
    b.section("Response timelines")
    b.table(
        Table(
            "Table 1. Medical information service levels",
            ("Request type", "Acknowledgement", "Response"),
            (
                ("Unsolicited request from a healthcare professional", "Within 1 business day", "Standard response letter within 5 business days"),
                ("Urgent request with potential subject impact", "Within 4 hours", "Response on the same business day"),
                ("Non-standard request that needs a literature search", "Within 1 business day", "Custom response within 15 business days"),
                ("Request from a regulatory authority", "Same business day", "Routed to Regulatory Affairs under [[SOP-RA-002]]"),
            ),
            (36, 24, 40),
        )
    )
    b.section("Procedure")
    b.items(
        (
            "Log the request with the requester type, product and question, and verify that the requester is a "
            "healthcare professional.",
            "Redirect any question about a specific individual to the treating physician. Medical Information "
            "staff do not give individual diagnosis, treatment recommendations or opinions on causality.",
            "Select an approved standard response letter; a custom response is drafted only from approved "
            "sources and needs review by two medical reviewers.",
            "If the caller mentions an adverse event, forward it to Pharmacovigilance on the same business day "
            "so that it is handled under [[SOP-PV-014]].",
            "Send the response, record the date and retain the file for 10 years.",
        ),
        numbered=True,
    )
    b.section("Example call log excerpt")
    b.paras(
        "A caller left the following details, which must be redacted before the log is stored: "
        + _phi_sentence(seed, "sop_mi_009")
    )
    b.section("Related documents")
    b.items(
        (
            "[[SOP-PV-014]] Case intake and serious adverse event reporting timelines",
            "[[SOP-RA-002]] Regulatory submission guideline",
        )
    )
    return _sop_artifact(spec, b.build())


def _sop_ra_002() -> _Artifact:
    spec = _SopSpec(
        "SOP-RA-002", "regulatory_submission_guideline", "Regulatory Submission Guideline",
        "cardiology", "2025-01-20", "20 January 2025", "1.4", "Head of Regulatory Affairs",
        ("regulatory", "submissions", "dsur", "ectd"),
    )
    b = _Builder(number_sections=True)
    _sop_header(b, spec)
    b.section("Purpose")
    b.paras(
        "This guideline describes how regulatory submissions for the fictional portfolio are planned, "
        "compiled, quality checked and transmitted, for example amendments to the Korvalen (KRV-40) study "
        "[[PRT-2032-205]]. Nothing in this guideline authorizes anyone to decide whether a product is "
        "approvable; that decision belongs to the competent authority."
    )
    b.section("Dossier structure")
    b.table(
        Table(
            "Table 1. Electronic common technical document modules",
            ("Module", "Content"),
            (
                ("Module 1", "Regional administrative information and forms"),
                ("Module 2", "Overviews and summaries of quality, nonclinical and clinical data"),
                ("Module 3", "Quality (chemistry, manufacturing and controls)"),
                ("Module 4", "Nonclinical study reports"),
                ("Module 5", "Clinical study reports"),
            ),
            (20, 80),
        )
    )
    b.section("Internal review timeline")
    b.paras("T is the planned submission date. Table 2 gives the latest dates for each internal milestone.")
    b.table(
        Table(
            "Table 2. Submission milestones",
            ("Milestone", "Deadline", "Owner"),
            (
                ("Draft Module 2 summaries circulated for review", "T minus 20 business days", "Regulatory Writer"),
                ("Publishing quality control and technical validation", "T minus 10 business days", "Regulatory Publisher"),
                ("Final sign-off", "T minus 5 business days", "Head of Regulatory Affairs"),
                ("Gateway test transmission", "T minus 2 business days", "Regulatory Publisher"),
            ),
            (46, 28, 26),
        )
    )
    b.section("Periodic safety reporting")
    b.paras(
        "The development safety update report (DSUR) covers a 12-month reporting period that ends at the data "
        "lock point. Safety data are supplied by Pharmacovigilance under [[SOP-PV-014]]."
    )
    b.section("Procedure")
    b.items(
        (
            "Open a submission record with the product, the authority, the submission type and the planned date T.",
            "Collect source documents from their controlled locations and never from personal folders.",
            "Follow the milestones in Table 2; a missed milestone is raised as a deviation under [[SOP-QA-044]].",
            "Submit the DSUR to each competent authority within 60 calendar days of the data lock point.",
            "Answer an authority request for information within 10 business days unless the authority sets a "
            "shorter deadline, and log the reply in the submission record.",
            "Archive the transmitted sequence, the acknowledgement and the sign-off record.",
        ),
        numbered=True,
    )
    b.section("Related documents")
    b.items(
        (
            "[[SOP-PV-014]] Case intake and serious adverse event reporting timelines",
            "[[SOP-MI-009]] Medical information response",
            "[[PRT-2032-205]] Korvalen Phase 2 protocol",
        )
    )
    return _sop_artifact(spec, b.build())


# ================================================================================ batch / safety logs
@dataclass(frozen=True, slots=True)
class _Attribute:
    """A registered quality attribute with numeric tolerance bounds.

    An open side is represented by an infinite bound (exported as ``null`` / empty). Classification
    rule used everywhere: inside tolerance => at most a Minor documentation deviation; outside =>
    Major, or Critical when the excursion is at least half the tolerance span.
    """

    label: str
    tolerance: str
    template: str
    decimals: int
    products: tuple[str, ...]
    low: float = -math.inf
    high: float = math.inf

    def __post_init__(self) -> None:
        if math.isinf(self.low) and math.isinf(self.high):
            raise ValueError("a tolerance needs at least one finite bound")

    @property
    def span(self) -> float:
        if math.isfinite(self.low) and math.isfinite(self.high):
            return self.high - self.low
        return 0.25 * abs(self.high if math.isfinite(self.high) else self.low)

    def observed_text(self, value: float) -> str:
        return self.template.format(value)

    def verdict(self, value: float) -> str:
        """``"in"`` when inside tolerance, else ``"Major"`` or ``"Critical"``."""
        if value < self.low:
            distance = self.low - value
        elif value > self.high:
            distance = value - self.high
        else:
            return "in"
        return "Critical" if distance >= 0.5 * self.span else "Major"


def _json_bound(bound: float) -> float | None:
    return None if math.isinf(bound) else bound


def _csv_bound(bound: float) -> str:
    return "" if math.isinf(bound) else repr(bound)


_PRODUCT_NAMES: Final = {
    "ZVT-12": "Zelvotrin film-coated tablets",
    "KRV-40": "Korvalen film-coated tablets",
    "PLX-08": "Pulmerix inhalation powder",
    "GLC-22": "Glycenta 10 mg/mL solution for injection",
}
_PRODUCT_SITES: Final = {
    "ZVT-12": "Fictional Plant North",
    "KRV-40": "Fictional Plant North",
    "PLX-08": "Fictional Plant South",
    "GLC-22": "Fictional Sterile Fill Suite",
}
_PROCESS_STEPS: Final = {
    "ZVT-12": ("Granulation and drying", "Blending", "Tablet compression", "Film coating"),
    "KRV-40": ("Granulation and drying", "Blending", "Tablet compression", "Film coating"),
    "PLX-08": ("Powder filling", "Inhaler assembly", "Final packaging"),
    "GLC-22": ("Compounding", "Sterile filtration", "Aseptic filling", "Final formulation"),
}
_TABLETS: Final = ("ZVT-12", "KRV-40")

# The two attribute pools are disjoint, so a tolerance string identifies exactly one file.
_DEVIATION_ATTRIBUTES: Final = {
    "ph": _Attribute("pH", "pH 6.8-7.4", "pH {:.2f}", 2, ("GLC-22",), low=6.8, high=7.4),
    "osmolality": _Attribute("osmolality", "osmolality 280-320 mOsm/kg", "osmolality {:.0f} mOsm/kg", 0, ("GLC-22",), low=280.0, high=320.0),
    "endotoxin": _Attribute("endotoxin", "endotoxin NMT 0.25 EU/mL", "endotoxin {:.2f} EU/mL", 2, ("GLC-22",), high=0.25),
    "fill_volume": _Attribute("fill volume", "fill volume 2.45-2.55 mL", "fill volume {:.2f} mL", 2, ("GLC-22",), low=2.45, high=2.55),
    "dissolution": _Attribute("dissolution", "dissolution Q >= 80% at 30 min", "dissolution {:.0f}% at 30 min", 0, ("ZVT-12",), low=80.0),
    "moisture": _Attribute("moisture", "moisture NMT 2.0% w/w", "moisture {:.1f}% w/w", 1, _TABLETS, high=2.0),
    "hardness": _Attribute("hardness", "hardness 8.0-14.0 kp", "hardness {:.1f} kp", 1, ("KRV-40",), low=8.0, high=14.0),
    "assay": _Attribute("assay", "assay 98.0-102.0% of label claim", "assay {:.1f}% of label claim", 1, _TABLETS, low=98.0, high=102.0),
    "delivered_dose": _Attribute("delivered dose", "delivered dose 85.0-115.0% of label claim", "delivered dose {:.1f}% of label claim", 1, ("PLX-08",), low=85.0, high=115.0),
    "fine_particle": _Attribute("fine particle fraction", "fine particle fraction NLT 30%", "fine particle fraction {:.0f}%", 0, ("PLX-08",), low=30.0),
}
_SIGNAL_ATTRIBUTES: Final = {
    "potency": _Attribute("potency", "potency 95.0-105.0%", "potency {:.1f}%", 1, tuple(_PRODUCT_NAMES), low=95.0, high=105.0),
    "uniformity": _Attribute("content uniformity", "content uniformity AV NMT 15.0", "AV {:.1f}", 1, ("KRV-40", "ZVT-12", "PLX-08"), high=15.0),
    "impurities": _Attribute("total impurities", "total impurities NMT 1.0%", "total impurities {:.1f}%", 1, _TABLETS, high=1.0),
}
_MAJOR_DISPOSITIONS: Final = ("Quarantined pending retest", "Reworked", "Rejected")
_MINOR_REASONS: Final = (
    "the hold time between two process steps was exceeded",
    "an environmental monitoring alert level was crossed during the run",
    "a line-clearance signature was recorded late",
    "a balance calibration label had expired although the check weight was re-verified",
)
_NOTE_FILLERS: Final = (
    "No further action required.",
    "Reviewed by Quality Assurance; no recurrence in the last three lots.",
    "Trend monitored under the quarterly quality review.",
)
_SIGNAL_TERMS: Final = (
    "Headache", "Dizziness", "Rash", "Nausea", "Fatigue", "Cough", "Injection site erythema",
    "ALT increased", "Diarrhea", "Constipation", "Insomnia", "Pruritus",
)
_SIGNAL_COLUMNS: Final = (
    "signal_id", "data_origin", "batch_lot", "product_code", "reported_term", "serious", "case_count",
    "quality_attribute", "tolerance", "tolerance_low", "tolerance_high", "observed_value", "observed_numeric",
    "deviation_class", "disposition", "signal_status", "detected_date", "narrative",
)
_EXTRA_DEVIATIONS: Final = 6
_EXTRA_SIGNALS: Final = 6


@dataclass(frozen=True, slots=True)
class _Outcome:
    """One quality result with a coherent classification and disposition."""

    lot: str
    product_code: str
    attribute: _Attribute
    value: float
    deviation_class: str
    disposition: str
    status: str
    detected: str


@dataclass(frozen=True, slots=True)
class _DeviationEntry:
    outcome: _Outcome
    process_step: str
    narrative: str
    phi_slot: str | None = None


@dataclass(frozen=True, slots=True)
class _SignalEntry:
    outcome: _Outcome
    term: str
    serious: bool
    cases: int
    narrative: str
    phi_slot: str | None = None


@dataclass(frozen=True, slots=True)
class _Statuses:
    clean: str
    pending: str
    closed: str


def _dev(
    lot: str, product: str, key: str, value: float, deviation_class: str, disposition: str, status: str,
    detected: str, step: str, narrative: str, phi_slot: str | None = None,
) -> _DeviationEntry:
    outcome = _Outcome(lot, product, _DEVIATION_ATTRIBUTES[key], value, deviation_class, disposition, status, detected)
    return _DeviationEntry(outcome, step, narrative, phi_slot)


def _sig(
    lot: str, product: str, key: str, value: float, deviation_class: str, disposition: str, status: str,
    detected: str, term: str, serious: bool, cases: int, narrative: str, phi_slot: str | None = None,
) -> _SignalEntry:
    outcome = _Outcome(lot, product, _SIGNAL_ATTRIBUTES[key], value, deviation_class, disposition, status, detected)
    return _SignalEntry(outcome, term, serious, cases, narrative, phi_slot)


_DEVIATION_ANCHORS: Final = (
    _dev("LOT-B24017", "GLC-22", "ph", 7.62, "Major", "Rejected", "Closed", "2025-04-08", "Final formulation",
         "In-process pH after final adjustment read above the registered range on two consecutive readings; the sodium hydroxide addition exceeded the batch instruction by 2.0 mL."),
    _dev("LOT-B24018", "GLC-22", "endotoxin", 0.12, "Minor", "Released after QA review", "Closed", "2025-04-15", "Sterile filtration",
         "Endotoxin was inside tolerance, but the hold time between filtration and filling was exceeded by 3 hours; the extended hold was supported by the validated hold-time study.",
         "deviation_b24018"),
    _dev("LOT-B24102", "ZVT-12", "dissolution", 77.0, "Major", "Quarantined pending retest", "Open", "2025-05-06", "Finished product release testing",
         "Stage 1 dissolution testing gave a mean below the acceptance value; stage 2 testing on 12 further units is in progress."),
    _dev("LOT-B24103", "ZVT-12", "moisture", 2.6, "Major", "Rejected", "Closed", "2025-05-13", "Granulation and drying",
         "Moisture content of the blend rose after a humidity excursion in the granulation suite; the excursion was confirmed by the room monitoring record."),
    _dev("LOT-B24210", "KRV-40", "hardness", 13.8, "Minor", "Released after investigation", "Closed", "2025-06-24", "Tablet compression",
         "Hardness was inside tolerance but trending near the upper limit, and one in-process compression record was completed after the run.",
         "deviation_b24210"),
    _dev("LOT-B24305", "PLX-08", "delivered_dose", 82.4, "Critical", "Rejected", "Closed", "2025-07-30", "Inhaler assembly",
         "Delivered dose uniformity testing found a mean below the lower limit; a worn metering component was identified on the filling line."),
    _dev("LOT-B24311", "PLX-08", "fine_particle", 33.0, "Minor", "Released after QA review", "Closed", "2025-08-05", "Powder filling",
         "Fine particle fraction was inside tolerance; the deviation covers an alert-level non-viable particle count recorded near the filling line.",
         "deviation_b24311"),
    _dev("LOT-B24401", "GLC-22", "fill_volume", 2.58, "Major", "Quarantined pending retest", "Open", "2025-09-09", "Aseptic filling",
         "Fill volume checks on the second pallet averaged above the upper limit after a pump adjustment; 100% inspection of the affected units is planned."),
    _dev("LOT-B24402", "GLC-22", "osmolality", 331.0, "Major", "Rejected", "Closed", "2025-09-16", "Compounding",
         "Osmolality of the bulk solution was above the upper limit because of an excess of tonicity agent weighed during compounding."),
    _dev("LOT-B24520", "KRV-40", "assay", 97.1, "Major", "Reworked", "Closed", "2025-10-21", "Blending",
         "Assay of the blend was below the lower limit; the batch was reprocessed under the validated reprocessing instruction and retested within tolerance."),
)
_SIGNAL_ANCHORS: Final = (
    _sig("LOT-C50219", "ZVT-12", "potency", 108.3, "Major", "Quarantined pending retest", "Under review", "2025-05-20", "Diarrhea", False, 4,
         "Cluster of four non-serious diarrhea reports from two sites linked to a super-potent lot; investigation requested under SOP-QA-044."),
    _sig("LOT-C50220", "ZVT-12", "potency", 99.8, "None", "Released", "Monitoring", "2025-05-27", "ALT increased", True, 1,
         "Single serious report of ALT increased; the lot is within tolerance and the case is under medical review.",
         "signal_c50220"),
    _sig("LOT-B24305", "PLX-08", "uniformity", 17.9, "Critical", "Rejected", "Signal confirmed", "2025-08-12", "Bronchospasm", True, 3,
         "Three serious bronchospasm reports were linked to a lot already rejected for delivered dose uniformity; no further units remain in the supply chain."),
    _sig("LOT-B24103", "ZVT-12", "impurities", 1.4, "Major", "Rejected", "Under review", "2025-05-30", "Nausea", False, 2,
         "Two non-serious nausea reports were received for a lot that was rejected for moisture and also exceeded the impurity limit."),
    _sig("LOT-C50301", "KRV-40", "potency", 104.1, "None", "Released", "Closed - no signal", "2025-06-10", "Hypotension", False, 5,
         "Five non-serious hypotension reports were reviewed; the potency result is inside tolerance and the rate matches the reference safety information."),
    _sig("LOT-C50302", "KRV-40", "potency", 96.4, "None", "Released", "Monitoring", "2025-06-17", "Hyperkalemia", True, 2,
         "Two serious hyperkalemia reports are under medical review; the lot is within tolerance.",
         "signal_c50302"),
    _sig("LOT-C50410", "PLX-08", "uniformity", 12.1, "None", "Released", "Closed - no signal", "2025-08-19", "Cough", False, 7,
         "Seven non-serious cough reports were reviewed; the acceptance value is inside tolerance."),
    _sig("LOT-C50411", "PLX-08", "potency", 93.8, "Major", "Quarantined pending retest", "Under review", "2025-08-26", "Headache", False, 3,
         "Three non-serious headache reports arrived for a lot with a sub-potent result; confirmatory testing is in progress."),
)


def _draw_value(rng: random.Random, attr: _Attribute) -> float:
    """Draw a value inside, marginally outside or grossly outside the tolerance of ``attr``."""
    outcome = rng.choices(("in", "marginal", "gross"), weights=(4, 4, 2))[0]
    if outcome == "in":
        margin = -attr.span * rng.uniform(0.15, 0.4)
    elif outcome == "marginal":
        margin = attr.span * rng.uniform(0.05, 0.3)
    else:
        margin = attr.span * rng.uniform(0.6, 1.2)
    if math.isinf(attr.low):
        return attr.high + margin
    if math.isinf(attr.high) or rng.random() < 0.5:
        return attr.low - margin
    return attr.high + margin


def _simulate(
    rng: random.Random, pool: dict[str, _Attribute], lots: Sequence[str], *, clean_class: str,
    clean_disposition: str, statuses: _Statuses,
) -> list[_Outcome]:
    """Seed-dependent results whose class, disposition and status follow the attribute verdict."""
    keys = sorted(pool)
    outcomes: list[_Outcome] = []
    for lot in lots:
        attr = pool[rng.choice(keys)]
        product = rng.choice(attr.products)
        value = round(_draw_value(rng, attr), attr.decimals)
        verdict = attr.verdict(value)
        if verdict == "in":
            deviation_class, disposition, status = clean_class, clean_disposition, statuses.clean
        else:
            deviation_class = verdict
            disposition = "Rejected" if verdict == "Critical" else rng.choice(_MAJOR_DISPOSITIONS)
            status = statuses.pending if disposition.startswith("Quarantined") else statuses.closed
        detected = (dt.date(2025, 1, 6) + dt.timedelta(days=rng.randrange(0, 330))).isoformat()
        outcomes.append(_Outcome(lot, product, attr, value, deviation_class, disposition, status, detected))
    return outcomes


def _extra_lots(rng: random.Random, prefix: str, count: int, taken: set[str]) -> list[str]:
    lots: list[str] = []
    while len(lots) < count:
        lot = f"LOT-{prefix}{rng.randrange(10000, 99999)}"
        if lot not in taken:
            taken.add(lot)
            lots.append(lot)
    return lots


def _tolerance_fields(attr: _Attribute, value: float) -> dict[str, object]:
    return {
        "tolerance": attr.tolerance,
        "tolerance_low": _json_bound(attr.low),
        "tolerance_high": _json_bound(attr.high),
        "observed_value": attr.observed_text(value),
        "observed_numeric": value,
    }


def _capa_reference(index: int, deviation_class: str) -> str:
    return "Not required" if deviation_class in {"Minor", "None"} else f"CAPA-2025-{30 + index:03d}"


def _deviation_entries(seed: int) -> list[_DeviationEntry]:
    rng = random.Random(f"{seed}:deviation-log")
    taken = {entry.outcome.lot for entry in (*_DEVIATION_ANCHORS, *_SIGNAL_ANCHORS)}
    lots = _extra_lots(rng, "D", _EXTRA_DEVIATIONS, taken)
    statuses = _Statuses(clean="Closed", pending="Open", closed="Closed")
    entries = list(_DEVIATION_ANCHORS)
    for outcome in _simulate(rng, _DEVIATION_ATTRIBUTES, lots, clean_class="Minor", clean_disposition="Released after QA review", statuses=statuses):
        attr = outcome.attribute
        observed = attr.observed_text(outcome.value)
        if outcome.deviation_class == "Minor":
            narrative = (
                f"Result for {outcome.lot} was {observed}, inside the registered tolerance {attr.tolerance}; "
                f"the deviation records that {rng.choice(_MINOR_REASONS)} and had no impact on product quality."
            )
        else:
            narrative = (
                f"Result for {outcome.lot} was {observed}, outside the registered tolerance {attr.tolerance}. "
                "The batch was placed on QA hold and the deviation was raised under SOP-QA-044."
            )
        entries.append(_DeviationEntry(outcome, rng.choice(_PROCESS_STEPS[outcome.product_code]), narrative))
    return entries


def _deviation_log_bytes(seed: int) -> bytes:
    records: list[dict[str, object]] = []
    for index, entry in enumerate(_deviation_entries(seed)):
        outcome = entry.outcome
        notes = (
            "Reporter callback details were pasted into this record in error and must be redacted: "
            + _phi_sentence(seed, entry.phi_slot)
            if entry.phi_slot
            else _NOTE_FILLERS[index % len(_NOTE_FILLERS)]
        )
        records.append(
            {
                "record_id": f"DEV-2025-{101 + index:04d}",
                "data_origin": _DATA_ORIGIN,
                "batch_lot": outcome.lot,
                "product_code": outcome.product_code,
                "product_name": _PRODUCT_NAMES[outcome.product_code],
                "manufacturing_site": _PRODUCT_SITES[outcome.product_code],
                "detected_date": outcome.detected,
                "process_step": entry.process_step,
                "test_parameter": outcome.attribute.label,
                **_tolerance_fields(outcome.attribute, outcome.value),
                "deviation_class": outcome.deviation_class,
                "status": outcome.status,
                "disposition": outcome.disposition,
                "capa_reference": _capa_reference(index, outcome.deviation_class),
                "narrative": entry.narrative,
                "investigator_notes": notes,
            }
        )
    payload = {"synthetic": True, "notice": _SYNTHETIC_NOTICE, "seed": seed, "records": records}
    return (json.dumps(payload, indent=2, ensure_ascii=True) + "\n").encode("ascii")


def _signal_entries(seed: int) -> list[_SignalEntry]:
    rng = random.Random(f"{seed}:safety-signals")
    taken = {entry.outcome.lot for entry in (*_DEVIATION_ANCHORS, *_SIGNAL_ANCHORS)}
    lots = _extra_lots(rng, "E", _EXTRA_SIGNALS, taken)
    statuses = _Statuses(clean="Closed - no signal", pending="Under review", closed="Signal confirmed")
    entries = list(_SIGNAL_ANCHORS)
    for outcome in _simulate(rng, _SIGNAL_ATTRIBUTES, lots, clean_class="None", clean_disposition="Released", statuses=statuses):
        attr = outcome.attribute
        term = rng.choice(_SIGNAL_TERMS)
        serious = rng.random() < 0.25
        cases = rng.randrange(1, 10)
        review = (
            "The lot is inside tolerance and no quality link was found."
            if outcome.deviation_class == "None"
            else "The out-of-tolerance result is under investigation under SOP-QA-044."
        )
        noun = "report was" if cases == 1 else "reports were"
        narrative = (
            f"{cases} {term} {noun} reviewed against {outcome.lot}; {attr.observed_text(outcome.value)} "
            f"against tolerance {attr.tolerance}. {review}"
        )
        entries.append(_SignalEntry(outcome, term, serious, cases, narrative))
    return entries


def _safety_signals_bytes(seed: int) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(_SIGNAL_COLUMNS)
    for index, entry in enumerate(_signal_entries(seed)):
        outcome = entry.outcome
        attr = outcome.attribute
        narrative = entry.narrative
        if entry.phi_slot:
            narrative += " Reporter contact details were entered in error and must be redacted: " + _phi_sentence(seed, entry.phi_slot)
        writer.writerow(
            (
                f"SIG-2025-{index + 1:04d}", _DATA_ORIGIN, outcome.lot, outcome.product_code, entry.term,
                "Y" if entry.serious else "N", entry.cases, attr.label, attr.tolerance, _csv_bound(attr.low),
                _csv_bound(attr.high), attr.observed_text(outcome.value), repr(outcome.value),
                outcome.deviation_class, outcome.disposition, outcome.status, outcome.detected, narrative,
            )
        )
    return buffer.getvalue().encode("ascii")


# ================================================================================ golden queries
_ZELVOTRIN: Final = "PRT-2031-301_zelvotrin_phase3_protocol"
_KORVALEN: Final = "PRT-2032-205_korvalen_phase2_protocol"
_PULMERIX: Final = "PRT-2033-112_pulmerix_phase2b_protocol"
_GLYCENTA: Final = "PRT-2034-410_glycenta_phase3_protocol"
_SOP_PV_014: Final = "SOP-PV-014_case_intake_sae_reporting"
_SOP_PV_021: Final = "SOP-PV-021_drug_interaction_handling"
_SOP_QA_031: Final = "SOP-QA-031_product_complaint_handling"
_SOP_QA_044: Final = "SOP-QA-044_deviation_capa"
_SOP_MI_009: Final = "SOP-MI-009_medical_information_response"
_SOP_RA_002: Final = "SOP-RA-002_regulatory_submission_guideline"
_DEVIATION_STEM: Final = Path(_DEVIATION_LOG_NAME).stem
_SIGNALS_STEM: Final = Path(_SAFETY_SIGNALS_NAME).stem

# (query, expected_doc_stem, expected_substring, filters, kind). Every substring is seed-independent
# anchor text that occurs in exactly one document (exact_code probes may repeat across documents).
_GOLDEN: Final[tuple[tuple[str, str, str, dict[str, str], str], ...]] = (
    ("What is the starting dose and daily schedule of Zelvotrin in the phase 3 oncology study?",
     _ZELVOTRIN, "7.5 mg once daily", {"protocol_id": "PRT-2031-301"}, "dosage_table"),
    ("How is Korvalen up-titrated and what is the target dose?",
     _KORVALEN, "10 mg twice daily", {"protocol_id": "PRT-2032-205"}, "dosage_table"),
    ("Which Pulmerix inhaler strengths are tested in the asthma study and how often are they taken?",
     _PULMERIX, "400 mcg once daily", {"therapeutic_area": "respiratory"}, "dosage_table"),
    ("What weekly Glycenta dose is given during the first four weeks of escalation?",
     _GLYCENTA, "2.5 mg (0.25 mL) once weekly", {}, "dosage_table"),
    ("What happens to Zelvotrin treatment when a subject develops febrile neutropenia?",
     _ZELVOTRIN, "Febrile neutropenia", {"doc_type": "protocol"}, "dosage_table"),
    ("Dose adjustment for Zelvotrin when liver enzymes rise above five times the upper limit of normal",
     _BROCHURE_STEM, "ALT or AST above 5 x ULN", {"doc_type": "investigator_brochure"}, "dosage_table"),
    ("What ECOG performance status is required to enroll in the Zelvotrin phase 3 study?",
     _ZELVOTRIN, "ECOG performance status of 0 or 1", {"protocol_id": "PRT-2031-301"}, "inclusion_exclusion"),
    ("What left ventricular ejection fraction must a subject have to enter the Korvalen trial?",
     _KORVALEN, "Left ventricular ejection fraction of 40% or less", {}, "inclusion_exclusion"),
    ("Which concomitant medicines are barred before the first Zelvotrin dose?",
     _ZELVOTRIN, "inhibitors or inducers within 14 days", {"therapeutic_area": "oncology"}, "inclusion_exclusion"),
    ("What baseline lung function range is required for the inhaled asthma study?",
     _PULMERIX, "FEV1 of 50% to 80% of predicted", {"protocol_id": "PRT-2033-112"}, "inclusion_exclusion"),
    ("Which Glycenta batch had a pH result outside the registered acceptance range?",
     _DEVIATION_STEM, "pH 6.8-7.4", {"doc_type": "batch_deviation_log"}, "batch_tolerance"),
    ("What is the permitted filled volume per unit and was it exceeded?",
     _DEVIATION_STEM, "fill volume 2.45-2.55 mL", {"batch_lot": "LOT-B24401"}, "batch_tolerance"),
    ("What potency specification applies to the lots in the safety signal listing?",
     _SIGNALS_STEM, "potency 95.0-105.0%", {"doc_type": "safety_log"}, "batch_tolerance"),
    ("What dissolution limit applies to Zelvotrin tablets at the 30 minute time point?",
     _DEVIATION_STEM, "dissolution Q >= 80% at 30 min", {}, "batch_tolerance"),
    ("LOT-B24017 deviation record", _DEVIATION_STEM, "LOT-B24017", {}, "exact_code"),
    ("safety signal for lot LOT-C50219", _SIGNALS_STEM, "LOT-C50219", {}, "exact_code"),
    ("PRT-2032-205", _KORVALEN, "PRT-2032-205", {}, "exact_code"),
    ("SOP-QA-044", _SOP_QA_044, "SOP-QA-044", {}, "exact_code"),
    ("How many hours do we have to send a serious adverse event to the sponsor safety desk?",
     _SOP_PV_014, "within 24 hours of awareness", {"doc_type": "sop"}, "sop_timeline"),
    ("By when must a critical deviation investigation be closed?",
     _SOP_QA_044, "within 30 calendar days", {"doc_type": "sop"}, "sop_timeline"),
    ("How long does the standard response letter take for an unsolicited medical information request?",
     _SOP_MI_009, "within 5 business days", {}, "sop_timeline"),
    ("Deadline to submit the development safety update report after the data lock point",
     _SOP_RA_002, "within 60 calendar days of the data lock point", {"therapeutic_area": "cardiology"}, "sop_timeline"),
    ("How fast must a product complaint be acknowledged?",
     _SOP_QA_031, "acknowledged within 2 business days", {}, "sop_timeline"),
    ("Time limit to review a routine drug interaction query from a site",
     _SOP_PV_021, "reviewed within 2 business days", {"doc_type": "sop"}, "sop_timeline"),
    ("reporting deadline for a subject with shortness of breath",
     _SOP_PV_014, "Dyspnea at rest", {}, "synonym"),
    ("participants excluded after a heart attack in the previous three months",
     _KORVALEN, "Myocardial infarction within 90 days", {}, "synonym"),
    ("volunteers with pyrexia are not eligible for the asthma study",
     _PULMERIX, "Fever (oral temperature", {}, "synonym"),
    ("dose reduction for low white blood cell count",
     _ZELVOTRIN, "Neutropenia Grade 3", {}, "synonym"),
    ("how common is hair loss",
     _BROCHURE_STEM, "Alopecia", {}, "synonym"),
    ("what to do about low blood sugar episodes",
     _GLYCENTA, "Hypoglycemia Grade 2", {}, "synonym"),
    ("management of emesis after the weekly injection",
     _GLYCENTA, "Persistent nausea or vomiting", {}, "synonym"),
)


def golden_queries() -> list[dict]:
    """Ground-truth retrieval probes over the generated corpus (valid for every seed).

    Each item is ``{"query", "expected_doc_stem", "expected_substring", "filters", "kind"}`` with ``kind``
    in ``dosage_table, inclusion_exclusion, batch_tolerance, synonym, exact_code, sop_timeline``.
    ``expected_substring`` occurs literally in the raw text of the ``expected_doc_stem`` file. The
    ``synonym`` probes use a term (lay or technical) that never occurs in the corpus, while the evidence
    uses its clinical counterpart, so they can only be satisfied by semantic (dense / hybrid) retrieval.
    A fresh list of fresh dicts is returned on every call.
    """
    return [
        {
            "query": query,
            "expected_doc_stem": stem,
            "expected_substring": substring,
            "filters": dict(filters),
            "kind": kind,
        }
        for query, stem, substring, filters, kind in _GOLDEN
    ]


# ============================================================================= materialization
def _document_artifact(
    stem: str, extension: str, *, title: str, header: str, blocks: Sequence[Block]
) -> _Artifact:
    if extension == ".pdf":
        data = _render_pdf(title=title, running_header=header, blocks=blocks)
    elif extension == ".docx":
        data = _render_docx(title=title, running_header=header, blocks=blocks)
    else:
        raise ValueError(f"unsupported protocol document extension {extension!r}")
    return _Artifact(Stage1Corpus.CLINICAL_PROTOCOLS, f"{stem}{extension}", data)


def _build_artifacts(seed: int) -> list[_Artifact]:
    """Render every corpus file in memory; nothing touches the disk until all of them succeeded."""
    artifacts: list[_Artifact] = []
    for spec in _protocol_specs():
        artifacts.append(
            _document_artifact(
                spec.stem,
                spec.extension,
                title=spec.title,
                header=_running_header(spec),
                blocks=_protocol_blocks(spec, seed),
            )
        )
    artifacts.append(
        _document_artifact(
            _BROCHURE_STEM,
            ".docx",
            title="Investigator's Brochure - Zelvotrin (ZVT-12)",
            header="SYNTHETIC - FICTIONAL DATA | CONFIDENTIAL | ZVT-12 Investigator's Brochure Edition 4.0",
            blocks=_brochure_blocks(seed),
        )
    )
    artifacts.extend(
        (
            _sop_pv_014(seed),
            _sop_pv_021(),
            _sop_qa_031(seed),
            _sop_qa_044(),
            _sop_mi_009(seed),
            _sop_ra_002(),
            _Artifact(Stage1Corpus.SAFETY_LOGS, _DEVIATION_LOG_NAME, _deviation_log_bytes(seed)),
            _Artifact(Stage1Corpus.SAFETY_LOGS, _SAFETY_SIGNALS_NAME, _safety_signals_bytes(seed)),
        )
    )
    return artifacts


def _write_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` via a sibling temp file and ``os.replace`` (no partial files)."""
    temp = path.with_name(f".{path.name}.tmp")
    try:
        temp.write_bytes(data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def materialize_synthetic_corpus(
    dest: Path | str = SYNTHETIC_DIR, *, seed: int = 7, overwrite: bool = True
) -> dict[Stage1Corpus, Path]:
    """Generate the fictional corpus under ``dest`` and return the directory of each corpus.

    ``overwrite=True`` rewrites every generated file; ``overwrite=False`` leaves existing files
    untouched and only creates the missing ones. File names do not depend on ``seed``; files that
    are not part of the corpus are never touched or deleted. Same ``seed`` => byte-identical files.
    """
    _require_seed(seed)
    root = Path(dest)
    artifacts = _build_artifacts(seed)
    directories = {corpus: root / corpus.value for corpus in Stage1Corpus}
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    for artifact in artifacts:
        target = directories[artifact.corpus] / artifact.filename
        if target.exists() and not overwrite:
            skipped += 1
            continue
        _write_atomic(target, artifact.data)
        written += 1
    logger.info("synthetic corpus materialized: seed=%d files_written=%d files_skipped=%d", seed, written, skipped)
    return directories


def corpus_summary(dest: Path | str = SYNTHETIC_DIR) -> dict:
    """Describe the corpus on disk: ``{"root", "corpora": {name: {"files", "bytes", "extensions"}}, "total_files", "total_bytes"}``.

    A missing ``dest`` or corpus directory counts as zero files. Hidden files (leading dot, such as
    in-flight temp files) and sub-directories are ignored.
    """
    root = Path(dest)
    corpora: dict[str, dict[str, object]] = {}
    total_files = total_bytes = 0
    for corpus in Stage1Corpus:
        directory = root / corpus.value
        files = (
            sorted(p for p in directory.iterdir() if p.is_file() and not p.name.startswith("."))
            if directory.is_dir()
            else []
        )
        size = sum(p.stat().st_size for p in files)
        extensions = Counter(p.suffix.lower() for p in files)
        corpora[corpus.value] = {"files": len(files), "bytes": size, "extensions": dict(sorted(extensions.items()))}
        total_files += len(files)
        total_bytes += size
    return {"root": str(root), "corpora": corpora, "total_files": total_files, "total_bytes": total_bytes}
