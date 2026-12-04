"""Tests for src.core.phi: coverage of every PHI family, counts-only reports, idempotence and false positives.

All PHI-shaped values are built at runtime from src.core.synthetic_phi (contract section 0): this file
contains no PHI literals.
"""

from __future__ import annotations

import re
import time

import pytest

from src.core import synthetic_phi as sp
from src.core.constants import (
    BATCH_LOT_RE,
    PRODUCT_CODE_RE,
    PROTOCOL_ID_RE,
    SOP_ID_RE,
)
from src.core.phi import PHI_PATTERNS, PHI_TYPES, contains_phi, redact_phi
from src.core.schemas import RedactionReport

N_RANGE = range(25)


def placeholder(phi_type: str) -> str:
    return f"[REDACTED_{phi_type}]"


def join(*parts: str) -> str:
    """Assemble a value from fragments so that no PHI-shaped literal appears in this source file."""
    return "".join(parts)


def digits_of(value: str) -> list[str]:
    return re.findall(r"\d+", value)


def raw_tokens(n: int) -> list[str]:
    """Substrings that must never survive redaction of ``fake_phi_bundle(n)``."""
    bundle = sp.fake_phi_bundle(n)
    first, last = sp.fake_name(n).split()
    return [
        *bundle.values(),
        first,
        last,
        bundle["SSN"],
        digits_of(bundle["MRN"])[0],
        digits_of(bundle["PATIENT_ID"])[0],
        bundle["EMAIL"].split("@")[0],
        bundle["ADDRESS"],
    ]


# ----------------------------------------------------------------------------------------------- contract
def test_phi_types_and_patterns_are_exactly_the_contract_set() -> None:
    assert PHI_TYPES == ("SSN", "MRN", "PATIENT_ID", "PHONE", "EMAIL", "DOB", "PERSON_NAME", "ADDRESS")
    assert tuple(PHI_PATTERNS) == PHI_TYPES
    assert all(isinstance(p, re.Pattern) for p in PHI_PATTERNS.values())


@pytest.mark.parametrize("n", N_RANGE)
def test_every_pattern_matches_its_own_family_value_completely(n: int) -> None:
    for phi_type, value in sp.fake_phi_bundle(n).items():
        match = PHI_PATTERNS[phi_type].fullmatch(value)
        assert match is not None, f"{phi_type} pattern does not cover its synthetic value for n={n}"


# ------------------------------------------------------------------------------------- every family, n=0..24
@pytest.mark.parametrize("n", N_RANGE)
def test_each_family_in_bundle_is_redacted_to_its_own_placeholder(n: int) -> None:
    for phi_type, value in sp.fake_phi_bundle(n).items():
        redacted, report = redact_phi(f"Before {value} after.")
        assert redacted == f"Before {placeholder(phi_type)} after."
        assert report.counts == {phi_type: 1}
        assert contains_phi(f"Before {value} after.")


@pytest.mark.parametrize("n", N_RANGE)
def test_phi_laden_sentence_loses_every_value_and_counts_each_family_once(n: int) -> None:
    sentence = sp.phi_laden_sentence(n)
    redacted, report = redact_phi(sentence)
    for token in raw_tokens(n):
        assert token not in redacted, f"leaked {token!r}"
    assert report.counts == {phi_type: 1 for phi_type in PHI_TYPES}
    assert report.total == len(PHI_TYPES)
    for phi_type in PHI_TYPES:
        assert redacted.count(placeholder(phi_type)) == 1


@pytest.mark.parametrize("n", N_RANGE)
def test_whole_bundle_in_one_text_is_redacted(n: int) -> None:
    text = "\n".join(f"{key}: {value}" if key == "PHONE" else value for key, value in sp.fake_phi_bundle(n).items())
    redacted, report = redact_phi(text)
    assert report.counts == {phi_type: 1 for phi_type in PHI_TYPES}
    for token in raw_tokens(n):
        assert token not in redacted


# ------------------------------------------------------------------------------------------- report is counts-only
@pytest.mark.parametrize("n", [0, 7, 24])
def test_report_contains_counts_only_never_values(n: int) -> None:
    _, report = redact_phi(sp.phi_laden_sentence(n))
    assert isinstance(report, RedactionReport)
    assert set(report.counts) <= set(PHI_TYPES)
    assert all(isinstance(count, int) and count > 0 for count in report.counts.values())
    serialised = report.model_dump_json() + repr(report) + str(report.counts)
    for token in raw_tokens(n):
        assert token not in serialised


def test_report_is_empty_and_text_untouched_when_no_phi() -> None:
    text = "Administer 5 mg of ZVT-12 per PRT-2031-301."
    redacted, report = redact_phi(text)
    assert redacted == text
    assert report.counts == {}
    assert report.total == 0
    assert not contains_phi(text)


def test_empty_string_roundtrips() -> None:
    assert redact_phi("") == ("", RedactionReport())
    assert not contains_phi("")


def test_counts_accumulate_per_occurrence_and_follow_phi_types_order() -> None:
    emails = [sp.fake_email(i) for i in range(3)]
    text = f"{emails[0]}; {sp.fake_ssn(1)}; {emails[1]}; {sp.fake_ssn(2)}; {emails[2]}"
    redacted, report = redact_phi(text)
    assert report.counts == {"SSN": 2, "EMAIL": 3}
    assert list(report.counts) == ["SSN", "EMAIL"]
    assert redacted == "; ".join(
        [placeholder("EMAIL"), placeholder("SSN"), placeholder("EMAIL"), placeholder("SSN"), placeholder("EMAIL")]
    )


# ------------------------------------------------------------------------------------------------- idempotence
@pytest.mark.parametrize("n", N_RANGE)
def test_redaction_is_idempotent(n: int) -> None:
    once, _ = redact_phi(sp.phi_laden_sentence(n))
    twice, report_twice = redact_phi(once)
    assert twice == once
    assert report_twice.total == 0
    assert not contains_phi(once)


@pytest.mark.parametrize("n", [0, 3, 11])
def test_idempotent_on_mixed_documents(n: int) -> None:
    text = (
        f"SOP-PV-014 applies to LOT-B24017.\n{sp.phi_laden_sentence(n)}\n"
        f"Dose 5 mg; pH 6.8-7.4; Effective Date: 2031-03-04.\n{sp.fake_phi_bundle(n)['PERSON_NAME']} again."
    )
    once, _ = redact_phi(text)
    assert redact_phi(once)[0] == once


def test_redaction_is_deterministic() -> None:
    text = sp.phi_laden_sentence(5) * 3
    assert redact_phi(text) == redact_phi(text)


# ------------------------------------------------------------------------- structure: newlines never change
@pytest.mark.parametrize("n", [0, 1, 9, 24])
def test_redaction_preserves_line_structure(n: int) -> None:
    bundle = sp.fake_phi_bundle(n)
    text = "\n".join([bundle["PERSON_NAME"], "", bundle["DOB"], bundle["MRN"], "x", bundle["ADDRESS"], bundle["PHONE"]])
    redacted, _ = redact_phi(text)
    assert redacted.count("\n") == text.count("\n")
    assert len(redacted.split("\n")) == len(text.split("\n"))


def test_labels_never_reach_across_a_line_break() -> None:
    first, last = sp.fake_name(4).split()
    text = join("Patient", ":\n", first, " ", last)
    assert redact_phi(text)[0] == text  # the label and the name sit on different lines
    broken_dob = join("DOB", ":\n", "-".join(["1950", "03", "04"]))
    assert redact_phi(broken_dob)[0] == broken_dob


# ---------------------------------------------------------------- non-PHI identifiers and measurements stay intact
BENIGN_TEXTS = [
    "Protocol PRT-2031-301 enrols adults.",
    "Follow SOP-PV-014 and SOP-QA-102 for SAE reporting.",
    "Batch LOT-B24017 and LOT-C2401812 were released; retain LOT-A99999.",
    "Product ZVT-12 and ZVT-120 are supplied as 5 mg tablets.",
    "Administer 5 mg orally twice daily; 2.5 mL by infusion; 0.5 mg/kg; 10 mcg/m2; 100 IU.",
    "Titrate 100 mg, 250 mg, 500 mg then 1000 mg every 12 hours.",
    "Acceptable range pH 6.8-7.4; potency 95.0-105.0%; osmolality 280-320 mOsm/kg.",
    "Effective Date: 2031-03-04. Effective: 2031-03-04. Revised 2031-11-30.",
    "This version is effective March 4, 2031 and supersedes 4 February 2031.",
    "Timelines: 7 days for fatal events, 15 days for serious events; 24 h for urgent safety measures.",
    "Cycle 1 Day 1 Chest CT scan; 12 Lead ECG; 21 CFR Part 11 Audit Trail; 14 Dr. reviewed the case.",
    "Grade 3 neutropenia (ANC < 1.0 x 10^9/L) requires dose reduction to 2.5 mg QD.",
    "Patient Safety Monitor reviews outcomes; patient population is adults; patient identification is coded.",
    "SSN fields must be removed; MRN numbers must not be recorded; DOB is collected as year only.",
    "Version 2.1, Section 3.4, timestamp 2031-03-04T10:00:00Z, n=250, 1,000 participants, 3 x 5 mg.",
    "Phone number fields are blank in the template; contact the Medical Information team via SOP-MI-007.",
    "Inclusion criteria: 1. Age >= 18 years 2. ECOG 0-1 3. ANC >= 1500 per microlitre.",
    "Lot numbers 24017, 24018 and 24019 were reviewed on 2031-01-02 by QA (ext. 4417).",
]


@pytest.mark.parametrize("text", BENIGN_TEXTS)
def test_no_false_positives_on_clinical_identifiers_dosages_and_dates(text: str) -> None:
    redacted, report = redact_phi(text)
    assert redacted == text
    assert report.total == 0
    assert not contains_phi(text)


def test_identifier_regex_constants_never_overlap_redacted_spans() -> None:
    text = "PRT-2031-301 SOP-PV-014 LOT-B24017 ZVT-12 " + sp.phi_laden_sentence(2)
    redacted, _ = redact_phi(text)
    for regex in (PROTOCOL_ID_RE, SOP_ID_RE, BATCH_LOT_RE, PRODUCT_CODE_RE):
        assert regex.search(redacted), f"{regex.pattern} lost from redacted text"


def test_dash_separated_dose_ladder_is_not_a_phone_number() -> None:
    ladder = "-".join(["100", "200", "1000"])
    for unit in ("mg", "mcg", "mL", "%", "IU"):
        text = f"Dose ladder {ladder} {unit} across cohorts."
        assert redact_phi(text)[0] == text


def test_phi_next_to_identifiers_redacts_only_the_phi() -> None:
    bundle = sp.fake_phi_bundle(6)
    text = f"LOT-B24017 {bundle['SSN']} PRT-2031-301 {bundle['EMAIL']} ZVT-12"
    assert redact_phi(text)[0] == f"LOT-B24017 {placeholder('SSN')} PRT-2031-301 {placeholder('EMAIL')} ZVT-12"


# ----------------------------------------------------------------------------------------- family variants
def phone_forms(n: int) -> list[str]:
    area, exchange, line = digits_of(sp.fake_phone(n))
    return [
        f"{area}-{exchange}-{line}",
        f"{area}.{exchange}.{line}",
        f"1-{area}-{exchange}-{line}",
        f"+1 ({area}) {exchange}-{line}",
        f"+1 {area} {exchange} {line}",
        f"({area}){exchange}-{line}",
    ]


@pytest.mark.parametrize("n", [0, 5, 13])
def test_phone_formats(n: int) -> None:
    for form in phone_forms(n):
        redacted, report = redact_phi(f"Call {form} today")
        assert redacted == f"Call {placeholder('PHONE')} today", form
        assert report.counts == {"PHONE": 1}


def test_labelled_short_phone() -> None:
    _, exchange, line = digits_of(sp.fake_phone(2))
    redacted, report = redact_phi(join("Tel", ": ", exchange, "-", line))
    assert redacted == placeholder("PHONE")
    assert report.counts == {"PHONE": 1}


@pytest.mark.parametrize("n", [0, 8, 19])
def test_ssn_variants(n: int) -> None:
    ssn = sp.fake_ssn(n)
    compact = ssn.replace("-", "")
    for text, expected in [
        (join("SSN", ": ", compact), placeholder("SSN")),
        (join("ssn ", ssn.replace("-", " ")), placeholder("SSN")),
        (join("Social Security Number", ": ", ssn), placeholder("SSN")),
        (f"id {ssn}.", f"id {placeholder('SSN')}."),
    ]:
        redacted, report = redact_phi(text)
        assert redacted == expected
        assert report.counts == {"SSN": 1}


@pytest.mark.parametrize("n", [0, 8, 19])
def test_mrn_variants(n: int) -> None:
    number = digits_of(sp.fake_mrn(n))[0]
    for text in (join("MRN", " ", number), join("mrn", "#", number), join("Medical Record Number", ": ", number)):
        redacted, report = redact_phi(f"[{text}]")
        assert redacted == f"[{placeholder('MRN')}]"
        assert report.counts == {"MRN": 1}


@pytest.mark.parametrize("n", [0, 8, 19])
def test_patient_id_variants(n: int) -> None:
    patient_id = sp.fake_patient_id(n)
    number = digits_of(patient_id)[0]
    for text, expected in [
        (join("Patient ID", ": ", patient_id), placeholder("PATIENT_ID")),
        (join("patient_id", ": ", number), placeholder("PATIENT_ID")),
        (f"enrolled ({patient_id}).", f"enrolled ({placeholder('PATIENT_ID')})."),
    ]:
        redacted, report = redact_phi(text)
        assert redacted == expected
        assert report.counts == {"PATIENT_ID": 1}


def test_short_patient_numbers_without_a_value_are_not_ids() -> None:
    for text in ("patient number 5 of the cohort", join("Patient ID", ": ", "______"), "the PT-INR was reviewed"):
        assert redact_phi(text)[0] == text


@pytest.mark.parametrize("n", [0, 8, 19])
def test_dob_variants_require_a_birth_label(n: int) -> None:
    month, day, year = (int(part) for part in digits_of(sp.fake_dob(n)))
    month_name = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
                  "October", "November", "December"][month - 1]
    forms = [
        join("DOB", ": ", f"{month:02d}/{day:02d}/{year}"),
        join("dob", " ", f"{year}-{month:02d}-{day:02d}"),
        join("Date of Birth", ": ", f"{month_name} {day}, {year}"),
        join("birth_date", "=", f"{day} {month_name} {year}"),
        join("patient_dob", ": ", f"{month:02d}.{day:02d}.{year}"),
    ]
    for form in forms:
        redacted, report = redact_phi(f"Subject ({form}) enrolled")
        assert placeholder("DOB") in redacted, form
        assert report.counts == {"DOB": 1}, form
        assert str(year) not in redacted
    unlabelled = f"Effective Date: {year}-{month:02d}-{day:02d}; approved {month_name} {day}, {year}."
    assert redact_phi(unlabelled)[0] == unlabelled


@pytest.mark.parametrize("n", [0, 8, 19])
def test_person_name_variants_and_propagation(n: int) -> None:
    first, last = sp.fake_name(n).split()
    labelled = join("Patient", ": ", first, " ", last)
    text = f"{labelled} was seen on site. Later {first} {last} reported nausea; {first} alone stays."
    redacted, report = redact_phi(text)
    assert redacted == (
        f"{placeholder('PERSON_NAME')} was seen on site. Later {placeholder('PERSON_NAME')} reported nausea;"
        f" {first} alone stays."
    )
    assert report.counts == {"PERSON_NAME": 2}
    assert redact_phi(join("patient_name", ": ", first, " ", last))[0] == placeholder("PERSON_NAME")
    assert redact_phi(join("Subject Name", ": ", last))[0] == placeholder("PERSON_NAME")
    assert redact_phi(join("Patient", ": ", last, ", ", first, " noted"))[0] == f"{placeholder('PERSON_NAME')} noted"
    assert redact_phi(join("Ms", ". ", last, " called"))[0] == f"{placeholder('PERSON_NAME')} called"


def test_names_without_a_patient_label_are_not_touched() -> None:
    first, last = sp.fake_name(1).split()
    text = f"Principal investigator {first} {last} signed; outpatient{':'} {first} {last}."
    assert redact_phi(text)[0] == text


@pytest.mark.parametrize(
    "tail",
    ["Population Characteristics", "NOT EVALUABLE", "Safety Set", "Informed Consent Form", "Unknown", "Male"],
)
def test_clinical_words_after_a_patient_label_are_not_names(tail: str) -> None:
    text = join("Patient", ": ", tail, " recorded at screening")
    assert redact_phi(text)[0] == text


def test_bare_patient_label_needs_two_name_tokens() -> None:
    first, _ = sp.fake_name(3).split()
    text = join("Patient", ": ", first, " was seen")
    assert redact_phi(text)[0] == text


@pytest.mark.parametrize("n", [0, 8, 19])
def test_address_variants(n: int) -> None:
    street = sp.fake_address(n)
    city_zip = join(", ", "Springfield", ", ", "IL", " ", "62704")
    for text, expected in [
        (f"lives at {street}.", f"lives at {placeholder('ADDRESS')}."),
        (f"{street}{city_zip}", placeholder("ADDRESS")),
        (f"{street}, Apt 4B, reachable", f"{placeholder('ADDRESS')}, reachable"),
        (join("P.O. Box", " ", "4471"), placeholder("ADDRESS")),
    ]:
        redacted, report = redact_phi(text)
        assert redacted == expected
        assert report.counts == {"ADDRESS": 1}


@pytest.mark.parametrize("n", [0, 8, 19])
def test_email_variants(n: int) -> None:
    email = sp.fake_email(n)
    for text, expected in [
        (email.upper(), placeholder("EMAIL")),
        (f"<{email}>", f"<{placeholder('EMAIL')}>"),
        (join("first.last+tag", "@", "sub.example.invalid", "."), f"{placeholder('EMAIL')}."),
    ]:
        assert redact_phi(text)[0] == expected
    assert redact_phi(join("user", "@", "localhost"))[0] == join("user", "@", "localhost")


# ----------------------------------------------------------------------- overlap resolution / specificity
def test_longer_labelled_match_wins_over_inner_bare_match() -> None:
    patient_id = sp.fake_patient_id(0)
    redacted, report = redact_phi(join("Patient ID", ": ", patient_id))
    assert redacted == placeholder("PATIENT_ID")
    assert report.counts == {"PATIENT_ID": 1}


def test_adjacent_phi_values_do_not_merge_or_overlap() -> None:
    bundle = sp.fake_phi_bundle(3)
    text = f"{bundle['SSN']},{bundle['PATIENT_ID']},{bundle['EMAIL']}"
    assert redact_phi(text)[0] == f"{placeholder('SSN')},{placeholder('PATIENT_ID')},{placeholder('EMAIL')}"


# -------------------------------------------------------------------------------- contains_phi consistency
@pytest.mark.parametrize("text", [*BENIGN_TEXTS, *(sp.phi_laden_sentence(n) for n in range(6)), "", "plain words"])
def test_contains_phi_agrees_with_the_report(text: str) -> None:
    assert contains_phi(text) == (redact_phi(text)[1].total > 0)


# ------------------------------------------------------------------------------------------- robustness
@pytest.mark.parametrize(
    "payload",
    [
        join("Patient", ":", " Abc" * 20000),
        "A " * 50000,
        "1 " * 50000,
        "a" * 100000,
        "1" * 100000,
        "(" * 50000,
        "1 Abc " * 20000,
        "x@" * 30000,
        "PT-" * 30000,
        "DOB" + " " * 50000,
        "SSN" + " " * 50000,
        "Phone" + " " * 50000,
        "MRN" + " " * 50000 + "x",
        sp.fake_address(1) + ", Apt" + " " * 50000,
        join("Patient", ":") + " " * 50000,
        "SSN " * 20000,
        "DOB " * 20000,
        "tel " * 20000,
        "1 Abc " * 30000 + "Street",
    ],
)
def test_adversarial_inputs_finish_quickly(payload: str) -> None:
    started = time.perf_counter()
    redact_phi(payload)
    assert time.perf_counter() - started < 5.0
