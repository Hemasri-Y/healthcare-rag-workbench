import hashlib
from pathlib import Path

import pytest

from src.core.constants import BATCH_LOT_RE, PROTOCOL_ID_RE, DocType, Stage1Corpus
from src.core.phi import contains_phi
from src.core.synthetic_phi import fake_phi_bundle
from src.rag.corpus import corpus_summary, golden_queries, materialize_synthetic_corpus
from src.rag.stage1_ingest import ingest_corpus, ingest_file


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    d = tmp_path_factory.mktemp("corp")
    return d, materialize_synthetic_corpus(d)


@pytest.fixture(scope="module")
def docs(corpus):
    return {c: ingest_corpus(c, p) for c, p in corpus[1].items()}


def _digest(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file() and p.suffix in {".md", ".json", ".csv"}}


def test_generation_is_deterministic_per_seed(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    materialize_synthetic_corpus(a, seed=7)
    materialize_synthetic_corpus(b, seed=7)
    assert _digest(a) == _digest(b) and _digest(a)


def test_corpus_shape_and_summary(corpus):
    d, dirs = corpus
    exts = {c: {p.suffix for p in dirs[c].iterdir()} for c in Stage1Corpus}
    assert {".pdf", ".docx"} <= exts[Stage1Corpus.CLINICAL_PROTOCOLS] and exts[Stage1Corpus.SOP_VAULT] == {".md"} and {".json", ".csv"} <= exts[Stage1Corpus.SAFETY_LOGS]
    assert corpus_summary(d)


def test_ingest_redacts_all_phi_and_counts_only(docs):
    every = [d for ds in docs.values() for d in ds]
    assert sum(d.redaction.total for d in every) > 20
    assert not any(contains_phi(d.text) for d in every)
    blob = " ".join(d.text for d in every) + " ".join(str(d.redaction.counts) for d in every)
    for n in range(0, 40):
        assert all(v.split(": ")[-1] not in blob for v in fake_phi_bundle(n).values())


def test_pdf_boilerplate_stripped_and_tables_kept(corpus, docs):
    pdf_paths = sorted(corpus[1][Stage1Corpus.CLINICAL_PROTOCOLS].glob("*.pdf"))
    pdfs = [d for p in pdf_paths for d in ingest_file(p, Stage1Corpus.CLINICAL_PROTOCOLS)]
    assert len(pdfs) >= 2 and all(d.stripped_boilerplate_lines > 0 and d.metadata.doc_type is DocType.PROTOCOL for d in pdfs)
    assert not any("Page " in ln and " of " in ln for d in pdfs for ln in d.text.splitlines())
    assert any("|" in d.text for d in docs[Stage1Corpus.CLINICAL_PROTOCOLS])  # docx/pdf tables stay pipe-delimited


def test_metadata_extracted_from_redacted_text(docs):
    prot = [d for d in docs[Stage1Corpus.CLINICAL_PROTOCOLS] if d.metadata.protocol_id]
    assert prot and all(PROTOCOL_ID_RE.fullmatch(d.metadata.protocol_id) for d in prot)
    logs = docs[Stage1Corpus.SAFETY_LOGS]
    assert len(logs) >= 12 and all(BATCH_LOT_RE.fullmatch(d.metadata.batch_lot) for d in logs if d.metadata.batch_lot) and any(d.metadata.batch_lot for d in logs)
    assert all(d.metadata.effective_date is None or len(d.metadata.effective_date) == 10 for d in docs[Stage1Corpus.SOP_VAULT])
    assert any(d.metadata.therapeutic_area for ds in docs.values() for d in ds)


def test_every_golden_query_is_answerable_from_ingested_text(docs):
    gold = golden_queries()
    assert len(gold) >= 12 and {"synonym", "exact_code"} <= {g["kind"] for g in gold}
    texts = [(d.doc_id, d.text) for ds in docs.values() for d in ds]
    for g in gold:
        assert any(g["expected_doc_stem"] in did and g["expected_substring"] in t for did, t in texts), g["query"]


def test_edge_cases(tmp_path, corpus):
    assert ingest_corpus(Stage1Corpus.SOP_VAULT, tmp_path / "missing") == [] and ingest_corpus(Stage1Corpus.SOP_VAULT, tmp_path) == []
    bad = tmp_path / "note.xyz"
    bad.write_text("x")
    with pytest.raises(ValueError):
        ingest_file(bad, Stage1Corpus.SOP_VAULT)
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4 not really a pdf")
    assert ingest_corpus(Stage1Corpus.CLINICAL_PROTOCOLS, tmp_path) == []  # corrupt file skipped, no crash
