import pytest

from src.core.constants import ChunkStrategy, Stage1Corpus
from src.core.schemas import ChunkingConfig, DocumentMetadata, NormalizedDocument
from src.rag.corpus import materialize_synthetic_corpus
from src.rag.stage1_ingest import ingest_corpus
from src.rag.stage2_chunking import (
    chunk_document, chunk_documents, compute_chunk_hash, detect_protected_blocks, validate_chunks,
)

ALL = list(ChunkStrategy)
TABLE = "| Dose level | Dose | Frequency |\n| --- | --- | --- |\n" + "\n".join(f"| L{i} | {i*5} mg | once daily |" for i in range(1, 9))


def _doc(text: str, doc_id: str = "d1") -> NormalizedDocument:
    from src.core.constants import Stage1Corpus as C, DocType
    return NormalizedDocument(doc_id=doc_id, corpus=C.SOP_VAULT, text=text, metadata=DocumentMetadata(doc_type=DocType.SOP, source_name=doc_id))


def _long(n: int = 120) -> str:
    return " ".join(f"Sentence {i} describes the clinical monitoring requirement for subjects." for i in range(n))


@pytest.fixture(scope="module")
def corpus_docs(tmp_path_factory):
    d = tmp_path_factory.mktemp("corp")
    dirs = materialize_synthetic_corpus(d)
    return [x for c, p in dirs.items() for x in ingest_corpus(c, p)]


@pytest.mark.parametrize("strategy", ALL)
def test_invariants_hold_on_real_corpus(strategy, corpus_docs):
    cfg = ChunkingConfig(strategy=strategy)
    docs = [d for d in corpus_docs if len(d.text) > 50]
    chunks = chunk_documents(docs, cfg)
    assert chunks and validate_chunks(chunks, cfg) == []
    by_doc = {d.doc_id: d for d in docs}
    for c in chunks:  # exact contiguous slices with accurate offsets
        assert by_doc[c.doc_id].text[c.start_char : c.end_char] == c.text
        assert c.chunk_hash == compute_chunk_hash(c.text)


@pytest.mark.parametrize("strategy", ALL)
def test_deterministic(strategy, corpus_docs):
    cfg = ChunkingConfig(strategy=strategy)
    a = [c.chunk_id for c in chunk_documents(corpus_docs, cfg)]
    assert a == [c.chunk_id for c in chunk_documents(corpus_docs, cfg)]


def test_hash_independent_of_doc_id_and_whitespace():
    assert compute_chunk_hash("a  b\n c") == compute_chunk_hash("a b c")
    h1 = chunk_document(_doc("Alpha beta gamma.", "x"), ChunkingConfig())[0].chunk_hash
    assert h1 == chunk_document(_doc("Alpha beta gamma.", "y"), ChunkingConfig())[0].chunk_hash


def test_fixed_overlap_is_in_band_and_windows_cover_text():
    text = _long()
    cfg = ChunkingConfig(strategy=ChunkStrategy.FIXED)
    chunks = chunk_document(_doc(text), cfg)
    assert len(chunks) > 2
    assert chunks[0].overlap_tokens == 0
    assert all(52 <= c.overlap_tokens <= 78 for c in chunks[1:])  # 10-15% of 512 (+/- tokeniser rounding)
    assert chunks[0].start_char == 0 and chunks[-1].end_char == len(text)
    assert validate_chunks(chunks, cfg) == []


def test_validate_chunks_detects_tampering():
    cfg = ChunkingConfig()
    chunks = chunk_document(_doc(_long()), cfg)
    bad = chunks[1].model_copy(update={"overlap_tokens": 5})
    assert any("overlap" in p for p in validate_chunks([chunks[0], bad], cfg))
    assert any("hash" in p for p in validate_chunks([chunks[0].model_copy(update={"text": "tampered"})], cfg))


@pytest.mark.parametrize("strategy", ALL)
def test_table_rows_never_split(strategy):
    text = _long(40) + "\n\n" + TABLE + "\n\n" + _long(60)
    chunks = chunk_document(_doc(text), ChunkingConfig(strategy=strategy, chunk_tokens=128, overlap_tokens=16))
    rows = [r for r in TABLE.split("\n")]
    homes = {i for i, c in enumerate(chunks) for r in rows if r in c.text}
    owner = [i for i, c in enumerate(chunks) if all(r in c.text for r in rows)]
    assert owner, "table rows must all land together in one chunk"
    assert any(chunks[i].contains_table for i in owner) and homes


def test_oversize_protected_block_becomes_single_chunk():
    big = "| a | b |\n" + "\n".join(f"| row{i} | value number {i} with extra words |" for i in range(200))
    chunks = chunk_document(_doc(big), ChunkingConfig(chunk_tokens=128, overlap_tokens=16))
    assert len(chunks) == 1 and chunks[0].contains_table and chunks[0].token_count > 128


def test_criteria_block_is_protected():
    text = "INCLUSION CRITERIA\n- Age 18 or older\n- ECOG 0-1\n- Adequate organ function\n\nOther prose here."
    kinds = [k for *_, k in detect_protected_blocks(text)]
    assert "criteria" in kinds


def test_recursive_records_section_titles(corpus_docs):
    cfg = ChunkingConfig(strategy=ChunkStrategy.RECURSIVE_SECTION)
    chunks = chunk_documents([d for d in corpus_docs if d.corpus is Stage1Corpus.SOP_VAULT], cfg)
    assert any(c.section_title for c in chunks)


def test_semantic_respects_size_limits():
    cfg = ChunkingConfig(strategy=ChunkStrategy.SEMANTIC, chunk_tokens=128, overlap_tokens=16)
    topic_a = " ".join("Neutropenia grade three requires dose interruption and weekly blood counts." for _ in range(25))
    topic_b = " ".join("Lyophilised vials are stored at two to eight degrees with excursion limits." for _ in range(25))
    chunks = chunk_document(_doc(topic_a + " " + topic_b), cfg)
    assert len(chunks) >= 2 and validate_chunks(chunks, cfg) == []


@pytest.mark.parametrize("strategy", ALL)
def test_empty_and_whitespace(strategy):
    cfg = ChunkingConfig(strategy=strategy)
    assert chunk_document(_doc(""), cfg) == [] and chunk_document(_doc(" \n\t "), cfg) == []


def test_unicode_safe():
    chunks = chunk_document(_doc("Patiënt dosis ≥ 5 mg — 患者 médicament " * 200), ChunkingConfig())
    assert chunks and all(c.text for c in chunks)
