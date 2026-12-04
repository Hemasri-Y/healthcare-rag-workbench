from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.core.constants import ChunkStrategy, EmbeddingKind, IndexKind, Stage1Corpus, TokenizerKind, VectorStoreKind
from src.core.synthetic_phi import fake_openrouter_key
from src.ui import helpers as ui

ROOT = Path(__file__).resolve().parents[1]
KEY_LABEL = "OpenRouter API key"


def _app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()


def test_app_loads_with_four_tabs_and_no_exception():
    at = _app()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Triage & Grounded RAG Chat", "6-Stage X-Ray Inspector", "Code-Review & Debug Console", "Hooks & Governance Log"]


def test_key_input_is_masked_and_no_key_halts_chat():
    at = _app()
    key_input = next(w for w in at.sidebar.text_input if w.label == KEY_LABEL)
    assert key_input.proto.type == 1  # PASSWORD
    assert any("No API key" in w.value for w in at.sidebar.warning)
    assert at.chat_input[0].disabled  # no key => no way to submit => no LLM call possible


def test_key_lives_in_session_state_only_and_never_reaches_disk_or_page():
    canary = fake_openrouter_key(12)
    at = _app()
    next(w for w in at.sidebar.text_input if w.label == KEY_LABEL).set_value(canary).run()
    assert at.session_state["openrouter_api_key"] == canary and not at.chat_input[0].disabled
    rendered = " ".join(str(getattr(e, "value", "")) for e in [*at.markdown, *at.warning, *at.info, *at.success, *at.error, *at.caption])
    assert canary not in rendered
    for folder in ("logs", "storage"):
        for f in (ROOT / folder).rglob("*") if (ROOT / folder).exists() else []:
            if f.is_file() and f.stat().st_size < 5_000_000:
                assert canary.encode() not in f.read_bytes(), f
    next(b for b in at.sidebar.button if b.label == "Clear key").click().run()
    assert at.session_state["openrouter_api_key"] == "" and at.chat_input[0].disabled


def test_all_sidebar_stage_selectors_present():
    labels = [s.label for s in AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run().sidebar.selectbox]
    for stage in ("Stage 2", "Stage 3", "Stage 4", "Stage 5", "Stage 6"):
        assert any(stage in lbl for lbl in labels), stage


@pytest.mark.parametrize("a,b", [(ChunkStrategy.FIXED, ChunkStrategy.SEMANTIC), (TokenizerKind.TIKTOKEN_CL100K, TokenizerKind.BIOMEDICAL_PORTER),
                                 (EmbeddingKind.LOCAL_BGE, EmbeddingKind.HYBRID_BM25_BGE), (IndexKind.FLAT_IP, IndexKind.HYBRID_RRF),
                                 (VectorStoreKind.FAISS_SQLITE, VectorStoreKind.QDRANT)])
def test_two_options_per_stage_build_valid_configs(a, b):
    base = dict(corpora=list(Stage1Corpus), chunking=ChunkStrategy.FIXED, tokenizer=TokenizerKind.TIKTOKEN_CL100K, embedding=EmbeddingKind.LOCAL_BGE,
                index=IndexKind.HNSW, store=VectorStoreKind.FAISS_SQLITE, ef_search=64, top_k=5, threshold=0.40)
    field = {ChunkStrategy: "chunking", TokenizerKind: "tokenizer", EmbeddingKind: "embedding", IndexKind: "index", VectorStoreKind: "store"}[type(a)]
    for opt in (a, b):
        cfg, err = ui.build_pipeline_config(**{**base, field: opt})
        assert err is None and cfg is not None


def test_invalid_config_is_a_friendly_message_not_an_exception():
    base = dict(corpora=list(Stage1Corpus), chunking=ChunkStrategy.FIXED, tokenizer=TokenizerKind.TIKTOKEN_CL100K, embedding=EmbeddingKind.LOCAL_BGE,
                index=IndexKind.HNSW, store=VectorStoreKind.FAISS_SQLITE, ef_search=64, top_k=5)
    cfg, err = ui.build_pipeline_config(**base, threshold=0.40, overlap_tokens=10)
    assert cfg is None and "overlap" in err
    cfg, err = ui.build_pipeline_config(**base, threshold=0.10)
    assert cfg is None and "0.4" in err


def test_filter_validation_and_model_resolution():
    flt, err = ui.build_filter("Oncology", "sop", "lot-b24017", "prt-2031-301")
    assert err is None and flt.as_dict() == {"therapeutic_area": "oncology", "doc_type": "sop", "batch_lot": "LOT-B24017", "protocol_id": "PRT-2031-301"}
    assert ui.build_filter("", "", "lot 12", "")[1] and ui.build_filter("", "", "", "")[0].is_empty()
    assert ui.resolve_model(ui.CUSTOM_MODEL, " my/model ") == "my/model" and ui.resolve_model("a/b", "ignored") == "a/b"
