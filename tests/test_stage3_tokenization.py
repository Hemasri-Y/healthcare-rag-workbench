import pytest
import tiktoken

from src.core.constants import ChunkStrategy, DocType, TokenizerKind
from src.core.schemas import Chunk, DocumentMetadata, TokenizationConfig
from src.rag import stage3_tokenization as s3
from src.rag.stage2_chunking import compute_chunk_hash

TEXT = "Hold Zelvotrin per PRT-2031-301 if the patient has no dyspnea; batch LOT-B24017 pH 6.8-7.4 SOP-PV-014 requires 5 mg."


def _chunk(text: str = TEXT) -> Chunk:
    h = compute_chunk_hash(text)
    return Chunk(chunk_id=f"d::0000::{h[:12]}", chunk_hash=h, doc_id="d", ordinal=0, text=text, strategy=ChunkStrategy.FIXED,
                 metadata=DocumentMetadata(doc_type=DocType.SOP, source_name="d"))


@pytest.mark.parametrize("kind,enc", [(TokenizerKind.TIKTOKEN_CL100K, "cl100k_base"), (TokenizerKind.TIKTOKEN_O200K, "o200k_base")])
def test_tiktoken_counts_match_library(kind, enc):
    tc = s3.tokenize_chunks([_chunk()], TokenizationConfig(tokenizer=kind))[0]
    assert tc.token_count == len(tiktoken.get_encoding(enc).encode(TEXT)) and tc.tokenizer_name == enc and not tc.degraded


def test_dual_representation_always_present():
    for kind in (TokenizerKind.TIKTOKEN_CL100K, TokenizerKind.BIOMEDICAL_PORTER):
        tc = s3.tokenize_chunks([_chunk()], TokenizationConfig(tokenizer=kind))[0]
        assert tc.subword_ids and tc.lexical_tokens and tc.exact_codes


def test_exact_codes_verbatim_and_words_stemmed():
    lex, codes = s3.lexical_tokens(TEXT)
    assert {"PRT-2031-301", "LOT-B24017", "SOP-PV-014"} <= set(codes)
    assert "lot-b24017" in lex and "6.8-7.4" in lex and "5" in lex  # digit-bearing tokens verbatim
    assert any(t.startswith("zelvotrin") for t in lex)  # drug name survives (Porter may trim a suffix)
    assert s3.lexical_tokens("monitoring monitored monitors")[0] == ["monitor"] * 3


def test_negations_survive_and_ordinary_stopwords_go():
    lex, _ = s3.lexical_tokens("Do not administer without consent except as the protocol allows")
    assert {"not", "without", "except"} <= set(lex) and "the" not in lex and "as" not in lex


def test_british_spelling_normalised():
    assert s3.lexical_tokens("dyspnoea")[0] == s3.lexical_tokens("dyspnea")[0]


def test_budget_flag_and_porter_primary_metric():
    cfg = TokenizationConfig(tokenizer=TokenizerKind.TIKTOKEN_CL100K, token_budget=32)
    assert s3.tokenize_chunks([_chunk("word " * 100)], cfg)[0].over_budget
    port = s3.tokenize_chunks([_chunk()], TokenizationConfig(tokenizer=TokenizerKind.BIOMEDICAL_PORTER))[0]
    assert port.token_count == len(port.lexical_tokens) and port.tokenizer_name.endswith("+porter")


def test_empty_text_yields_empty_lists():
    assert s3.lexical_tokens("") == ([], [])


def test_tokenize_query_matches_chunk_side():
    cfg = TokenizationConfig()
    ids, lex = s3.tokenize_query(TEXT, cfg)
    tc = s3.tokenize_chunks([_chunk()], cfg)[0]
    assert ids == tc.subword_ids and lex == tc.lexical_tokens


@pytest.mark.slow
@pytest.mark.parametrize("kind", [TokenizerKind.HF_BGE, TokenizerKind.HF_QWEN])
def test_hf_tokenizers_load_from_local_cache(kind):
    s3.get_tokenizer.cache_clear()
    ad = s3.get_tokenizer(kind)
    assert not ad.degraded and ad.count("shortness of breath") > 0


def test_hf_failure_falls_back_degraded(monkeypatch):
    monkeypatch.setattr(s3, "_load_hf", lambda _m: None)
    s3.get_tokenizer.cache_clear()
    try:
        tc = s3.tokenize_chunks([_chunk()], TokenizationConfig(tokenizer=TokenizerKind.HF_QWEN))[0]
        assert tc.degraded and tc.tokenizer_name == "cl100k_base"
    finally:
        s3.get_tokenizer.cache_clear()
