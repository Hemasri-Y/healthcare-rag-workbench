"""Stage 3 — tokenization & lexical prep: dual representation per chunk.

Dense side: subword ids + token-budget accounting (tiktoken or HuggingFace subword).
Sparse side: Porter-stemmed, stopword-filtered tokens; drug/lot/protocol codes stay verbatim.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from functools import cache
from typing import Protocol

import tiktoken
from nltk.stem import PorterStemmer

from src.core.constants import EMBEDDING_MODEL_LOCAL, TokenizerKind
from src.core.schemas import Chunk, TokenizationConfig, TokenizedChunk

log = logging.getLogger(__name__)
_QWEN_TOKENIZER = "Qwen/Qwen2.5-0.5B"

# Negations / exceptions carry clinical meaning — deliberately NOT stopwords.
_STOPWORDS = frozenset(
    "a an the and or but if of at by for with about as into to from in on over under again then once here there "
    "when where why how all any both each few more most other some such own same so than too very can will just "
    "is are was were be been being am do does did doing have has had having i me my we our you your he him his she "
    "her it its they them their what which who whom this that these those s t".split()
)
_BRITISH = {"dyspnoea": "dyspnea", "oedema": "edema", "haemorrhage": "hemorrhage", "anaemia": "anemia",
            "leukaemia": "leukemia", "diarrhoea": "diarrhea", "oesophagus": "esophagus", "foetal": "fetal"}
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*")
_CODE_RE = re.compile(r"\b[A-Z]{2,5}-[A-Z0-9]{2,10}(?:-[A-Z0-9]{2,6})?\b")
_stemmer = PorterStemmer()


class TokenizerAdapter(Protocol):
    name: str
    degraded: bool

    def encode(self, text: str) -> list[int]: ...
    def count(self, text: str) -> int: ...


class _TiktokenAdapter:
    def __init__(self, encoding: str, *, degraded: bool = False):
        self._enc, self.name, self.degraded = tiktoken.get_encoding(encoding), encoding, degraded

    def encode(self, text: str) -> list[int]:
        return self._enc.encode(text, disallowed_special=())

    def count(self, text: str) -> int:
        return len(self.encode(text))


class _HFAdapter:
    def __init__(self, tok, name: str):
        self._tok, self.name, self.degraded = tok, name, False

    def encode(self, text: str) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=False))

    def count(self, text: str) -> int:
        return len(self.encode(text))


def _load_hf(model: str) -> _HFAdapter | None:
    from transformers import AutoTokenizer

    for local_only in (True, False):  # local HF cache first, then network
        try:
            return _HFAdapter(AutoTokenizer.from_pretrained(model, local_files_only=local_only), model)
        except Exception as exc:  # noqa: BLE001 - any load failure triggers the documented fallback
            log.warning("tokenizer %s unavailable (local_only=%s): %s", model, local_only, type(exc).__name__)
    return None


@cache
def get_tokenizer(kind: TokenizerKind) -> TokenizerAdapter:
    if kind is TokenizerKind.TIKTOKEN_O200K:
        return _TiktokenAdapter("o200k_base")
    if kind in (TokenizerKind.HF_BGE, TokenizerKind.HF_QWEN):
        hf = _load_hf(EMBEDDING_MODEL_LOCAL if kind is TokenizerKind.HF_BGE else _QWEN_TOKENIZER)
        return hf or _TiktokenAdapter("cl100k_base", degraded=True)
    return _TiktokenAdapter("cl100k_base")


def lexical_tokens(text: str, *, stem: bool = True, remove_stopwords: bool = True) -> tuple[list[str], list[str]]:
    """Return (lexical_tokens, exact_codes). Tokens containing digits and ID-like codes are kept verbatim."""
    codes = list(dict.fromkeys(_CODE_RE.findall(text)))
    out: list[str] = []
    for m in _WORD_RE.finditer(text):
        tok = m.group(0).lower()
        if any(ch.isdigit() for ch in tok):
            out.append(tok)
            continue
        for part in re.split(r"[-_.]", tok):
            part = _BRITISH.get(part, part)
            if not part or (remove_stopwords and part in _STOPWORDS):
                continue
            out.append(_stemmer.stem(part) if stem else part)
    return out, codes


def tokenize_chunks(chunks: Sequence[Chunk], cfg: TokenizationConfig) -> list[TokenizedChunk]:
    adapter = get_tokenizer(cfg.tokenizer)
    porter_primary = cfg.tokenizer is TokenizerKind.BIOMEDICAL_PORTER
    result: list[TokenizedChunk] = []
    for c in chunks:
        lex, codes = lexical_tokens(c.text, stem=cfg.stem, remove_stopwords=cfg.remove_stopwords)
        ids = adapter.encode(c.text)
        count = len(lex) if porter_primary else len(ids)
        result.append(
            TokenizedChunk(
                chunk_id=c.chunk_id, chunk_hash=c.chunk_hash, tokenizer=cfg.tokenizer,
                tokenizer_name=adapter.name + ("+porter" if porter_primary else ""), degraded=adapter.degraded,
                subword_ids=ids, token_count=count, budget=cfg.token_budget, over_budget=count > cfg.token_budget,
                lexical_tokens=lex, exact_codes=codes,
            )
        )
    return result


def tokenize_query(query: str, cfg: TokenizationConfig) -> tuple[list[int], list[str]]:
    lex, _ = lexical_tokens(query, stem=cfg.stem, remove_stopwords=cfg.remove_stopwords)
    return get_tokenizer(cfg.tokenizer).encode(query), lex
