"""Stage 2 — chunking. Fixed / recursive-section / semantic-breakpoint, with protected blocks.

Invariants: chunks are exact contiguous slices of the normalised text; size-split chunks overlap by
10-15% of ``chunk_tokens``; dosage/tolerance tables and inclusion/exclusion criteria are never split;
``chunk_hash`` is content-addressed and deterministic.
"""

from __future__ import annotations

import hashlib
import re
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from functools import cache

import numpy as np
import tiktoken

from src.core.constants import CHUNK_OVERLAP_MAX_RATIO, CHUNK_OVERLAP_MIN_RATIO, ChunkStrategy
from src.core.schemas import Chunk, ChunkingConfig, NormalizedDocument

_HEADER_RE = re.compile(
    r"^(?:#{1,6}\s+\S.*|\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80}|[A-Z][A-Z0-9 &/,()\-]{3,80}:?)$"
)
_CRITERIA_RE = re.compile(r"^\s*(?:#+\s*)?(?:\d+\.\s*)?(inclusion|exclusion)\s+criteria\b", re.I)
_LIST_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)]|[a-z][.)])\s+\S")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])")
_OVERLAP_TOLERANCE_TOKENS = 2  # re-tokenising a slice can differ by a token or two


@cache
def _enc() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def _count(text: str) -> int:
    return len(_enc().encode(text, disallowed_special=()))


def compute_chunk_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def _lines(text: str) -> list[tuple[int, int, str]]:
    out, pos = [], 0
    for line in text.split("\n"):
        out.append((pos, pos + len(line), line))
        pos += len(line) + 1
    return out


def detect_protected_blocks(text: str) -> list[tuple[int, int, str]]:
    """Pipe tables (>=2 consecutive '|' lines) and inclusion/exclusion criteria lists."""
    lines, blocks, i = _lines(text), [], 0
    while i < len(lines):
        s, e, line = lines[i]
        if "|" in line and line.strip():
            j = i
            while j + 1 < len(lines) and "|" in lines[j + 1][2] and lines[j + 1][2].strip():
                j += 1
            if j > i:
                blocks.append((s, lines[j][1], "table"))
            i = j + 1
        elif _CRITERIA_RE.match(line):
            j = i
            while j + 1 < len(lines):
                nxt = lines[j + 1][2]
                if _LIST_RE.match(nxt) or (not nxt.strip() and j + 2 < len(lines) and _LIST_RE.match(lines[j + 2][2])):
                    j += 1
                else:
                    break
            blocks.append((s, lines[j][1], "criteria"))
            i = j + 1
        else:
            i += 1
    return blocks


def _window_span(text: str, a: int, b: int, cfg: ChunkingConfig, blocks: list[tuple[int, int, str]]) -> list[tuple[int, int]]:
    """Token-window ``text[a:b]`` with overlap; boundaries snap around protected blocks."""
    sub = text[a:b]
    toks = _enc().encode(sub, disallowed_special=())
    n = len(toks)
    if n == 0:
        return []
    if n <= cfg.chunk_tokens:
        return [(a, b)]
    _, offs = _enc().decode_with_offsets(toks)
    rel_blocks = [(bs - a, be - a) for bs, be, _ in blocks if be > a and bs < b]
    spans: list[tuple[int, int]] = []
    i = 0
    while True:
        j = min(i + cfg.chunk_tokens, n)
        end_c = offs[j] if j < n else len(sub)
        for bs, be in rel_blocks:
            if bs < end_c < be:
                jj = bisect_right(offs, bs) - 1
                if jj > i:
                    j, end_c = jj, offs[jj]
                else:
                    j = bisect_left(offs, be)
                    end_c = offs[j] if j < n else len(sub)
                break
        spans.append((a + offs[i], a + end_c))
        if j >= n:
            break
        nxt = max(j - cfg.overlap_tokens, i + 1)
        if any(bs < offs[nxt] < be for bs, be in rel_blocks):
            nxt = j  # never start a chunk inside a protected block
        i = nxt
    return spans


def _sections(text: str) -> list[tuple[int, int, str | None]]:
    heads = [(s, ln.strip().lstrip("#").strip().rstrip(":")) for s, _, ln in _lines(text) if _HEADER_RE.match(ln.strip()) and ln.strip()]
    if not heads or heads[0][0] > 0:
        heads.insert(0, (0, None))  # type: ignore[arg-type]
    out = []
    for k, (s, title) in enumerate(heads):
        e = heads[k + 1][0] if k + 1 < len(heads) else len(text)
        if text[s:e].strip():
            out.append((s, e, title))
    return out


def _hash_vec(sentence: str, dim: int = 256) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    low = sentence.lower()
    feats = low.split() + [low[k : k + 3] for k in range(max(len(low) - 2, 0))]
    for f in feats:
        v[int(hashlib.md5(f.encode()).hexdigest()[:8], 16) % dim] += 1.0
    nrm = np.linalg.norm(v)
    return v / nrm if nrm else v


def _semantic_groups(text: str, blocks: list[tuple[int, int, str]], cfg: ChunkingConfig) -> list[tuple[int, int, str | None]]:
    units: list[tuple[int, int]] = []
    pos = 0
    for bs, be, _ in blocks + [(len(text), len(text), "")]:
        if bs > pos:
            seg, cur = text[pos:bs], pos
            for m in _SENT_RE.finditer(seg):
                units.append((cur, pos + m.start()))
                cur = pos + m.end()
            units.append((cur, bs))
        if be > bs:
            units.append((bs, be))
        pos = max(pos, be)
    units = [(s, e) for s, e in units if text[s:e].strip()]
    if len(units) < 2:
        return [(0, len(text), None)] if text.strip() else []
    vecs = [_hash_vec(text[s:e]) for s, e in units]
    dist = np.array([1.0 - float(vecs[k] @ vecs[k + 1]) for k in range(len(vecs) - 1)])
    cut = np.percentile(dist, cfg.semantic_percentile)
    groups, start = [], units[0][0]
    for k, d in enumerate(dist):
        if d > cut and d > 0:
            groups.append((start, units[k][1]))
            start = units[k + 1][0]
    groups.append((start, units[-1][1]))
    merged: list[tuple[int, int]] = []
    for g in groups:  # merge undersized groups into the previous one
        if merged and _count(text[g[0] : g[1]]) < cfg.min_chunk_tokens:
            merged[-1] = (merged[-1][0], g[1])
        else:
            merged.append(g)
    return [(s, e, None) for s, e in merged]


def chunk_document(doc: NormalizedDocument, cfg: ChunkingConfig) -> list[Chunk]:
    text = doc.text
    if not text.strip():
        return []
    blocks = detect_protected_blocks(text)
    if cfg.strategy is ChunkStrategy.FIXED:
        regions: list[tuple[int, int, str | None]] = [(0, len(text), None)]
    elif cfg.strategy is ChunkStrategy.RECURSIVE_SECTION:
        regions = _sections(text)
        folded: list[tuple[int, int, str | None]] = []
        for s, e, t in regions:  # fold tiny sections into their successor so headers keep context
            if folded and _count(text[folded[-1][0] : folded[-1][1]]) < cfg.min_chunk_tokens:
                folded[-1] = (folded[-1][0], e, folded[-1][2])
            else:
                folded.append((s, e, t))
        regions = folded
    else:
        regions = _semantic_groups(text, blocks, cfg)

    raw: list[tuple[int, int, str | None]] = []
    for s, e, title in regions:
        raw += [(a, b, title) for a, b in _window_span(text, s, e, cfg, blocks)]

    chunks: list[Chunk] = []
    prev_end = 0
    for ordinal, (a, b, title) in enumerate(raw):
        seg = text[a:b]
        a += len(seg) - len(seg.lstrip())
        b -= len(seg) - len(seg.rstrip())
        body = text[a:b]
        if not body:
            continue
        h = compute_chunk_hash(body)
        overlap = _count(text[a:prev_end]) if chunks and a < prev_end else 0
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}::{len(chunks):04d}::{h[:12]}", chunk_hash=h, doc_id=doc.doc_id,
                ordinal=len(chunks), text=body, strategy=cfg.strategy, section_title=title, start_char=a, end_char=b,
                token_count=_count(body), overlap_tokens=overlap,
                contains_table=any(k == "table" and bs < b and be > a for bs, be, k in blocks),
                contains_criteria=any(k == "criteria" and bs < b and be > a for bs, be, k in blocks),
                metadata=doc.metadata,
            )
        )
        prev_end = b
    return chunks


def chunk_documents(docs: Sequence[NormalizedDocument], cfg: ChunkingConfig) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, cfg)]


def validate_chunks(chunks: Sequence[Chunk], cfg: ChunkingConfig) -> list[str]:
    """Return invariant violations ([] == healthy)."""
    problems, seen = [], set()
    lo = CHUNK_OVERLAP_MIN_RATIO * cfg.chunk_tokens - _OVERLAP_TOLERANCE_TOKENS
    hi = CHUNK_OVERLAP_MAX_RATIO * cfg.chunk_tokens + _OVERLAP_TOLERANCE_TOKENS
    for c in chunks:
        if c.chunk_id in seen:
            problems.append(f"duplicate chunk_id {c.chunk_id}")
        seen.add(c.chunk_id)
        if c.chunk_hash != compute_chunk_hash(c.text):
            problems.append(f"{c.chunk_id}: chunk_hash does not match content")
        if c.overlap_tokens and not (lo <= c.overlap_tokens <= hi):
            problems.append(f"{c.chunk_id}: overlap {c.overlap_tokens} tokens outside 10-15% band")
        if c.token_count > cfg.chunk_tokens + _OVERLAP_TOLERANCE_TOKENS and not (c.contains_table or c.contains_criteria):
            problems.append(f"{c.chunk_id}: {c.token_count} tokens exceeds chunk_tokens without a protected block")
    return problems
