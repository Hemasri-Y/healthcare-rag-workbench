"""Grounded synthesis: answers only from retrieved evidence, with bounded retrieval refinement and citation validation."""

from __future__ import annotations

import re
from collections.abc import Callable

from pydantic import BaseModel, Field

from src.agents.react_loop import ReActRunner, ToolSpec
from src.core.constants import ABSTENTION_MESSAGE
from src.core.schemas import Citation, LLMUsage, MetadataFilter, RetrievalResult, SearchHit
from src.llm.openrouter_client import OpenRouterClient

_CITE_RE = re.compile(r"\[S(\d+)\]")
SYSTEM_PROMPT = (
    "You are an informational assistant for medical-affairs, clinical-operations and quality teams. Answer ONLY from the numbered evidence passages "
    "provided ([S1], [S2], ...). Rules: (1) cite every claim with its [S#] id; (2) quote dosages, tolerances, limits and timelines VERBATIM from the "
    "evidence; (3) if the evidence does not state something, say 'not stated in the evidence' — never guess or use outside knowledge; (4) you must NEVER "
    "diagnose, recommend or personalise treatment or dosing for any patient, judge causality of an event, or make a regulatory determination "
    "(release, reportability, approval) — if asked, refuse and point to the controlling SOP; (5) you may call search_corpus at most a few times to refine "
    "retrieval; (6) finish with a concise final_answer."
)


class SynthesisResult(BaseModel):
    text: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    react_iterations: int = 0
    usage: list[LLMUsage] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def build_context_block(retrieval: RetrievalResult) -> str:
    return "\n\n".join(f"[S{i}] {h.payload.protocol_id or h.payload.doc_id} — {h.payload.section_title or h.payload.title or 'untitled'} "
                       f"(cosine {h.cosine:.2f})\n{h.payload.text}" for i, h in enumerate(retrieval.hits, 1))


def _citation(hit: SearchHit) -> Citation:
    return Citation(source_id=hit.source_id, chunk_id=hit.chunk_id, similarity=round(hit.cosine, 4), title=hit.payload.title,
                    section_title=hit.payload.section_title)


def validate_citations(text: str, retrieval: RetrievalResult) -> tuple[list[Citation], list[str]]:
    """Only ids actually retrieved survive; unknown ids produce warnings."""
    seen: dict[int, Citation] = {}
    warnings: list[str] = []
    for m in _CITE_RE.finditer(text):
        n = int(m.group(1))
        if 1 <= n <= len(retrieval.hits):
            seen.setdefault(n, _citation(retrieval.hits[n - 1]))
        else:
            warnings.append(f"answer cited unknown evidence id [S{n}]")
    return [seen[k] for k in sorted(seen)], list(dict.fromkeys(warnings))


class _SearchArgs(BaseModel):
    query: str
    therapeutic_area: str | None = None
    doc_type: str | None = None
    batch_lot: str | None = None
    protocol_id: str | None = None


class GroundedSynthesizer:
    def __init__(self, client: OpenRouterClient, model: str, retriever: Callable[[str, MetadataFilter | None], RetrievalResult]):
        self._client, self._model, self._retriever = client, model, retriever

    def answer(self, redacted_query: str, retrieval: RetrievalResult, filters: MetadataFilter | None = None) -> SynthesisResult:
        if retrieval.abstained:  # deterministic abstention: no LLM call at all
            return SynthesisResult(text=ABSTENTION_MESSAGE, abstained=True)
        pool = list(retrieval.hits)  # evidence registry; refinement searches append so their [S#] ids stay valid

        def search(query: str, therapeutic_area=None, doc_type=None, batch_lot=None, protocol_id=None) -> str:
            raw = {k: v for k, v in dict(therapeutic_area=therapeutic_area, doc_type=doc_type, batch_lot=batch_lot, protocol_id=protocol_id).items() if v}
            merged = {**(filters.as_dict() if filters else {}), **raw}
            res = self._retriever(query, MetadataFilter(**merged) if merged else None)
            if res.abstained:
                return "No sufficient evidence found for that search."
            lines = []
            for h in res.hits:
                if h.chunk_id not in {p.chunk_id for p in pool}:
                    pool.append(h)
                idx = next(i for i, p in enumerate(pool, 1) if p.chunk_id == h.chunk_id)
                lines.append(f"[S{idx}] {h.source_id}: {h.payload.text}")
            return "\n\n".join(lines)

        tool = ToolSpec("search_corpus", "Search the protocol/SOP/batch corpus again with an optional metadata filter.", _SearchArgs, search)
        runner = ReActRunner(self._client, self._model, [tool])
        user = f"Question: {redacted_query}\n\nEvidence:\n{build_context_block(retrieval)}"
        res = runner.run(SYSTEM_PROMPT, user)
        pooled = RetrievalResult(query=redacted_query, hits=pool)
        base = dict(react_iterations=res.iterations, usage=res.usage)
        if res.final_answer is None:
            return SynthesisResult(text=ABSTENTION_MESSAGE, abstained=True, warnings=[f"synthesis ended without an answer ({res.terminated_reason})"], **base)
        citations, warnings = validate_citations(res.final_answer, pooled)
        text = _CITE_RE.sub(lambda m: m.group(0) if 1 <= int(m.group(1)) <= len(pool) else "", res.final_answer).strip()
        if not citations:
            return SynthesisResult(text=ABSTENTION_MESSAGE, abstained=True, warnings=[*warnings, "ungrounded answer (no valid citations) discarded"], **base)
        return SynthesisResult(text=text, citations=citations, warnings=warnings, **base)
