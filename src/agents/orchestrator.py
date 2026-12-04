"""HealthcareAssistant — the single entry point from the UI: key gate -> PHI redaction -> boundary screen -> triage -> RAG -> grounded answer."""

from __future__ import annotations

import logging
import time

from src.agents.synthesis import GroundedSynthesizer
from src.agents.triage import TriageAgent, boundary_screen
from src.core.constants import ABSTENTION_MESSAGE, BOUNDARY_BLOCK_MESSAGE, REGULATORY_DISCLAIMER, TriageRoute
from src.core.errors import ApiKeyMissingError, IndexNotReadyError, OpenRouterError
from src.core.phi import redact_phi
from src.core.schemas import ChatAnswer, LLMUsage, MetadataFilter, RedactionReport, TriageDecision
from src.core.telemetry import TelemetryRecorder
from src.llm.openrouter_client import OpenRouterClient
from src.rag.pipeline import RAGPipeline

log = logging.getLogger(__name__)
NO_KEY_MESSAGE = "No OpenRouter API key is set. Enter a key in the sidebar to enable triage and answers; no LLM calls were made."
GREETING_MESSAGE = ("Hello! I answer informational questions about clinical-trial protocols, pharmacovigilance & quality SOPs and batch/safety records. "
                    "Build the index in the sidebar, then ask e.g. “What is the SAE reporting timeline in SOP-PV-014?”. "
                    "I cannot diagnose, advise on treatment, judge causality, or make regulatory determinations.")


class HealthcareAssistant:
    def __init__(self, pipeline: RAGPipeline, *, api_key: str | None, triage_model: str, synthesis_model: str,
                 client: OpenRouterClient | None = None, telemetry: TelemetryRecorder | None = None):
        self._pipeline = pipeline
        self._client = client or OpenRouterClient(api_key, telemetry=telemetry)
        self._triage_model, self._synthesis_model = triage_model, synthesis_model

    def close(self) -> None:
        self._client.close()

    def ask(self, query: str, *, k: int | None = None, filters: MetadataFilter | None = None) -> ChatAnswer:
        t0, lat, usage = time.perf_counter(), {}, []

        def done(status: str, text: str, **kw) -> ChatAnswer:
            lat["total"] = round((time.perf_counter() - t0) * 1000, 2)
            return ChatAnswer(status=status, text=text, latency_ms=lat, usage=usage, **kw)  # type: ignore[arg-type]

        if not self._client.has_key:
            return done("halted_no_api_key", NO_KEY_MESSAGE)
        t = time.perf_counter()
        safe_query, report = redact_phi(query)  # the original query is never stored, logged or sent
        lat["phi_redaction"] = round((time.perf_counter() - t) * 1000, 2)
        t = time.perf_counter()
        screen = boundary_screen(safe_query)
        lat["boundary_screen"] = round((time.perf_counter() - t) * 1000, 2)
        if screen.blocked:
            decision = TriageDecision(route=TriageRoute.CLINICAL_BOUNDARY_BLOCK, confidence=1.0, rationale=f"deterministic screen: {screen.category}",
                                      decided_by="deterministic_screen")
            return done("blocked", BOUNDARY_BLOCK_MESSAGE, route=decision.route, triage=decision, phi_redaction=report)
        try:
            return self._route_and_answer(safe_query, report, k, lat, usage, done, filters)
        except ApiKeyMissingError:
            return done("halted_no_api_key", NO_KEY_MESSAGE, phi_redaction=report)
        except OpenRouterError as exc:
            log.warning("openrouter failure status=%s", exc.status_code)
            return done("error", "The language-model service is temporarily unavailable (rate limit or network). Please retry shortly.",
                        phi_redaction=report, error=type(exc).__name__)

    def _route_and_answer(self, safe_query: str, report: RedactionReport, k: int | None, lat: dict, usage: list[LLMUsage], done,
                          ui_filters: MetadataFilter | None = None) -> ChatAnswer:
        t = time.perf_counter()
        agent = TriageAgent(self._client, self._triage_model)
        try:
            decision = agent.route(safe_query)
        finally:
            usage.extend(agent.last_usage)
            lat["triage"] = round((time.perf_counter() - t) * 1000, 2)
        common = dict(route=decision.route, triage=decision, phi_redaction=report)
        if decision.route is TriageRoute.CLINICAL_BOUNDARY_BLOCK:
            return done("blocked", BOUNDARY_BLOCK_MESSAGE, **common)
        if decision.route is TriageRoute.DIRECT_GREETING:
            return done("greeting", GREETING_MESSAGE, **common)
        if decision.route is TriageRoute.CLARIFICATION_NEEDED:
            return done("clarification", decision.clarification_question or "Which protocol, product code or batch lot do you mean?", **common)

        t = time.perf_counter()
        try:
            merged = MetadataFilter(**{**decision.filters.as_dict(), **(ui_filters.as_dict() if ui_filters else {})})  # explicit UI filters win
            retrieval = self._pipeline.retrieve(safe_query, filters=merged, k=k)
        except IndexNotReadyError:
            return done("no_index", "No index is built for the current configuration. Build or rebuild the index in the sidebar first.", **common)
        lat["retrieval"] = round((time.perf_counter() - t) * 1000, 2)
        if retrieval.abstained:
            return done("abstained", f"{ABSTENTION_MESSAGE} ({retrieval.abstain_reason})", **common)

        def retriever(q: str, f: MetadataFilter | None):
            return self._pipeline.retrieve(q, filters=f, k=k)

        t = time.perf_counter()
        synth = GroundedSynthesizer(self._client, self._synthesis_model, retriever)
        result = synth.answer(safe_query, retrieval, merged)
        usage.extend(result.usage)
        lat["synthesis"] = round((time.perf_counter() - t) * 1000, 2)
        if result.abstained:
            return done("abstained", result.text, warnings=result.warnings, react_iterations=result.react_iterations, **common)
        return done("ok", f"{result.text}\n\n{REGULATORY_DISCLAIMER}", disclaimer=REGULATORY_DISCLAIMER, citations=result.citations,
                    warnings=result.warnings, react_iterations=result.react_iterations, **common)
