"""Healthcare & Life Sciences 6-stage RAG workbench. Run: streamlit run app.py

The OpenRouter key exists ONLY in st.session_state (password input). It is never written to env, disk, logs or any cache.
"""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from src.agents.orchestrator import HealthcareAssistant
from src.core.constants import (
    CHUNK_OVERLAP_MAX_RATIO, CHUNK_OVERLAP_MIN_RATIO, DEFAULT_SYNTHESIS_MODELS, DEFAULT_TRIAGE_MODELS, MIN_SIMILARITY, SYNTHETIC_DIR, ChunkStrategy, DocType,
    EmbeddingKind, IndexKind, Stage1Corpus, TokenizerKind, VectorStoreKind,
)
from src.core.errors import CapstoneError
from src.core.phi import redact_phi
from src.core.schemas import EmbeddingConfig, PipelineConfig
from src.core.telemetry import TelemetryRecorder
from src.llm.openrouter_client import OpenRouterClient
from src.rag.corpus import corpus_summary, materialize_synthetic_corpus
from src.rag.pipeline import RAGPipeline
from src.rag.stage4_embedding import build_embedder
from src.ui import helpers as ui

KEY = "openrouter_api_key"
st.set_page_config(page_title="Healthcare RAG Workbench", page_icon="🧬", layout="wide")
for k, v in {"history": [], "pipeline": None, "conn": None, "xray": None, "audit": None, "build_error": None}.items():
    st.session_state.setdefault(k, v)


@st.cache_resource(show_spinner="Loading the local embedding model…")
def cached_embedder(local_model: str):  # non-secret, heavy: safe to cache
    return build_embedder(EmbeddingConfig(kind=EmbeddingKind.LOCAL_BGE, local_model=local_model))


def get_pipeline(cfg: PipelineConfig) -> RAGPipeline:
    cur: RAGPipeline | None = st.session_state["pipeline"]
    if cur is not None and cur.config == cfg:
        return cur
    if cur is not None:
        cur.close()
    if cfg.stage4.kind is EmbeddingKind.OPENROUTER:
        pipe = RAGPipeline(cfg, client=OpenRouterClient(st.session_state[KEY]))
    else:
        pipe = RAGPipeline(cfg, embedder_factory=lambda: cached_embedder(cfg.stage4.local_model))
    st.session_state["pipeline"] = pipe
    return pipe


def _clear_key() -> None:
    st.session_state[KEY] = ""
    st.session_state["conn"] = None


# =============================================================== sidebar
with st.sidebar:
    st.header("OpenRouter & Pipeline Control Center")
    st.text_input("OpenRouter API key", type="password", key=KEY, placeholder="sk-or-v1-...", help="Kept only in this browser session's memory.")
    c1, c2 = st.columns(2)
    if c1.button("Test connection", use_container_width=True):
        with OpenRouterClient(st.session_state[KEY]) as cl:
            res = cl.test_connection()
        st.session_state["conn"] = (res.ok, res.message)
    c2.button("Clear key", on_click=_clear_key, use_container_width=True)
    has_key = bool(st.session_state[KEY].strip())
    conn = st.session_state["conn"]
    if not has_key:
        st.warning("No API key: triage and answers are disabled (no LLM calls are made).")
    elif conn is None:
        st.info("Key entered — not yet tested.")
    elif conn[0]:
        st.success(f"Connected — {conn[1]}")
    else:
        st.error(f"Connection failed — {conn[1]}")

    st.subheader("Models")
    tri_sel = st.selectbox("Triage model (temperature 0.0)", [*DEFAULT_TRIAGE_MODELS, ui.CUSTOM_MODEL])
    triage_model = ui.resolve_model(tri_sel, st.text_input("Custom triage model id", key="tri_custom") if tri_sel == ui.CUSTOM_MODEL else "")
    syn_sel = st.selectbox("Synthesis generator model", [*DEFAULT_SYNTHESIS_MODELS, ui.CUSTOM_MODEL])
    synthesis_model = ui.resolve_model(syn_sel, st.text_input("Custom synthesis model id", key="syn_custom") if syn_sel == ui.CUSTOM_MODEL else "")

    st.subheader("6-stage RAG configuration")
    corpora = st.multiselect("Stage 1 · Corpora", list(Stage1Corpus), default=list(Stage1Corpus), format_func=lambda c: {
        Stage1Corpus.CLINICAL_PROTOCOLS: "Clinical protocols & brochures (PDF/DOCX)", Stage1Corpus.SOP_VAULT: "PV & quality SOP vault (Markdown)",
        Stage1Corpus.SAFETY_LOGS: "Batch deviation & safety logs (JSON/CSV)"}[c])
    chunking = st.selectbox("Stage 2 · Chunking", list(ChunkStrategy), format_func=ui.label)
    chunk_tokens = st.select_slider("Chunk size (tokens)", [128, 256, 384, 512, 768, 1024], value=512)
    lo, hi = math.ceil(CHUNK_OVERLAP_MIN_RATIO * chunk_tokens), math.floor(CHUNK_OVERLAP_MAX_RATIO * chunk_tokens)
    overlap = st.slider("Overlap (tokens; 10–15% band enforced)", lo, hi, min(max(round(chunk_tokens * 0.125), lo), hi))
    tokenizer = st.selectbox("Stage 3 · Tokenizer / lexical prep", list(TokenizerKind), format_func=ui.label)
    embedding = st.selectbox("Stage 4 · Embeddings", list(EmbeddingKind), index=1, format_func=ui.label)
    index_kind = st.selectbox("Stage 5 · Index", list(IndexKind), index=1, format_func=ui.label)
    ef_search = st.slider("efSearch", 8, 512, 64) if index_kind is not IndexKind.FLAT_IP else 64
    store_kind = st.selectbox("Stage 6 · Vector DB", list(VectorStoreKind), format_func=ui.label)
    top_k = st.slider("Top-k", 1, 15, 5)
    threshold = st.slider("Abstain below cosine", MIN_SIMILARITY, 0.95, MIN_SIMILARITY, 0.01, help="Cannot be lowered below 0.40.")
    config, config_error = ui.build_pipeline_config(corpora=corpora, chunking=chunking, tokenizer=tokenizer, embedding=embedding, index=index_kind, store=store_kind,
                                                    ef_search=ef_search, top_k=top_k, threshold=threshold, chunk_tokens=chunk_tokens, overlap_tokens=overlap)
    if config_error:
        st.error(f"Invalid configuration: {config_error}")
    for w in (config.compat_warnings() if config else []):
        st.warning(w)

    st.subheader("Corpus & index")
    if st.button("Load synthetic healthcare corpus", use_container_width=True):
        materialize_synthetic_corpus(SYNTHETIC_DIR)
        s = corpus_summary(SYNTHETIC_DIR)
        st.success(f"Synthetic corpus ready: {s}")
    if st.button("Build / Rebuild index (atomic)", type="primary", use_container_width=True, disabled=config is None or not corpora):
        st.session_state["build_error"] = None
        if embedding is EmbeddingKind.OPENROUTER and not has_key:
            st.session_state["build_error"] = "OpenRouter embeddings need an API key."
        else:
            try:
                with st.spinner("Building 6-stage index…"):
                    get_pipeline(config).build()
            except CapstoneError as exc:
                st.session_state["build_error"] = f"{type(exc).__name__}: {exc}"
    if st.session_state["build_error"]:
        st.error(st.session_state["build_error"])
    pipe: RAGPipeline | None = get_pipeline(config) if config else None
    report = pipe.last_build_report() if pipe else None
    if report:
        st.success(f"Index built: {report.n_documents} docs → {report.n_chunks} chunks in {report.duration_ms / 1000:.1f}s")
        for d in report.degraded:
            st.warning(f"Degraded: {d}")

    st.subheader("Metadata filters")
    f_area = st.selectbox("Therapeutic area", ["", "oncology", "cardiology", "neurology", "immunology", "respiratory", "infectious disease", "endocrinology"])
    f_type = st.selectbox("Document type", ["", *[d.value for d in DocType]])
    f_lot = st.text_input("Batch lot", placeholder="LOT-B24017")
    f_prot = st.text_input("Protocol ID", placeholder="PRT-2031-301")
    flt, flt_error = ui.build_filter(f_area, f_type, f_lot, f_prot)
    if flt_error:
        st.error(f"Filter: {flt_error}")

tab_chat, tab_xray, tab_review, tab_gov = st.tabs(["Triage & Grounded RAG Chat", "6-Stage X-Ray Inspector", "Code-Review & Debug Console", "Hooks & Governance Log"])

# =============================================================== tab 1
with tab_chat:
    st.caption("Informational synthesis of protocols/SOPs only — never diagnosis, treatment advice, causality or regulatory determinations.")
    if not has_key:
        st.warning("Enter your OpenRouter API key in the sidebar. Without it, triage and answers are halted and no LLM request is made.")
    elif pipe is None or not pipe.is_ready():
        st.info("Load the synthetic corpus and build the index in the sidebar first.")
    for m in st.session_state["history"]:
        with st.chat_message(m["role"]):
            st.markdown(m["text"])
            a = m.get("answer")
            if a:
                cols = st.columns(3)
                cols[0].markdown(f"**Route:** :{ui.ROUTE_COLORS.get(a.route, 'gray')}[{a.route.value if a.route else a.status}]")
                cols[1].markdown(f"**PHI redaction:** {a.phi_redaction.total} item(s) {dict(a.phi_redaction.counts) or ''}")
                cols[2].markdown(f"**Status:** {a.status}")
                if a.citations:
                    st.dataframe(pd.DataFrame([c.model_dump() for c in a.citations])[["source_id", "similarity", "section_title", "chunk_id"]], hide_index=True)
                if a.latency_ms:
                    st.dataframe(pd.DataFrame([a.latency_ms]), hide_index=True)
                for w in a.warnings:
                    st.warning(w)
    prompt = st.chat_input("Ask about a protocol, SOP or batch record…", disabled=not has_key or pipe is None)
    if prompt and pipe is not None:
        st.session_state["history"].append({"role": "user", "text": redact_phi(prompt)[0]})  # history keeps the REDACTED query only
        assistant = HealthcareAssistant(pipe, api_key=st.session_state[KEY], triage_model=triage_model, synthesis_model=synthesis_model, telemetry=TelemetryRecorder())
        try:
            ans = assistant.ask(prompt, k=top_k, filters=flt)
        finally:
            assistant.close()
        st.session_state["history"].append({"role": "assistant", "text": ans.text, "answer": ans})
        st.rerun()

# =============================================================== tab 2
with tab_xray:
    probe = st.text_input("Probe query for the search-candidates stage", "neutropenia dose modification")
    if st.button("Run X-Ray on a sample document", disabled=pipe is None):
        try:
            st.session_state["xray"] = pipe.inspect(probe_query=probe)
        except CapstoneError as exc:
            st.error(f"{type(exc).__name__}: {exc}")
    traces = st.session_state["xray"]
    if traces:
        names = {t.stage: t for t in traces}
        with st.expander("① Normalized corpus text (PHI redacted)", expanded=True):
            st.json(names[1].summary)
            st.text_area("text", names[1].sample.get("text", ""), height=200, disabled=True)
        with st.expander("② Chunk boundaries"):
            st.dataframe(pd.DataFrame(names[2].sample["boundaries"]), hide_index=True)
        with st.expander("③ Token counts vs budget"):
            st.caption(f"budget {names[3].summary['budget']} · over budget: {names[3].summary['over_budget']}")
            st.dataframe(pd.DataFrame(names[3].sample["per_chunk"]), hide_index=True)
        with st.expander("④ Vector dimensions / L2 norms"):
            st.json(names[4].summary)
        with st.expander("⑤ Index search candidates"):
            st.json(names[5].summary)
            st.dataframe(pd.DataFrame(names[5].sample["candidates"]), hide_index=True)
        with st.expander("⑥ Final vector DB payload"):
            st.json(names[6].sample.get("payload", {}))
    st.divider()
    st.subheader("Developer inspector")
    rep = pipe.last_build_report() if pipe else None
    if rep and rep.index_stats:
        s = rep.index_stats
        m1, m2, m3 = st.columns(3)
        m1.metric("Index build time", f"{s.build_time_ms:.1f} ms")
        m2.metric("Index memory", f"{s.memory_bytes / 1024:.0f} KiB")
        m3.metric("Vectors × dim", f"{s.n_vectors} × {s.dim}")
        st.json(s.params)
        st.json(rep.traces[3].summary)
        if s.kind is not IndexKind.FLAT_IP and pipe.is_ready():
            ef = st.slider("Re-query with efSearch", 8, 512, 64, key="ef_probe")
            r = pipe.retrieve(probe, ef_search=ef, filters=flt if flt and not flt.is_empty() else None)
            st.caption(f"index search {r.timings_ms.get('index_search', 0):.2f} ms · max cosine {r.max_cosine} · abstained {r.abstained}")
            st.dataframe(pd.DataFrame([{"chunk_id": h.chunk_id, "cosine": round(h.cosine, 4), "score": round(h.score, 5)} for h in r.hits]), hide_index=True)
    else:
        st.info("Build an index to see index stats and efSearch tuning.")

# =============================================================== tab 3
with tab_review:
    st.write("Scans project files against the `.claude/skills/` rules and executes synthetic clinical/API failure tests (no network, no key).")
    if st.button("Run Code-Review Agent Audit", type="primary"):
        from src.agents.code_review import run_full_audit

        with st.spinner("Auditing…"):
            st.session_state["audit"] = run_full_audit()
    rpt = st.session_state["audit"]
    if rpt:
        a, b, c = st.columns(3)
        a.metric("Passed", rpt.passed)
        b.metric("Failed", rpt.failed)
        c.metric("Warnings", rpt.warned)
        pick = st.multiselect("Show", ["pass", "fail", "warn"], default=["fail", "warn", "pass"])
        rows = [x for x in rpt.checks if x.status in pick]
        st.dataframe(pd.DataFrame([{"id": x.check_id, "category": x.category, "status": x.status, "severity": x.severity, "title": x.title} for x in rows]), hide_index=True)
        for x in rows:
            if x.status != "pass":
                with st.expander(f"{x.status.upper()} {x.check_id}: {x.title}"):
                    st.markdown(f"**Evidence:** {x.evidence}\n\n**Root cause:** {x.root_cause}\n\n**Remediation:** {x.remediation}\n\n**Rule:** {x.skill_rule or '—'}")
        st.download_button("Download report (JSON)", rpt.model_dump_json(indent=2), "code_review_report.json", "application/json")

# =============================================================== tab 4
with tab_gov:
    st.button("Refresh")
    rows, chain = ui.read_audit_log()
    if not rows:
        st.info("No Claude Code audit entries yet (logs/claude_dev_audit.jsonl is written by the PostToolUse hook).")
    else:
        (st.success if chain["ok"] else st.error)(f"Hash chain {'verified' if chain['ok'] else 'BROKEN at entry ' + str(chain['first_bad_index'])} — {chain['entries']} entries")
        st.dataframe(pd.DataFrame(rows).iloc[::-1], hide_index=True)
    st.subheader("Runtime OpenRouter telemetry")
    tel = TelemetryRecorder()
    summ = tel.summarize()
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Calls", summ["calls"])
    t2.metric("Prompt tokens", summ["prompt_tokens"])
    t3.metric("Completion tokens", summ["completion_tokens"])
    t4.metric("Cost (USD)", f"{summ['cost_usd']:.5f}")
    if summ["by_model"]:
        st.dataframe(pd.DataFrame(summ["by_model"]).T, use_container_width=True)
        st.dataframe(pd.DataFrame(tel.read_all()[-50:]).iloc[::-1], hide_index=True)
