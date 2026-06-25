from __future__ import annotations

import json
import os
from datetime import datetime

import pandas as pd
import streamlit as st

from document_processing import chunk_documents, read_uploaded_file
from llm import QwenClient, normalize_discrepancy_payload, normalize_novelty_payload, parse_json_response
from prompts import (
    DISCREPANCY_SYSTEM_PROMPT,
    NOVELTY_SYSTEM_PROMPT,
    build_discrepancy_prompt,
    build_novelty_prompt,
)
from retrieval import ChunkRetriever


st.set_page_config(page_title="Cortexa Chunk Intelligence Demo", layout="wide")

# Allow Streamlit Cloud secrets to behave like env vars for the demo.
for key in ["LLM_BACKEND", "OPENROUTER_API_KEY", "OPENROUTER_MODEL", "GROQ_API_KEY", "GROQ_MODEL", "OLLAMA_MODEL", "QWEN_MODEL_ID"]:
    try:
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
    except Exception:
        pass

st.title("Cortexa Chunk Intelligence Demo")
st.caption("Upload documents, ask a query, retrieve chunks, and run inconsistency + novelty analysis in one window.")

with st.sidebar:
    st.header("Demo Settings")
    top_k = st.slider("Chunks to retrieve", min_value=5, max_value=60, value=10, step=5)
    experiment_counts = st.multiselect(
        "Experiment with chunk counts",
        options=[10, 15, 20, 30, 40, 50, 60],
        default=[10],
        help="Run the same query with different retrieval counts to test when retrieved chunks become sufficient.",
    )
    chunk_words = st.slider("Chunk size", min_value=120, max_value=700, value=320, step=20)
    overlap_words = st.slider("Chunk overlap", min_value=0, max_value=200, value=60, step=10)
    st.divider()
    st.markdown("**Analysis Modules**")
    run_discrepancy_module = st.checkbox("Find gaps / inconsistencies", value=True)
    run_novelty_module = st.checkbox("Find novel insights", value=True)
    st.divider()
    st.markdown("**Model Backend**")
    st.write(f"Current backend: `{os.getenv('LLM_BACKEND', 'mock')}`")
    st.caption("Use mock for UI testing. Use OpenRouter/Groq/Ollama/Transformers for real reasoning.")

uploaded_files = st.file_uploader(
    "Upload one or more documents",
    type=["pdf", "docx", "txt", "csv", "xlsx"],
    accept_multiple_files=True,
)

if "history" not in st.session_state:
    st.session_state.history = []

if uploaded_files:
    with st.spinner("Reading and chunking documents..."):
        raw_docs = []
        for file in uploaded_files:
            raw_docs.extend(read_uploaded_file(file))
        chunks = chunk_documents(raw_docs, chunk_words=chunk_words, overlap_words=overlap_words)
        st.session_state.chunks = chunks
        st.session_state.retriever = ChunkRetriever(chunks) if chunks else None

    st.success(f"Loaded {len(uploaded_files)} file(s), created {len(chunks)} chunks.")

    with st.expander("Preview chunks"):
        preview = pd.DataFrame([
            {"chunk_id": c.chunk_id, "source": c.source, "page": c.page, "text_preview": c.text[:240] + "..."}
            for c in chunks[:30]
        ])
        st.dataframe(preview, use_container_width=True)
else:
    st.info("Upload documents to begin.")

st.divider()
query = st.text_area(
    "User query",
    placeholder="Example: Are there any inconsistencies or novel insights in revenue, margins, cash generation, valuation, or risks?",
)
run = st.button("Run analysis", type="primary", disabled=not uploaded_files or not query.strip())


def run_one_query(user_query: str, k: int) -> dict:
    retrieved = st.session_state.retriever.retrieve(user_query, top_k=k)
    qwen = QwenClient()

    output = {
        "user_query": user_query,
        "top_k": k,
        "retrieved_chunk_ids": [c["chunk_id"] for c in retrieved],
        "retrieved_chunks": retrieved,
        "time": datetime.now().isoformat(timespec="seconds"),
        "discrepancy": None,
        "novelty": None,
    }

    if run_discrepancy_module:
        discrepancy_prompt = build_discrepancy_prompt(user_query, retrieved)
        raw_discrepancy = qwen.generate(DISCREPANCY_SYSTEM_PROMPT, discrepancy_prompt)
        parsed_discrepancy = parse_json_response(raw_discrepancy, fallback_kind="discrepancy")
        parsed_discrepancy["user_question"] = user_query
        parsed_discrepancy["retrieved_chunk_ids"] = output["retrieved_chunk_ids"]
        parsed_discrepancy["raw_model_output"] = raw_discrepancy
        output["discrepancy"] = normalize_discrepancy_payload(parsed_discrepancy, limit=3)

    if run_novelty_module:
        novelty_prompt = build_novelty_prompt(user_query, retrieved)
        raw_novelty = qwen.generate(NOVELTY_SYSTEM_PROMPT, novelty_prompt)
        parsed_novelty = parse_json_response(raw_novelty, fallback_kind="novelty")
        parsed_novelty["user_question"] = user_query
        parsed_novelty["retrieved_chunk_ids"] = output["retrieved_chunk_ids"]
        parsed_novelty["raw_model_output"] = raw_novelty
        output["novelty"] = normalize_novelty_payload(parsed_novelty, limit=3)

    return output


if run:
    counts = experiment_counts or [top_k]
    if top_k not in counts:
        counts = [top_k] + counts
    counts = sorted(set(counts))

    results = []
    for k in counts:
        with st.spinner(f"Running inconsistency + novelty analysis with top {k} chunks..."):
            try:
                results.append(run_one_query(query.strip(), k))
            except Exception as exc:
                st.error(f"Run failed for top {k}: {exc}")
                results.append({
                    "user_query": query.strip(),
                    "top_k": k,
                    "retrieved_chunk_ids": [],
                    "retrieved_chunks": [],
                    "error": str(exc),
                    "discrepancy": None,
                    "novelty": None,
                })

    st.session_state.history.append({"query": query.strip(), "results": results, "time": datetime.now().isoformat(timespec="seconds")})

if st.session_state.history:
    latest = st.session_state.history[-1]
    st.subheader("Latest Result")

    summary_rows = []
    for result in latest["results"]:
        d = result.get("discrepancy") or {}
        n = result.get("novelty") or {}
        summary_rows.append({
            "Top K Chunks": result.get("top_k"),
            "Retrieved Chunk IDs": ", ".join(result.get("retrieved_chunk_ids", [])),
            "Discrepancies": len(d.get("discrepancies", [])) if d else "Not run",
            "Novel Insights": len(n.get("novel_insights", [])) if n else "Not run",
            "Status": "Error" if result.get("error") else "Completed",
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

    for result in latest["results"]:
        st.markdown(f"## Top {result.get('top_k')} chunk result")
        st.markdown(f"**User query:** {result.get('user_query')}")
        st.markdown(f"**Chunk IDs:** {', '.join(result.get('retrieved_chunk_ids', [])) if result.get('retrieved_chunk_ids') else '—'}")

        if result.get("error"):
            st.error(result["error"])
            continue

        tab1, tab2, tab3, tab4 = st.tabs(["Gaps / Inconsistencies", "Novel Insights", "Retrieved Chunks", "Raw JSON"])

        with tab1:
            discrepancy = result.get("discrepancy")
            if not discrepancy:
                st.info("Discrepancy module was not run.")
            else:
                answer = discrepancy.get("answer", {})
                if answer.get("text"):
                    st.markdown("**Answer based on retrieved chunks**")
                    st.write(answer.get("text"))
                discrepancies = discrepancy.get("discrepancies", [])
                if not discrepancies:
                    st.success(f"{result.get('user_query')} — No discrepancies found")
                else:
                    for item in discrepancies:
                        severity = item.get("severity", "LOW").upper()
                        header = f"{item.get('id', 'INC')} — {severity}: {item.get('title', '')}"
                        if severity == "HIGH":
                            st.error(header)
                        elif severity == "MEDIUM":
                            st.warning(header)
                        else:
                            st.info(header)
                        st.write(item.get("description", ""))
                        if item.get("why_it_matters"):
                            st.markdown(f"**Why it matters:** {item.get('why_it_matters')}")
                        if item.get("evidence"):
                            st.markdown("**Evidence**")
                            st.dataframe(pd.DataFrame(item.get("evidence")), use_container_width=True)
                        if item.get("suggested_resolution"):
                            st.markdown(f"**Suggested resolution:** {item.get('suggested_resolution')}")

        with tab2:
            novelty = result.get("novelty")
            if not novelty:
                st.info("Novelty module was not run.")
            else:
                answer = novelty.get("answer", {})
                if answer.get("text"):
                    st.markdown("**Answer based on retrieved chunks**")
                    st.write(answer.get("text"))
                insights = novelty.get("novel_insights", [])
                if not insights:
                    st.success(f"{result.get('user_query')} — No novel insights found")
                else:
                    for item in insights:
                        strength = item.get("strength", "LOW").upper()
                        header = f"{item.get('id', 'NOV')} — {strength}: {item.get('title', '')}"
                        if strength == "HIGH":
                            st.success(header)
                        elif strength == "MEDIUM":
                            st.warning(header)
                        else:
                            st.info(header)
                        st.write(item.get("insight", ""))
                        if item.get("why_it_matters"):
                            st.markdown(f"**Why it matters:** {item.get('why_it_matters')}")
                        if item.get("evidence"):
                            st.markdown("**Evidence**")
                            st.dataframe(pd.DataFrame(item.get("evidence")), use_container_width=True)
                        if item.get("suggested_follow_up"):
                            st.markdown(f"**Suggested follow-up:** {item.get('suggested_follow_up')}")

        with tab3:
            chunk_df = pd.DataFrame([
                {
                    "chunk_id": c["chunk_id"],
                    "score": round(c.get("score", 0), 4),
                    "source": c.get("source"),
                    "page": c.get("page"),
                    "text": c.get("text", "")[:900] + "...",
                }
                for c in result.get("retrieved_chunks", [])
            ])
            st.dataframe(chunk_df, use_container_width=True)

        with tab4:
            compact = {k: v for k, v in result.items() if k not in {"retrieved_chunks"}}
            st.code(json.dumps(compact, indent=2), language="json")

st.divider()
with st.expander("Conversation history"):
    for item in reversed(st.session_state.history):
        st.markdown(f"**{item['time']}** — {item['query']}")
