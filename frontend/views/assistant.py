"""AI Job Market Assistant: grounded answers with facts, citations and evidence."""

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.components import theme, ui
from frontend.components.api import ApiError, post, safe_get

st.title("AI Job Market Assistant")
status = safe_get("/api/assistant/status") or {}
mode = (f"LLM: {status.get('provider')} · {status.get('model')}" if status.get("model")
        else "Local mode: template answers, no LLM")
st.markdown(
    '<div class="ss-sub">Ask about skills, roles and trends. Numbers come from SQL over the job-posting database; '
    f'the language model only explains them, and every answer cites its sources.</div>'
    f'<span class="ss-badge">{html.escape(mode)}</span>', unsafe_allow_html=True)

EXAMPLES = [
    "Which programming languages are most requested in data engineering jobs?",
    "What skills are frequently associated with Apache Spark?",
    "What is the difference between a data scientist and a data engineer?",
    "Which technologies have declined in popularity?",
]
LEVEL_COLOR = {"high": theme.STATUS["good"], "medium": theme.STATUS["warning"], "low": theme.STATUS["serious"],
               "insufficient": theme.STATUS["critical"]}

if "chat" not in st.session_state:
    st.session_state.chat = []  # list of {"role", "content", "entities"?, "result"?}


def render_chart(chart: dict) -> None:
    if not chart or not chart.get("rows"):
        return
    rows = pd.DataFrame(chart["rows"])
    kind = chart["type"]
    if kind == "bar":
        ui.show(ui.bar_h(rows.rename(columns={"label": "item"}), "item", "value", chart["title"]))
    elif kind == "diverging":
        ui.show(ui.diverging_h(rows, "label", "value", chart["title"]))
    elif kind == "grouped_bar":
        ui.show(ui.grouped_h(rows.head(12), "label", chart["series"], chart["title"]))
    elif kind == "line":
        rows["label"] = pd.to_datetime(rows["label"])
        ui.show(ui.lines(rows, "label", "value", "series", chart["title"], order=chart["series"]))


def render_result(r: dict) -> None:
    lvl = r["confidence"]["level"]
    st.markdown(
        f'<span class="ss-badge" style="color:{LEVEL_COLOR[lvl]};border-color:{LEVEL_COLOR[lvl]}55">'
        f'Confidence: {lvl}</span><span class="ss-badge">{"LLM answer, verified" if r["answer_mode"] == "llm" else "Template answer"}</span>'
        f'<span class="ss-badge">{r["elapsed_seconds"]}s</span>', unsafe_allow_html=True)
    for n in r["notes"]:
        ui.note(n, warn=True)
    st.markdown(r["answer"])
    for w in r["warnings"]:
        st.caption(f"⚠ {w}")
    render_chart(r["analysis"].get("chart"))
    facts = r["analysis"]["facts"]
    if facts:
        with st.expander(f"Facts used ({len(facts)}): every number traced to its SQL query"):
            st.dataframe(pd.DataFrame([{"id": f["id"], "fact": f["text"], "query": f["query"]["function"].split(".")[-1],
                                        "parameters": str(f["query"]["params"])} for f in facts]),
                         hide_index=True, use_container_width=True)
    if r["evidence"]:
        with st.expander(f"Supporting postings ({len(r['evidence'])}): hybrid retrieval, reranked"):
            for e in r["evidence"]:
                md = e["metadata"] or {}
                sc = e["scores"]
                rel = f"relevance {sc['rerank']:.2f}" if sc["rerank"] is not None else f"cosine {sc['semantic']:.2f}"
                st.markdown(
                    f'<div class="ss-card"><span class="ss-badge">{e["id"]}</span><span class="ss-badge">{rel} · '
                    f'found by {" + ".join(sc["found_by"])}</span><div style="margin-top:6px">{html.escape(e["text"])}</div>'
                    f'<div class="meta">{md.get("posting_count", 0):,} postings share this text · document '
                    f'{e["document_id"]} · {md.get("date_min")} to {md.get("date_max")}</div></div>',
                    unsafe_allow_html=True)
    with st.expander("How this answer was produced"):
        q = r["query"]
        st.markdown(
            f"* **Intent:** `{q['intent']}`  · **Dataset:** `{q['source']}`\n"
            f"* **Recognised:** roles {q['roles'] or '–'}, skills {q['skills'] or '–'}, categories {q['categories'] or '–'}"
            + (f" (carried over from the previous question: {', '.join(q['inherited_from_history'])})"
               if q["inherited_from_history"] else "") + "\n"
            f"* **Method:** {r['analysis']['method']}\n"
            f"* **Retrieval queries:** " + "; ".join(f"`{x}`" for x in q["retrieval_queries"]) + "\n"
            f"* **Confidence reasons:** " + " ".join(r["confidence"]["reasons"]) + "\n"
            + (f"* **Citation check:** cited {', '.join(r['citations']['cited']) or 'nothing'}; "
               f"unverified numbers: {', '.join(r['citations']['unverified_numbers']) or 'none'}"
               if r.get("citations") else ""))
        for lim in r["analysis"]["limitations"]:
            st.caption(f"Limitation: {lim}")


for turn in st.session_state.chat:
    with st.chat_message(turn["role"]):
        if turn["role"] == "user":
            st.markdown(turn["content"])
        else:
            render_result(turn["result"])

if not st.session_state.chat and "pending" not in st.session_state:
    st.markdown("**Try one of these:**")
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, key=f"ex{i}", use_container_width=True):
            st.session_state.pending = ex
            st.rerun()

prompt = st.chat_input("Ask about skills, roles or trends…") or st.session_state.pop("pending", None)
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    history = [{k: v for k, v in t.items() if k in ("role", "content", "entities")} for t in st.session_state.chat]
    with st.chat_message("assistant"):
        with st.spinner("Computing statistics, retrieving postings and writing the answer…"):
            try:
                result = post("/api/assistant/chat", {"message": prompt, "history": history[-8:]})
            except ApiError as exc:
                st.error(str(exc))
                st.stop()
        render_result(result)
    st.session_state.chat.append({"role": "user", "content": prompt,
                                  "entities": {k: result["query"][k] for k in ("skills", "roles", "categories", "source", "years")}})
    st.session_state.chat.append({"role": "assistant", "content": result["answer"], "result": result})

if st.session_state.chat and st.sidebar.button("Clear conversation"):
    st.session_state.chat = []
    st.rerun()
