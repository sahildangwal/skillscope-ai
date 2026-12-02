"""Ask the Data: natural language -> safe SQL -> results, chart and explanation."""

import html

import pandas as pd
import streamlit as st

from frontend.components import ui
from frontend.components.api import ApiError, post, safe_get

st.title("Ask the Data")
st.markdown('<div class="ss-sub">Ask an analytical question. It is translated into SQL, checked for safety, run '
            'read-only against the job-posting database, and the result is charted and explained. The SQL is always '
            'shown so you can check it.</div>', unsafe_allow_html=True)

EXAMPLES = [
    "Show me the top 10 skills in data engineering jobs in 2023.",
    "Which skills have grown the fastest?",
    "Find the most common skill combinations.",
    "Which countries post the most data scientist jobs?",
]
cols = st.columns(len(EXAMPLES))
for i, ex in enumerate(EXAMPLES):
    if cols[i].button(ex, key=f"nlx{i}", use_container_width=True):
        st.session_state.nl2sql_q = ex

question = st.text_input("Question", key="nl2sql_q", placeholder="e.g. Which cloud platforms do data engineers need?")
if not question:
    with st.expander("What can be queried?"):
        schema = safe_get("/api/nl2sql/schema")
        if schema:
            st.code(schema["description"], language="text")
    st.stop()

with st.spinner("Writing SQL, validating it and running it read-only…"):
    try:
        r = post("/api/nl2sql/query", {"question": question})
    except ApiError as exc:
        st.error(str(exc))
        st.stop()

badge = {"ok": "Answered", "cannot_answer": "Cannot answer from this data", "failed": "No safe query produced",
         "unsupported": "Not supported without an LLM"}[r["status"]]
st.markdown(f'<span class="ss-badge">{html.escape(badge)}</span><span class="ss-badge">SQL by '
            f'{"LLM" if r["generator"] == "llm" else "rule-based generator"}</span>'
            + (f'<span class="ss-badge">{r["elapsed_seconds"]}s</span>' if r.get("elapsed_seconds") else ""),
            unsafe_allow_html=True)
for w in r.get("warnings", []):
    st.caption(f"⚠ {w}")

if r["status"] != "ok":
    st.info(r.get("message", ""))
    if r.get("attempts"):
        with st.expander("Attempts"):
            for a in r["attempts"]:
                st.code(a["sql"], language="sql")
                st.caption(f"{a['status']}: {a.get('error', '')}")
    st.stop()

st.markdown(r["explanation"])
df = pd.DataFrame(r["rows"], columns=r["columns"])
chart = r.get("chart")
if chart and not df.empty:
    if chart["type"] == "bar":
        top = df.head(20)
        ui.show(ui.bar_h(top, chart["x"], chart["y"], f"{chart['y'].replace('_', ' ')} by {chart['x'].replace('_', ' ')}",
                         value_fmt="num"))
    elif chart["type"] == "line":
        d = df.copy()
        d[chart["x"]] = pd.to_datetime(d[chart["x"]])
        if chart.get("series"):
            order = list(dict.fromkeys(d[chart["series"]]))[:6]
            ui.show(ui.lines(d[d[chart["series"]].isin(order)], chart["x"], chart["y"], chart["series"],
                             chart["y"].replace("_", " "), order=order, y_fmt=","))
        else:
            d["series"] = chart["y"]
            ui.show(ui.lines(d, chart["x"], chart["y"], "series", chart["y"].replace("_", " "),
                             order=[chart["y"]], y_fmt=","))
    elif chart["type"] == "grouped_bar":
        groups = list(dict.fromkeys(df[chart["series"]]))[:4]
        wide = (df[df[chart["series"]].isin(groups)]
                .pivot_table(index=chart["x"], columns=chart["series"], values=chart["y"], aggfunc="first")
                .reset_index().fillna(0).head(12))
        if len(groups) >= 2:
            ui.show(ui.grouped_h(wide, chart["x"], groups, chart["y"].replace("_", " ")))
st.dataframe(df, hide_index=True, use_container_width=True)
st.caption(f"{r['row_count']} row(s)" + (" (limit reached)" if r["truncated"] else ""))

with st.expander("SQL and safety checks", expanded=False):
    st.code(r["sql"], language="sql")
    st.markdown("**Checks passed:**\n" + "\n".join(f"- {c}" for c in r["checks"]))
    st.markdown("**Executed as:** a SELECT-only database role in a read-only transaction with a 30 s timeout. "
                "Text values were sent as bound parameters:")
    st.json(r["params"])
    if len(r["attempts"]) > 1:
        st.markdown("**Repair history:**")
        for a in r["attempts"]:
            st.caption(f"{a['status']}: {a.get('error', '')}")
