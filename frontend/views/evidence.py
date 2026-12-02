"""Research & Evidence Explorer: search passages, browse postings, inspect extraction evidence."""

import html

import pandas as pd
import streamlit as st

from frontend.components import ui
from frontend.components.api import safe_get

st.title("Research & Evidence")
st.markdown('<div class="ss-sub">Inspect the job-posting records behind every number: search texts, browse '
            'postings, and see exactly which words each skill was extracted from.</div>', unsafe_allow_html=True)

sources = safe_get("/api/analytics/sources") or []
src_names = {s["key"]: s["name"] for s in sources}

tab_search, tab_browse, tab_doc = st.tabs(["Search postings", "Browse postings", "Extraction evidence"])

with tab_search:
    c1, c2, c3 = st.columns([3, 1, 1.4])
    query = c1.text_input("Search", placeholder="e.g. data engineer building pipelines on Azure with Databricks")
    mode = c2.radio("Method", ["semantic", "keyword"], horizontal=True,
                    help="Semantic: sentence-embedding similarity (FAISS). Keyword: BM25 term matching.")
    src = c3.selectbox("Dataset", ["All"] + list(src_names), format_func=lambda k: src_names.get(k, "All datasets"))
    k = st.slider("Results", 5, 30, 10)
    if query and len(query.strip()) >= 2:
        res = safe_get("/api/search", {"query": query, "mode": mode, "k": k,
                                        "source": None if src == "All" else src})
        if res is not None:
            if not res["results"]:
                st.info("No matching passages.")
            ui.note(f"Score = {res['score_meaning']}. These are retrieved records, not generated answers. "
                    "Combining both methods and answering questions is the planned AI assistant.")
            for r in res["results"]:
                md = r["metadata"] or {}
                roles = ", ".join(f"{k} ({v:,})" for k, v in list((md.get("roles") or {}).items())[:3])
                ex = "".join(
                    f"<li>{html.escape(p.get('job_title') or '–')} · {html.escape(p.get('company') or '–')} · "
                    f"{html.escape(p.get('country') or '–')} · {p.get('posted_date') or '–'} "
                    f"<span style='color:var(--ink2)'>(id {html.escape(str(p.get('source_record_id'))[:16])})</span></li>"
                    for p in r["example_postings"])
                badge = "synthetic" if r["source"] == "kaggle_job_descriptions" else "real"
                st.markdown(
                    f'<div class="ss-card"><span class="ss-badge {badge}">{html.escape(src_names.get(r["source"], r["source"]))}</span>'
                    f'<span class="ss-badge">#{r["rank"]} · score {r["score"]}</span>'
                    f'<div style="margin-top:8px">{html.escape(r["text"])}</div>'
                    f'<div class="meta">{md.get("posting_count", 0):,} postings share this text · roles: {html.escape(roles)} · '
                    f'{md.get("date_min")} → {md.get("date_max")} · document {r["document_id"]}</div>'
                    + (f'<div class="meta">Example postings:<ul style="margin:4px 0 0 0">{ex}</ul></div>' if ex else "")
                    + "</div>", unsafe_allow_html=True)

with tab_browse:
    scope = ui.scope_selector()
    if scope is not None:
        roles = safe_get("/api/analytics/roles", scope.params()) or {"roles": []}
        top = safe_get("/api/analytics/skills", scope.params(limit=100)) or {"skills": []}
        c1, c2 = st.columns(2)
        role = c1.selectbox("Role", ["All"] + [r["role"] for r in roles["roles"]], key="browse_role")
        skill = c2.selectbox("Mentions skill", ["Any"] + [s["skill"] for s in top["skills"]], key="browse_skill")
        page = st.number_input("Page", min_value=1, value=1, step=1)
        rows = safe_get("/api/evidence/postings", scope.params(
            role=None if role == "All" else role, skill=None if skill == "Any" else skill,
            limit=50, offset=(page - 1) * 50))
        if rows:
            df = pd.DataFrame(rows["postings"])
            if df.empty:
                st.info("No postings match.")
            else:
                st.dataframe(df[["source_record_id", "posted_date", "job_title", "role", "company", "country",
                                 "skills", "document_id"]], hide_index=True, use_container_width=True)
                st.caption("Newest first, 50 per page. Use a document id in the next tab to see the extraction evidence.")

with tab_doc:
    doc_id = st.number_input("Document id", min_value=1, value=1, step=1)
    ev = safe_get(f"/api/evidence/documents/{int(doc_id)}")
    if ev and ev["document"]:
        d = ev["document"]
        if d["skills_format"] == "text":
            for label, key in (("Skills", "skills_raw"), ("Description", "description_raw"),
                               ("Responsibilities", "responsibilities_raw")):
                if d.get(key):
                    st.markdown(f"**{label}:** {d[key]}")
        else:
            st.markdown(f"**Skills listed by the data provider:** `{d['skills_raw']}`")
        sk = pd.DataFrame(ev["skills"])
        if not sk.empty:
            st.dataframe(sk.rename(columns={"evidence": "matched text"}), hide_index=True, use_container_width=True)
            ui.note("<b>method</b>: rule = taxonomy alias; context = ambiguous word confirmed by context "
                    "(e.g. 'Java' near other programming skills); source = skill listed by the data provider "
                    "and normalised to the taxonomy.")
