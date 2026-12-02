"""Career Recommendations: roles that fit your skills, with a learning roadmap."""

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.components import theme, ui
from frontend.components.api import ApiError, post, safe_get

st.title("Career Recommendations")
st.markdown('<div class="ss-sub">Enter the skills you have. Each role is scored by how well your skills cover what '
            'its job postings ask for, with the gaps to close in priority order.</div>', unsafe_allow_html=True)

top = safe_get("/api/analytics/skills", {"source": "lukebarousse_data_jobs", "skills_listed_only": True, "limit": 120})
options = [s["skill"] for s in top["skills"]] if top else []
c1, c2 = st.columns([2, 1])
imported = st.session_state.get("resume_skills")
if imported:
    st.caption(f"Skills imported from your resume analysis ({len(imported)}).")
default = [s for s in imported if s in options] if imported else ["Python", "SQL", "Pandas"]
picked = c1.multiselect("Your skills", options, default=default)
extra = c2.text_input("Other skills (comma-separated, any wording)",
                      value=", ".join(s for s in (imported or []) if s not in options),
                      placeholder="e.g. ML, postgres, spark streaming")
dataset = st.radio("Compare against", ["real", "original_synthetic"], horizontal=True,
                   format_func=lambda d: "Real 2023 roles (10)" if d == "real" else "Original IT roles (synthetic)")
skills = picked + [s.strip() for s in extra.split(",") if s.strip()]
if not skills:
    st.info("Add at least one skill.")
    st.stop()
if not st.button("Recommend roles", type="primary"):
    st.stop()

with st.spinner("Scoring roles against job-posting requirements…"):
    try:
        r = post("/api/recommendations/generate", {"skills": skills, "dataset": dataset, "top_k": 5})
    except ApiError as exc:
        st.error(str(exc))
        st.stop()

mapped = [f"{i['input']} → {i['skill']}" for i in r["input"] if i["skill"] and i["input"].lower() != i["skill"].lower()]
st.caption("Recognised: " + ", ".join(r["recognised_skills"])
           + (f" · interpreted: {'; '.join(mapped)}" if mapped else "")
           + (f" · not recognised: {', '.join(r['unrecognised'])}" if r["unrecognised"] else ""))
ui.note(r["disclaimer"], warn=True)

recs = r["recommendations"]
comp_names = list(r["weights"])
fig = go.Figure()
for i, c in enumerate(comp_names):
    fig.add_trace(go.Bar(
        y=[x["role"] for x in recs][::-1], x=[100 * r["weights"][c] * x["components"][c] for x in recs][::-1],
        name=f"{c} (×{r['weights'][c]:.2f})", orientation="h",
        marker=dict(color=theme.SERIES[i], line=dict(color=theme.SURFACE, width=2)),
        hovertemplate=f"<b>%{{y}}</b><br>{c}: %{{x:.1f}} points<extra></extra>"))
fig.update_layout(barmode="stack", title="Compatibility score and its components (0-100)",
                  height=120 + 60 * len(recs), margin=dict(l=12, r=24, t=80, b=40),
                  legend=dict(traceorder="normal"))
fig.update_xaxes(range=[0, 100])
ui.show(fig)

for rank, rec in enumerate(recs, 1):
    with st.expander(f"#{rank} {rec['role']} · {rec['score']:.1f} / 100 · {rec['role_postings']:,} postings",
                     expanded=rank == 1):
        comp = rec["components"]
        ui.tiles([("Core-skill coverage", ui.pct(comp["coverage"]), "importance-weighted"),
                  ("Essential skills held", ui.pct(comp["essential"]), "skills in ≥ 30% of postings"),
                  ("Profile similarity", f"{comp['semantic']:.2f}", "embedding cosine"),
                  ("Demand", f"{comp['demand']:.2f}", "relative posting volume"),
                  ("Momentum", f"{comp['momentum']:.2f}", "0.5 = share of postings unchanged")])
        left, right = st.columns([1, 1.4])
        with left:
            st.markdown("**Core skills of this role**")
            core = pd.DataFrame(rec["core_skills"])
            core["% of postings"] = (core["share_of_role_postings"] * 100).round(1)
            core["you have it"] = core["have"].map({True: "yes", False: ""})
            st.dataframe(core[["skill", "% of postings", "you have it"]], hide_index=True, use_container_width=True)
        with right:
            st.markdown("**Learning roadmap**")
            for m in rec["missing_skills"]:
                st.markdown(
                    f'<div class="ss-card"><span class="ss-badge">Step {m["step"]}</span>'
                    f'<span class="ss-badge">Priority {m["priority"]}</span>'
                    + (f'<span class="ss-badge">{html.escape(m["trend"])}</span>' if m["trend"] in ("emerging", "declining") else "")
                    + f'<div style="margin-top:6px"><b>{html.escape(m["skill"])}</b> · {html.escape(m["category"] or "")}</div>'
                    f'<div class="meta">{html.escape("; ".join(m["reasons"]))}.</div>'
                    + (f'<div class="meta">Project idea (curated): {html.escape(m["project_idea"])}</div>'
                       if m.get("project_idea") and m["priority"] == 1 else "")
                    + "</div>", unsafe_allow_html=True)
            if not rec["missing_skills"]:
                st.success("You already have every core skill of this role.")
        if rec["evidence_postings"]:
            st.markdown(f"**Real postings for this role that ask for {html.escape(rec['missing_skills'][0]['skill'])} "
                        "and overlap most with your skills**")
            st.dataframe(pd.DataFrame(rec["evidence_postings"])[["job_title", "company", "country", "posted_date",
                                                                  "skills", "overlap"]],
                         hide_index=True, use_container_width=True)

with st.expander("How the score is calculated"):
    st.markdown(r["method"].replace("\n", "  \n"))
    st.markdown("Priorities: **1** = named in ≥ 30% of the role's postings, **2** = 15–30%, **3** = 10–15%. Within a "
                "priority, skills are ordered by how often the role asks for them; ties go to skills that often "
                "appear alongside one you already have.")
