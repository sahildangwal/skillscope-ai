"""Resume Analyser: skills, readiness for a target role, gaps and a learning roadmap."""

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.components import theme, ui
from frontend.components.api import ApiError, post_file, safe_get

st.title("Resume Analyser")
st.markdown('<div class="ss-sub">Upload a resume and pick a target role. The skills on the resume are compared with '
            'what real job postings for that role ask for.</div>', unsafe_allow_html=True)
ui.note("<b>Privacy:</b> the file is analysed in memory and is not stored or logged. Contact details are not "
        "extracted, and the resume is never sent to a language model.")

roles = safe_get("/api/resume/roles") or []
if not roles:
    st.stop()
c1, c2 = st.columns([1.2, 1])
upload = c1.file_uploader("Resume (PDF or Word .docx, up to 10 MB)", type=["pdf", "docx"])
labels = [r["label"] for r in roles]
default = labels.index("Data Engineer") if "Data Engineer" in labels else 0
choice = c2.selectbox("Target role", labels, index=default,
                      format_func=lambda l: f"{l} · {next(r['postings'] for r in roles if r['label'] == l):,} postings")
target = next(r for r in roles if r["label"] == choice)
if target["note"]:
    c2.caption(target["note"])
save = c2.checkbox("Save the derived results (skills and scores only, never the resume)", value=False)
if not upload:
    st.stop()

key = (upload.name, upload.size, choice, save)
if st.session_state.get("resume_key") != key:
    with st.spinner("Reading the resume and comparing it with job postings…"):
        try:
            r = post_file("/api/resume/analyze", upload.name, upload.getvalue(), upload.type or "",
                          {"target_role": target["role"], "dataset": target["dataset"], "save_results": save})
        except ApiError as exc:
            st.error(f"Could not analyse the file: {exc}")
            st.stop()
    st.session_state.resume_key, st.session_state.resume_result = key, r
r = st.session_state.resume_result
rd, prof = r["readiness"], r["profile"]

ui.tiles([("Readiness", f"{rd['score']:.0f} / 100", rd["band"]),
          ("Skills found", str(len(r["skills"])), f"{len(r['category_breakdown'])} categories"),
          ("Experience", f"{prof['years_experience']:g} years", f"{len(prof['experience'])} dated roles"),
          ("Education", prof["education"][0]["level"] if prof["education"] else "–", f"{len(prof['education'])} entr{'y' if len(prof['education']) == 1 else 'ies'}"),
          ("Certifications", str(len(prof["certifications"])), f"{len(prof['projects'])} projects")])
ui.note(r["disclaimer"], warn=True)

left, right = st.columns([1, 1])
with left:
    comp = rd["components"]
    names = list(rd["weights"])
    fig = go.Figure(go.Bar(
        y=[n for n in names][::-1], x=[100 * rd["weights"][n] * comp[n] for n in names][::-1], orientation="h",
        marker=dict(color=theme.SEQ_BLUE, cornerradius=4),
        text=[f"{comp[n] * 100:.0f}% × {rd['weights'][n]:.2f}" for n in names][::-1], textposition="outside",
        cliponaxis=False, textfont=dict(color=theme.INK_2, size=11),
        hovertemplate="<b>%{y}</b><br>%{x:.1f} points<extra></extra>"))
    fig.update_layout(title=f"Readiness for {r['target']['role']}: points per component", height=260,
                      showlegend=False, margin=dict(l=12, r=24, t=48, b=40))
    fig.update_xaxes(range=[0, 45])
    ui.show(fig)
with right:
    cats = pd.DataFrame(r["category_breakdown"])
    if not cats.empty:
        ui.show(ui.bar_h(cats.head(10), "category", "skills", "Skills on the resume by category",
                         value_fmt="num", color=theme.SERIES[2]))

t1, t2, t3, t4 = st.tabs(["Gaps and roadmap", "Strengths", "Skill inventory", "Profile"])
with t1:
    if not r["gaps"]:
        st.success("The resume covers every core skill of this role.")
    for g in r["gaps"]:
        stones = (f'<div class="meta">Stepping stones (associated skills): {html.escape(" → ".join(g["stepping_stones"]))}</div>'
                  if g.get("stepping_stones") else "")
        st.markdown(
            f'<div class="ss-card"><span class="ss-badge">Step {g["step"]}</span>'
            f'<span class="ss-badge">Priority {g["priority"]}</span>'
            + (f'<span class="ss-badge">{html.escape(g["trend"])}</span>' if g["trend"] in ("emerging", "declining") else "")
            + f'<div style="margin-top:6px"><b>{html.escape(g["skill"])}</b> · {html.escape(g["category"] or "")}</div>'
            f'<div class="meta">{html.escape("; ".join(g["reasons"]))}.</div>{stones}'
            + (f'<div class="meta">Project idea (curated): {html.escape(g["project_idea"])}</div>'
               if g.get("project_idea") and g["priority"] == 1 else "") + "</div>", unsafe_allow_html=True)
    if r["evidence_postings"]:
        st.markdown(f"**Real postings that ask for {html.escape(r['gaps'][0]['skill'])} and overlap most with your skills**")
        st.dataframe(pd.DataFrame(r["evidence_postings"])[["job_title", "company", "country", "posted_date",
                                                          "skills", "overlap"]], hide_index=True, use_container_width=True)
with t2:
    core = pd.DataFrame(r["core_skills"])
    core["% of postings"] = (core["share_of_role_postings"] * 100).round(1)
    core["on your resume"] = core["have"].map({True: "yes", False: ""})
    core["essential"] = core["essential"].map({True: "yes", False: ""})
    st.markdown(f"**Core skills of {html.escape(r['target']['role'])}** ({r['target']['role_postings']:,} postings)")
    st.dataframe(core[["skill", "% of postings", "essential", "on your resume"]], hide_index=True,
                 use_container_width=True)
    if r["other_skills_on_resume"]:
        st.caption("Other skills on the resume that this role rarely asks for: "
                   + ", ".join(s["skill"] for s in r["other_skills_on_resume"]))
with t3:
    inv = pd.DataFrame(r["skills"])
    if not inv.empty:
        inv["sections"] = inv["sections"].map(", ".join)
        st.dataframe(inv[["skill", "category", "mentions", "sections", "method", "evidence"]],
                     hide_index=True, use_container_width=True)
        st.caption("method: rule = taxonomy alias; context = ambiguous word confirmed by context; semantic = free "
                   "wording mapped by meaning; certification = implied by a certification.")
with t4:
    a, b = st.columns(2)
    with a:
        st.markdown("**Experience** (from dated entries)")
        for e in prof["experience"]:
            st.markdown(f"- {html.escape(e['header'] or 'role')} · {e['start'][:7]} → {e['end'][:7]} "
                        f"({e['months']} months){' · relevant' if e['relevant'] else ''}")
        st.markdown("**Education**")
        for e in prof["education"]:
            st.markdown(f"- {html.escape(e['level'])}: {html.escape(e['text'])}")
    with b:
        st.markdown("**Certifications**")
        for c in prof["certifications"]:
            st.markdown(f"- {html.escape(c['name'])}" + (f" → {html.escape(c['implies_skill'])}" if c["implies_skill"] else ""))
        st.markdown("**Projects**")
        for p in prof["projects"]:
            st.markdown(f"- {html.escape(p)}")
    st.caption(f"Sections detected: {', '.join(prof['sections_found'])}")

with st.expander("How readiness is calculated"):
    st.markdown(rd["method"].replace("\n", "  \n"))
if r.get("session_id"):
    st.caption(f"Saved derived results as session {r['session_id']}.")
if st.button("Find other roles that fit these skills"):
    st.session_state.resume_skills = [s["skill"] for s in r["skills"]]
    st.switch_page("views/careers.py")
