"""Technology Knowledge Graph: explore observed relationships between skills and roles."""

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.components import theme, ui
from frontend.components.api import safe_get

st.title("Technology Knowledge Graph")
st.markdown('<div class="ss-sub">How skills and roles connect, based on which skills job postings ask for together. '
            'Relationships are <b>observed</b> in postings unless marked <b>taxonomy</b> (curated grouping).</div>',
            unsafe_allow_html=True)

c1, c2 = st.columns([1, 2])
dataset = c1.radio("Dataset", ["real", "original_synthetic"], horizontal=True,
                   format_func=lambda d: "Real 2023 postings" if d == "real" else "Original (synthetic)")
ov = safe_get("/api/knowledge-graph/overview", {"dataset": dataset, "top": 15})
if not ov:
    st.stop()
skills_all = sorted({r["skill"] for r in ov["top_degree"] + ov["top_betweenness"]})
search_q = c2.text_input("Find a technology", value=st.session_state.get("kg_q", "Apache Spark"), key="kg_q")
matches = safe_get("/api/knowledge-graph/search", {"q": search_q, "dataset": dataset}) if search_q else []
if not matches:
    st.info("No skill matches that search in this dataset's graph (skills need at least 100 postings).")
    st.stop()
skill = st.selectbox("Skill", [m["skill"] for m in matches],
                     format_func=lambda s: f"{s} ({next(m['postings'] for m in matches if m['skill'] == s):,} postings)")

ui.tiles([("Skills in graph", f"{ov['skills']}", f"≥ {ov['config']['min_skill_postings']} postings"),
          ("Associations", f"{ov['associations']:,}", f"lift > 1, ≥ {ov['config']['min_pair_postings']} shared postings"),
          ("Roles", f"{ov['roles']}", "requirement edges at ≥ 5% share"),
          ("Communities", f"{len(ov['communities'])}",
           f"modularity {ov['modularity']:.2f} · {len(ov.get('isolated_skills', []))} skills without associations")])

tab1, tab2, tab3 = st.tabs(["Explore a technology", "Learning path", "Structure of the market"])

with tab1:
    sub = safe_get("/api/knowledge-graph/subgraph", {"center": skill, "dataset": dataset, "k": 12})
    prof = safe_get(f"/api/knowledge-graph/skill/{skill}", {"dataset": dataset})
    if sub and prof:
        pos = {n["id"]: (n["x"], n["y"]) for n in sub["nodes"]}
        fig = go.Figure()
        for relation, color, dash, label in (("co_occurs", theme.AXIS, "solid", "co-occurs in postings (observed)"),
                                             ("requires", theme.SERIES[1], "dot", "role requires skill (observed)")):
            xs, ys = [], []
            for e in sub["edges"]:
                if e["relation"] != relation:
                    continue
                (x0, y0), (x1, y1) = pos[e["source"]], pos[e["target"]]
                xs += [x0, x1, None]
                ys += [y0, y1, None]
            if xs:
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=label, hoverinfo="skip",
                                         line=dict(color=color, width=1.5, dash=dash)))
        for kind, color, symbol, label in (("skill", theme.SERIES[0], "circle", "skill"),
                                           ("role", theme.SERIES[1], "diamond", "role")):
            ns = [n for n in sub["nodes"] if n["kind"] == kind]
            if not ns:
                continue
            fig.add_trace(go.Scatter(
                x=[n["x"] for n in ns], y=[n["y"] for n in ns], mode="markers+text", name=label,
                text=[n["label"] for n in ns], textposition="top center", textfont=dict(color=theme.INK, size=11),
                marker=dict(size=[26 if n["center"] else 14 for n in ns], color=color, symbol=symbol,
                            line=dict(color=theme.SURFACE, width=2)),
                customdata=[[n["postings"] or 0] for n in ns],
                hovertemplate="<b>%{text}</b><br>%{customdata[0]:,} postings<extra></extra>"))
        fig.update_layout(title=f"{skill}: strongest associations and roles", height=560, hovermode="closest",
                          margin=dict(l=12, r=12, t=72, b=12))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        ui.show(fig)

        cent = prof.get("centrality") or {}
        comm = prof.get("community") or {}
        ui.tiles([("Postings", f"{prof['postings']:,}", f"{prof['share'] * 100:.1f}% of postings listing skills"),
                  ("Category", prof["category"], "taxonomy (curated)"),
                  ("Degree centrality", f"{cent.get('degree_centrality', 0):.2f}", "share of skills it is associated with"),
                  ("Betweenness", f"{cent.get('betweenness', 0):.3f}", "how much it bridges skill groups"),
                  ("Community", f"#{comm.get('id', '–')}", ", ".join(comm.get("top_skills", [])[:3]))])
        left, right = st.columns(2)
        with left:
            st.markdown(f"**Skills asked for alongside {html.escape(skill)}** (observed)")
            df = pd.DataFrame(prof["associated"])
            if not df.empty:
                st.dataframe(df.assign(share=(df["share_of_this_skills_postings"] * 100).round(1),
                                       lift=df["lift"].round(2))[["skill", "share", "lift", "postings_together"]]
                             .rename(columns={"share": f"% of {skill} postings"}),
                             hide_index=True, use_container_width=True)
        with right:
            st.markdown(f"**Roles that ask for {html.escape(skill)}** (observed)")
            dr = pd.DataFrame(prof["roles"])
            if not dr.empty:
                st.dataframe(dr.assign(share=(dr["share_of_role_postings"] * 100).round(1))[["role", "share", "postings"]]
                             .rename(columns={"share": "% of role postings"}), hide_index=True, use_container_width=True)
            else:
                st.caption("No role names this skill in at least 5% of its postings.")
        ui.note("<b>Lift</b> = how many times more often two skills appear together than if they were "
                "independent. Lift above 1 is a positive association; it says nothing about which to learn first.")

with tab2:
    a, b = st.columns(2)
    start = a.text_input("From a skill you know", value="SQL", key="kg_from")
    goal = b.text_input("To a skill you want", value="PyTorch", key="kg_to")
    if start and goal:
        p = safe_get("/api/knowledge-graph/path", {"from": start, "to": goal, "dataset": dataset})
        if p and p["found"]:
            st.markdown(" → ".join(f"**{html.escape(s)}**" for s in p["path"]))
            st.dataframe(pd.DataFrame(p["steps"]).round(3), hide_index=True, use_container_width=True)
            ui.note("Each step joins two skills that postings often ask for together, passing only through skills "
                    "named in at least 1% of postings. It is a path of associations in the job market, not a "
                    "verified teaching order.")
        elif p:
            st.info("No chain of associated skills connects these two.")

with tab3:
    st.markdown("**Communities**: groups of skills that are asked for together more than with others "
                "(Louvain modularity on Jaccard similarity).")
    st.dataframe(pd.DataFrame([{"community": c["id"], "skills": c["size"],
                                "main categories": ", ".join(c["main_categories"]),
                                "most requested": ", ".join(c["top_skills"][:6])} for c in ov["communities"]]),
                 hide_index=True, use_container_width=True)
    l, r = st.columns(2)
    dfb = pd.DataFrame(ov["top_betweenness"])
    dfd = pd.DataFrame(ov["top_degree"])
    with l:
        ui.show(ui.bar_h(dfb.head(12), "skill", "betweenness", "Bridging skills (betweenness centrality)",
                         value_fmt="num"))
    with r:
        ui.show(ui.bar_h(dfd.head(12), "skill", "degree_centrality", "Most connected skills (degree centrality)",
                         value_fmt="num", color=theme.SERIES[2]))
