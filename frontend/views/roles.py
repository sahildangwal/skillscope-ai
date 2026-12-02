"""Role Intelligence: requested skills, skill combinations and role comparison."""

import pandas as pd
import streamlit as st

from frontend.components import theme, ui
from frontend.components.api import safe_get

scope = ui.scope_selector()
if scope is None:
    st.stop()
ui.header("Role Intelligence", "What each role asks for, which skills come together, and how roles differ.", scope)

roles = safe_get("/api/analytics/roles", scope.params())
if not roles or not roles["roles"]:
    st.stop()
names = [r["role"] for r in roles["roles"]]
counts = {r["role"]: r["postings"] for r in roles["roles"]}
role = st.selectbox("Role", names, format_func=lambda r: f"{r}  ({counts[r]:,} postings)")
params = scope.params(role=role)

tab1, tab2, tab3 = st.tabs(["Requested skills", "Skill combinations", "Compare roles"])

with tab1:
    top = safe_get("/api/analytics/skills", params | {"limit": 20})
    if top and top["skills"]:
        df = pd.DataFrame(top["skills"])
        left, right = st.columns([1.2, 1])
        with left:
            ui.show(ui.bar_h(df, "skill", "share", f"Top skills for {role}", hover_extra=["postings"]))
        with right:
            by_cat = df.groupby("category", as_index=False)["postings"].sum().sort_values("postings", ascending=False)
            st.markdown("**Top-20 skills by category**")
            st.dataframe(by_cat.rename(columns={"postings": "skill mentions"}), hide_index=True,
                         use_container_width=True)
            ui.note(f"Shares are out of {top['total_postings']:,} {role} postings in this scope.")
        ui.table_view(df.assign(share=df["share"].map(ui.pct)))

with tab2:
    combos = safe_get("/api/analytics/combinations", params | {"limit": 20})
    if combos and combos["pairs"]:
        dfp = pd.DataFrame(combos["pairs"])
        dfp["pair"] = dfp["skill_a"] + " + " + dfp["skill_b"]
        ui.show(ui.bar_h(dfp.head(15), "pair", "share", f"Most common skill pairs in {role} postings",
                         hover_extra=["postings"]))
        st.dataframe(dfp.assign(share=dfp["share"].map(ui.pct), lift=dfp["lift"].round(2))
                     [["skill_a", "skill_b", "postings", "share", "lift"]],
                     hide_index=True, use_container_width=True)
        ui.note("<b>Lift</b> = how much more often two skills appear together than if they were independent. "
                "Lift > 1 means they tend to be asked for together.")
    else:
        st.info("No skill pairs with enough postings for this role.")

    skill_opts = [s["skill"] for s in (top["skills"] if top else [])]
    if skill_opts:
        pick = st.selectbox("Skills that appear alongside…", skill_opts)
        assoc = safe_get("/api/analytics/associated", params | {"skill": pick, "limit": 15})
        if assoc and assoc["associated"]:
            dfa = pd.DataFrame(assoc["associated"])
            ui.show(ui.bar_h(dfa, "skill", "conditional_share",
                             f"Share of {pick} postings that also ask for…", color=theme.SERIES[2],
                             hover_extra=["postings"]))
            ui.table_view(dfa.assign(conditional_share=dfa["conditional_share"].map(ui.pct),
                                     lift=dfa["lift"].round(2)))

with tab3:
    others = st.multiselect("Compare with (1–3 roles)", [n for n in names if n != role],
                            default=[n for n in names if n != role][:1], max_selections=3)
    if others:
        cmp = safe_get("/api/analytics/compare-roles", scope.params(roles=[role] + others, limit=10))
        if cmp:
            group = [role] + others
            dfc = pd.DataFrame(cmp["skills"]).fillna(0.0)
            ui.show(ui.grouped_h(dfc, "skill", group, "Share of postings asking for each skill"))
            ui.table_view(dfc.assign(**{g: dfc[g].map(ui.pct) for g in group}))
            ui.note("Skills shown are the union of each role's top 10; every bar is that role's actual share.")
