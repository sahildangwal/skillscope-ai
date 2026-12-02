"""Executive Overview: headline metrics, top skills, categories, volume, data quality."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.components import theme, ui
from frontend.components.api import safe_get

scope = ui.scope_selector()
if scope is None:
    st.stop()
ui.header("Executive Overview", "What the job postings in this scope ask for, at a glance.", scope)

ov = safe_get("/api/analytics/overview", scope.params())
skills = safe_get("/api/analytics/skills", scope.params(limit=15))
cats = safe_get("/api/analytics/categories", scope.params())
if not (ov and skills and cats):
    st.stop()

ui.tiles([
    ("Job postings", ui.num(ov["postings"]), f"{ov['date_min']} → {ov['date_max']}"),
    ("Distinct skills found", f"{ov['distinct_skills']:,}", "canonical taxonomy skills"),
    ("Roles", f"{ov['roles']:,}", f"{ui.num(ov['companies'])} companies"),
    ("Postings with ≥1 skill", ui.pct(ov["share_with_skills"]),
     "by definition in this scope" if scope.skills_listed_only else f"{ui.num(ov['postings_with_skills'])} postings"),
    ("Distinct texts", ui.num(ov["distinct_texts"]), "identical texts stored once"),
])

left, right = st.columns([1.15, 1])
with left:
    df = pd.DataFrame(skills["skills"])
    if df.empty:
        st.info("No skills found for this scope.")
    else:
        ui.show(ui.bar_h(df, "skill", "share", "Most requested skills (share of postings)",
                         hover_extra=["postings"]))
        ui.table_view(df.assign(share=df["share"].map(ui.pct))[["skill", "category", "postings", "share"]])
with right:
    dfc = pd.DataFrame(cats["categories"])
    if not dfc.empty:
        ui.show(ui.bar_h(dfc, "category", "share", "Postings mentioning a skill in each category",
                         hover_extra=["postings", "skills_seen"]))
        ui.table_view(dfc.assign(share=dfc["share"].map(ui.pct)))

monthly = safe_get("/api/analytics/trends", scope.params(skills=[skills["skills"][0]["skill"]])) \
    if skills["skills"] else None
if monthly:
    m = pd.DataFrame(monthly["months"])
    if not m.empty:
        m["month"] = pd.to_datetime(m["month"])
        fig = go.Figure(go.Bar(x=m["month"], y=m["total"], marker=dict(color=theme.SEQ_BLUE, cornerradius=4),
                               hovertemplate="%{x|%b %Y}: %{y:,} postings<extra></extra>"))
        fig.update_layout(title="Postings per month", height=300, showlegend=False)
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(tickformat=",")
        ui.show(fig)
        if scope.is_synthetic:
            ui.note("The first and last months are partial (the data starts 15 Sep 2021 and ends 15 Sep 2023). "
                    "The original notebook compared raw yearly totals, so partial years looked like falling "
                    "demand. All shares here are computed per month against that month's postings.")

st.subheader("Data quality")
dq = ov.get("data_quality") or {}
stats = dq.get("stats") or {}
ui.tiles([
    ("Rows read", f"{dq.get('rows_read', 0):,}", dq.get("file_name")),
    ("Exact duplicates skipped", f"{dq.get('rows_duplicate', 0):,}", None),
    ("Rows rejected", f"{dq.get('rows_rejected', 0):,}", ", ".join(f"{k}: {v:,}" for k, v in
                                                                  (stats.get("rejected") or {}).items() if v) or None),
    ("Probable duplicates", f"{stats.get('probable_duplicate_extra_copies', 0):,}",
     "same title, company, location, day (kept)"),
])
warnings = {k: v for k, v in (stats.get("warnings") or {}).items() if v}
if warnings:
    ui.table_view(pd.DataFrame([{"field warning": k.replace("_", " "), "rows": v} for k, v in warnings.items()]),
                  label="Field-level warnings (rows kept, value set to empty)")
