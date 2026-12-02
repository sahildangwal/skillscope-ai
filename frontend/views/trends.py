"""Skill Trends: monthly shares and statistically tested emerging / declining skills."""

import pandas as pd
import streamlit as st

from frontend.components import ui
from frontend.components.api import safe_get

scope = ui.scope_selector()
if scope is None:
    st.stop()
ui.header("Skill Trends", "How the share of postings asking for each skill changes month by month.", scope)

roles = safe_get("/api/analytics/roles", scope.params())
role_names = [r["role"] for r in roles["roles"]] if roles else []
c1, c2 = st.columns([1, 2])
with c1:
    role = st.selectbox("Role", ["All roles"] + role_names, index=0)
role = None if role == "All roles" else role
params = scope.params(role=role)

top = safe_get("/api/analytics/skills", params | {"limit": 40})
if not top or not top["skills"]:
    st.info("No skills for this scope.")
    st.stop()
options = [s["skill"] for s in top["skills"]]
with c2:
    chosen = st.multiselect("Skills to plot (up to 6)", options, default=options[:4], max_selections=6)

if chosen:
    data = safe_get("/api/analytics/trends", params | {"skills": chosen})
    if data:
        df = pd.DataFrame(data["series"])
        if not df.empty:
            df["month"] = pd.to_datetime(df["month"])
            ui.show(ui.lines(df, "month", "share", "skill", "Share of postings per month", order=chosen))
            ui.table_view(df.assign(share=df["share"].map(ui.pct))
                          .pivot(index="month", columns="skill", values="share").reset_index())

st.subheader("Emerging, declining and stable skills")
tests = safe_get("/api/analytics/trend-tests", params)
if not tests:
    st.stop()
res = pd.DataFrame(tests["skills"])
m = tests["method"]
counts = res["status"].value_counts().to_dict()
ui.tiles([
    ("Months analysed", str(tests["months"]), " → ".join(map(str, tests["period"] or []))),
    ("Emerging", str(counts.get("emerging", 0)), f"significant, ≥ +{m['min_relative_change']:.0%}"),
    ("Declining", str(counts.get("declining", 0)), f"significant, ≤ −{m['min_relative_change']:.0%}"),
    ("Stable", str(counts.get("stable", 0)), "no significant change"),
    ("Not enough data", str(counts.get("insufficient data", 0)), f"< {m['min_postings']} postings"),
])

sig = res[res["status"].isin(["emerging", "declining"])]
if sig.empty:
    ui.note("No skill shows a statistically significant trend of at least "
            f"{m['min_relative_change']:.0%} in this scope." + (
                " This is expected for the original synthetic dataset, which has no time signal: the method "
                "finds no trends where none exist." if scope.is_synthetic else ""))
else:
    # The most-requested significant skills: relative changes of niche skills are large but noisy.
    show_n = sig.sort_values("postings", ascending=False).head(24)
    ui.show(ui.diverging_h(show_n, "skill", "relative_change",
                           f"Fitted change in share over the period: {len(show_n)} most-requested significant skills"))
if not scope.is_synthetic:
    ui.note("<b>Read with care.</b> This dataset covers one year (2023). Over the year the provider also listed "
            "slightly fewer skills per posting (about 5.4 → 5.2), which pushes every skill's share down a little. "
            "That effect cannot be separated from real change, so read declines of 10–15% cautiously. "
            "Per-role views are more reliable than all roles together, because the mix of roles also changes "
            "over time.", warn=True)

table = res.copy()
for c in ("mean_share", "share_start_fitted", "share_end_fitted"):
    if c in table:
        table[c] = table[c].map(lambda v: ui.pct(v) if pd.notna(v) else "–")
if "relative_change" in table:
    table["relative_change"] = table["relative_change"].map(lambda v: f"{v:+.1%}" if pd.notna(v) else "–")
for c in ("p_value", "q_value"):
    if c in table:
        table[c] = table[c].map(lambda v: f"{v:.2g}" if pd.notna(v) else "–")
status = st.multiselect("Show", ["emerging", "declining", "stable", "insufficient data"],
                        default=["emerging", "declining"])
cols = [c for c in ["skill", "status", "postings", "mean_share", "share_start_fitted", "share_end_fitted",
                    "relative_change", "q_value"] if c in table]
st.dataframe(table[table["status"].isin(status)][cols], hide_index=True, use_container_width=True)

with st.expander("Method"):
    st.markdown(f"""
* **Measure:** for each month, the share of postings in scope that mention the skill. Shares, not counts, are
  compared, so months with more postings do not look like growth. This fixes the original notebook's
  partial-year bias.
* **Test:** {m['test']} on monthly counts, a standard test for a linear trend in proportions, with
  {m['correction']} correction across all skills tested (q < {m['alpha']}).
* **Effect size:** a weighted straight line through the monthly shares. *Relative change* = fitted last month ÷
  fitted first month − 1. With hundreds of thousands of postings, tiny changes are statistically significant, so
  a skill must also change by at least {m['min_relative_change']:.0%} to be labelled emerging or declining.
* Skills with fewer than {m['min_postings']} postings in scope are not tested.
* These are **historical** trends, not forecasts. Forecasting is a separate, planned module.
""")
