"""Forecasting Centre: history, backtested model comparison and forecasts with intervals."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.components import theme, ui
from frontend.components.api import ApiError, get, safe_get

st.title("Forecasting Centre")
st.markdown('<div class="ss-sub">Where a skill\'s share of job postings may head next, from several models compared '
            'by backtesting. Shown with the error each model actually made on past data.</div>',
            unsafe_allow_html=True)

c1, c2, c3 = st.columns([1.2, 1.4, 1])
dataset = c1.radio("Dataset", ["real", "original_synthetic"], horizontal=True,
                   format_func=lambda d: "Real 2023 (weekly)" if d == "real" else "Original (monthly, synthetic)")
src = "lukebarousse_data_jobs" if dataset == "real" else "kaggle_job_descriptions"
top = safe_get("/api/analytics/skills", {"source": src, "skills_listed_only": dataset == "real",
                                         "it_only": dataset != "real", "limit": 60})
options = [s["skill"] for s in top["skills"]] if top else []
skill = c2.selectbox("Skill", options, index=options.index("Snowflake") if "Snowflake" in options else 0)
horizon = c3.slider("Horizon (" + ("weeks" if dataset == "real" else "months") + ")", 2, 12,
                    8 if dataset == "real" else 6)
if not skill:
    st.stop()

with st.spinner("Backtesting 7 models on this series (the first run for a skill takes about 20 s)…"):
    try:
        r = get(f"/api/forecast/skill/{skill}", {"dataset": dataset, "horizon": horizon})
    except ApiError as exc:
        st.error(str(exc))
        st.stop()

models = r["models"]
best = r["lowest_backtest_error"]
ui.note(" ".join(r["limitations"]), warn=True)

order = sorted(models, key=lambda k: models[k]["metrics"]["mae"])
chosen = st.multiselect("Models to show", order, default=list(dict.fromkeys([best, "naive"])),
                        help="Ordered by backtest error. The shaded band is the 80% and 95% interval of the first "
                             "model selected, from its own backtest errors.")
hist = pd.DataFrame(r["history"])
hist["period"] = pd.to_datetime(hist["period"])
colors = theme.series_colors(order, order)

fig = go.Figure()
if chosen:
    fc = pd.DataFrame(models[chosen[0]]["forecast"])
    fc["period"] = pd.to_datetime(fc["period"])
    for lo, hi, alpha in (("lower95", "upper95", "22"), ("lower80", "upper80", "40")):
        fig.add_trace(go.Scatter(x=list(fc["period"]) + list(fc["period"][::-1]),
                                 y=list(fc[hi]) + list(fc[lo][::-1]), fill="toself", mode="lines", line=dict(width=0),
                                 fillcolor=colors[chosen[0]] + alpha, hoverinfo="skip",
                                 name=f"{chosen[0]} {lo[-2:]}% interval"))
fig.add_trace(go.Scatter(x=hist["period"], y=hist["value"], mode="lines+markers", name="actual share",
                         line=dict(color=theme.INK, width=2), marker=dict(size=5),
                         customdata=hist[["postings", "total"]].to_numpy(),
                         hovertemplate="%{x|%d %b %Y}: %{y:.2f}%<br>%{customdata[0]:,} of %{customdata[1]:,} "
                                       "postings<extra></extra>"))
for name in chosen:
    fc = pd.DataFrame(models[name]["forecast"])
    fc["period"] = pd.to_datetime(fc["period"])
    x = [hist["period"].iloc[-1], *fc["period"]]
    y = [hist["value"].iloc[-1], *fc["value"]]
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=f"{name} forecast",
                             line=dict(color=colors[name], width=2, dash="dash"), marker=dict(size=6),
                             hovertemplate=f"{name}: %{{y:.2f}}%<extra></extra>"))
fig.add_vline(x=hist["period"].iloc[-1], line_color=theme.AXIS, line_width=1)
fig.update_layout(title=f"{skill}: share of postings (%), history and forecast", height=460, hovermode="x unified",
                  margin=dict(l=12, r=24, t=72, b=40))
fig.update_yaxes(ticksuffix="%")
ui.show(fig)

m = models[best]["metrics"]
ui.tiles([("Lowest backtest error", best, models[best]["description"]),
          ("Its MAE", f"{m['mae']:.2f} pp", "mean absolute error, percentage points"),
          ("vs naive", f"{(1 - m['relative_mae']) * 100:+.0f}%" if best != "naive" else "–",
           "error reduction vs last value" if r["beats_naive"] else "no model beat the naive baseline"),
          ("Backtest", f"{r['backtest']['origins']} origins", f"trained on ≥ {r['backtest']['min_train']} periods")])

left, right = st.columns(2)
with left:
    rows = [{"model": k, "MAE (pp)": round(v["metrics"]["mae"], 3), "RMSE (pp)": round(v["metrics"]["rmse"], 3),
             "MAPE %": round(v["metrics"]["mape"], 1) if v["metrics"]["mape"] is not None else None,
             "relative MAE": round(v["metrics"]["relative_mae"], 3), "parameters": ", ".join(f"{a}={b}" for a, b in (v["params"] or {}).items())}
            for k, v in sorted(models.items(), key=lambda kv: kv[1]["metrics"]["mae"])]
    rel = pd.DataFrame(rows)
    figr = go.Figure(go.Bar(x=rel["relative MAE"], y=rel["model"], orientation="h",
                            marker=dict(color=[theme.SERIES[0] if v < 1 else theme.SERIES[7] for v in rel["relative MAE"]],
                                        cornerradius=4),
                            text=[f"{v:.2f}" for v in rel["relative MAE"]], textposition="outside", cliponaxis=False,
                            textfont=dict(color=theme.INK_2, size=11),
                            hovertemplate="<b>%{y}</b><br>relative MAE %{x:.3f}<extra></extra>"))
    figr.add_vline(x=1, line_color=theme.AXIS, line_dash="dot")
    figr.update_layout(title="Backtest error relative to naive (below 1 = better)", height=320, showlegend=False,
                       margin=dict(l=12, r=24, t=48, b=40))
    figr.update_yaxes(autorange="reversed", showgrid=False)
    ui.show(figr)
    st.dataframe(rel, hide_index=True, use_container_width=True)
with right:
    steps = pd.DataFrame([{"step": i + 1, "model": k, "mae": e} for k in chosen or [best]
                          for i, e in enumerate(models[k]["metrics"]["mae_by_step"]) if e is not None])
    if not steps.empty:
        ui.show(ui.lines(steps, "step", "mae", "model", "Backtest MAE by forecast step (pp)",
                         order=chosen or [best], y_fmt=".2f"))
    g = r["growth"]
    if g:
        gd = pd.DataFrame(g["periods"])
        st.markdown(f"**Share by {g['granularity']}** (pooled over all postings in the period)")
        if "change_pct_points" not in gd:
            gd["change_pct_points"] = None
        st.dataframe(pd.DataFrame({g["granularity"]: gd["period"], "share %": gd["share"].round(2),
                                   "change (pp)": gd["change_pct_points"].astype(float).round(2),
                                   "postings": gd["postings"], "of": gd["total"]}),
                     hide_index=True, use_container_width=True)

with st.expander("Method"):
    st.markdown(f"""
* **Series:** {"weekly" if r["frequency"] == "week" else "monthly"} share of postings naming {skill} ({len(hist)} points).
* **Models:** naive (last value), mean, drift, simple exponential smoothing, Holt damped trend, ARIMA (order by AIC
  on training data only), Prophet (trend only, no seasonality).
* **Backtest:** rolling origin with an expanding window. Each model is fitted only on data before each origin and
  forecasts the next {r['horizon']} periods, so there is no leakage from the future. MAE and RMSE are in
  percentage points; MAPE is shown only when shares are large enough for it to be meaningful.
* **Intervals:** empirical. The 80% and 95% bands are quantiles of the model's own backtest errors at each step,
  added to its forecast.
* **No model is chosen for you.** The lowest backtest error is marked, but with short series the ranking is fragile.
""")

ev = safe_get("/api/forecast/evaluation") if st.checkbox("Show evaluation across the 30 most requested skills") else None
if ev:
    for block in ev:
        st.markdown(f"**{block['dataset']}**: {block['skills']} skills, horizon {block['horizon']} "
                    f"{block['frequency']}s")
        st.dataframe(pd.DataFrame([{"model": k, "best on (skills)": v["wins"],
                                    "median relative MAE": round(v["median_relative_mae"], 3),
                                    "beats naive on": f"{v['share_beating_naive']:.0%}"}
                                   for k, v in sorted(block["summary"].items(),
                                                      key=lambda kv: kv[1]["median_relative_mae"])]),
                     hide_index=True, use_container_width=True)
