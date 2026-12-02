"""Model Evaluation: measured results only; components not yet evaluated are listed as such."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.components import theme, ui
from frontend.components.api import safe_get

st.title("Model Evaluation")
st.markdown('<div class="ss-sub">Measured quality of each model component. Only results that have actually been '
            'computed are shown.</div>', unsafe_allow_html=True)

data = safe_get("/api/evaluation/metrics")
if not data:
    st.stop()

st.subheader("Skill extraction")
se = data["skill_extraction"]
if se["status"] != "measured":
    st.info("Not evaluated yet.")
else:
    g = se["gold"]
    if g.get("review_status") != "reviewed":
        ui.note(f"Gold-standard status: <b>{g.get('review_status')}</b>. The labels were drafted by the same AI "
                "assistant that built the extractor, which can inflate scores. They need human review before "
                "these numbers are quoted as final.", warn=True)
    labels = {"original_comma_split": "Original: comma split", "original_tfidf_terms": "Original: TF-IDF terms",
              "hybrid_rule": "Hybrid: rules", "hybrid_rule_context": "Hybrid: rules + context",
              "hybrid_rule_context_semantic": "Hybrid: + semantic"}
    rows = [{"system": labels[k], "scope": "skills field", **v["test"]} for k, v in se["skills_field_only"].items()]
    rows += [{"system": labels[k], "scope": "full text", **v["test"]} for k, v in se["full_text"].items()]
    df = pd.DataFrame(rows)
    sf = df[df["scope"] == "skills field"]
    fig = go.Figure(go.Bar(
        x=sf["f1"], y=sf["system"], orientation="h",
        marker=dict(color=[theme.SERIES[1] if s.startswith("Original") else theme.SEQ_BLUE for s in sf["system"]],
                    cornerradius=4),
        text=[f"{v:.3f}" for v in sf["f1"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=theme.INK_2, size=11),
        customdata=sf[["precision", "recall"]].to_numpy(),
        hovertemplate="<b>%{y}</b><br>F1 %{x:.3f}<br>Precision %{customdata[0]:.3f}<br>"
                      "Recall %{customdata[1]:.3f}<extra></extra>"))
    fig.update_layout(title="F1 on the held-out test split (skills field)", height=320, showlegend=False,
                      margin=dict(l=12, r=24, t=48, b=40))
    fig.update_xaxes(range=[0, 1.1], showline=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    ui.show(fig)
    st.caption("Orange = the original notebook's methods; blue = the new hybrid extractor.")
    st.dataframe(df[["scope", "system", "precision", "recall", "f1", "tp", "fp", "fn"]], hide_index=True,
                 use_container_width=True)
    ui.tiles([
        ("Test documents", str(g["documents"]["test"]), f"{g['documents']['dev']} dev documents"),
        ("Test labels", f"{g['labels_full_text']['test']}", "full text"),
        ("Semantic threshold", str(se["semantic"]["threshold"]), "tuned on dev only"),
        ("Labels outside taxonomy", str(len(g["labels_not_in_taxonomy"])), "counted as misses"),
    ])
    cat = pd.DataFrame([{"category": k, **v} for k, v in se["test_per_category_recall"].items()])
    ui.table_view(cat, label="Test recall by skill category")
    if "run1" in se:
        r1 = se["run1"]
        ui.note(f"The test split was scored twice. Run 1 (strictest held-out estimate): hybrid rules + context F1 "
                f"{r1['skills_field_only']['hybrid_rule_context']['test']['f1']:.3f} (skills field), "
                f"{r1['full_text']['hybrid_rule_context']['test']['f1']:.3f} (full text). Changes between runs "
                "were driven by dev-split errors only.")
    with st.expander("Methodology"):
        st.markdown("""
* **Corpus:** the 79 distinct texts of the original project's IT subset, split 41 dev / 38 test by a hash of the role.
* **Metrics:** micro precision, recall and F1 over (document, skill) pairs.
* **Baselines** re-implement the original notebook exactly. Their output is mapped through the taxonomy, which
  favours them; strings that map to no skill count as false positives.
* **Limitations:** short, templated synthetic texts, so real-world performance will be lower. The labels were
  written by the same assistant that wrote the rules. Full report: `docs/evaluation/skill_extraction.md`.
""")

fc = data.get("forecasting", {})
if fc.get("status") == "measured":
    st.subheader("Forecasting (rolling-origin backtest)")
    st.markdown('<div class="ss-sub">Each model is fitted only on data before each forecast origin. Relative MAE is '
                'the model\'s error divided by the naive (last value) error: below 1 beats naive.</div>',
                unsafe_allow_html=True)
    cols = st.columns(len(fc["runs"]))
    for col, run in zip(cols, fc["runs"]):
        with col:
            st.markdown(f"**{run['dataset']}**: {run['skills']} most requested skills, {run['frequency']}ly shares, "
                        f"horizon {run['horizon']}")
            st.dataframe(pd.DataFrame([{"model": k, "best on": v["wins"],
                                        "median relative MAE": round(v["median_relative_mae"], 3),
                                        "beats naive on": f"{v['share_beating_naive']:.0%}"}
                                       for k, v in sorted(run["summary"].items(),
                                                          key=lambda kv: kv[1]["median_relative_mae"])]),
                         hide_index=True, use_container_width=True)
    ui.note("Full per-skill table: docs/evaluation/forecasting.md.")

st.subheader("Other components")
other = [{"component": k.replace("_", " "), "status": v["status"].replace("_", " "), "planned measurement": v.get("planned", "")}
         for k, v in data.items() if v.get("status") != "measured"]
st.dataframe(pd.DataFrame(other), hide_index=True, use_container_width=True)
ui.note("These components are built but have no formal evaluation yet (Phase 13). Their metrics will appear here once "
        "they are measured.")
