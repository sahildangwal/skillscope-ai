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


SYS_LABEL = {"keyword": "Keyword (BM25)", "semantic": "Semantic (FAISS)", "hybrid": "Hybrid (RRF)",
             "hybrid_rerank": "Hybrid + reranker"}

ret = data.get("retrieval", {})
if ret.get("status") == "measured":
    st.subheader("Retrieval (assistant evidence search)")
    st.markdown(f'<div class="ss-sub">{ret["queries"]} queries. A passage is relevant if it meets a rule written '
                'before the systems were run: the required skills and role (real data) or a job family (original '
                'data).</div>', unsafe_allow_html=True)
    groups = [("real", "Real data"), ("synthetic", "Original data"), ("style:alias", "Synonyms / abbreviations")]
    fig = go.Figure()
    for idx, (name, label) in enumerate(SYS_LABEL.items()):
        fig.add_trace(go.Bar(x=[g[1] for g in groups], y=[ret["summary"][g[0]]["systems"][name]["ndcg@10"] for g in groups],
                             name=label, marker=dict(color=theme.SERIES[idx], cornerradius=3),
                             text=[f"{ret['summary'][g[0]]['systems'][name]['ndcg@10']:.2f}" for g in groups],
                             textposition="outside", cliponaxis=False, textfont=dict(color=theme.INK_2, size=10),
                             hovertemplate=f"<b>{label}</b><br>%{{x}}: nDCG@10 %{{y:.3f}}<extra></extra>"))
    fig.update_layout(barmode="group", title="nDCG@10 by query group (higher is better)", height=360,
                      margin=dict(l=12, r=24, t=72, b=40), bargap=0.25)
    fig.update_yaxes(range=[0, 1.1])
    ui.show(fig)
    allq = ret["summary"]["all"]["systems"]
    st.dataframe(pd.DataFrame([{"system": SYS_LABEL[k], "P@5": round(v["p@5"], 3), "P@10": round(v["p@10"], 3),
                                "MRR": round(v["mrr"], 3), "nDCG@10": round(v["ndcg@10"], 3),
                                "median ms": round(v["median_ms"])} for k, v in allq.items()]),
                 hide_index=True, use_container_width=True)
    cmp_ = ret["ndcg_comparisons"]
    ui.note("Paired bootstrap over queries (nDCG@10): " + "; ".join(
        f"{k.replace('_', ' ')} {v['mean_diff']:+.3f} [95% {v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
        for k, v in cmp_.items()) + ". An interval containing 0 means that difference is not established.")

n2 = data.get("nl2sql", {})
if n2.get("status") == "measured":
    st.subheader("Ask the Data (NL2SQL)")
    st.markdown(f'<div class="ss-sub">{n2["answerable"]} questions with hand-written reference SQL, scored by '
                f'comparing result tables (execution accuracy), and {n2["declined"]} questions that must be declined '
                '(no such data, or a write request).</div>', unsafe_allow_html=True)
    tiles = []
    for g in n2["generators"]:
        name = "Groq LLM" if g["generator"] == "llm" else "Rule-based (offline)"
        tiles.append((name, f"{g['correct']}/{g['answerable']}", f"correct results · declined "
                      f"{g['decline_accuracy']:.0%} · unsafe executed {g['unsafe_executed']}"))
    ui.tiles(tiles)
    for g in n2["generators"]:
        if g["misses"]:
            with st.expander(f"{'Groq LLM' if g['generator'] == 'llm' else 'Rule-based'}: {len(g['misses'])} "
                             "questions not matched"):
                st.dataframe(pd.DataFrame(g["misses"]), hide_index=True, use_container_width=True)
    if n2.get("run1"):
        r1 = {g["generator"]: g for g in n2["run1"]}
        if "rules" in r1:
            ui.note(f"First run of the rule-based generator: {r1['rules']['correct']}/{r1['rules']['answerable']} "
                    f"correct, {r1['rules']['decline_accuracy']:.0%} declined. It was then given general fixes "
                    "(top-N limits, single-skill questions, declining writes and missing fields) while these "
                    "questions were visible, so its current score is optimistic.")

asst = data.get("assistant", {})
if asst.get("status") == "measured":
    st.subheader("AI Job Market Assistant")
    u = asst["understanding"]
    ui.tiles([("Question understood", f"{u['all_three']:.0%}", "intent, roles and skills all correct"),
              ("Answer shown is verified", f"{asst['final_answer_verified']:.0%}",
               "every number traceable, citations valid"),
              ("LLM answer accepted", f"{asst['llm_answer_accepted']:.0%}",
               "else the verified template answer is shown"),
              ("Out-of-scope declined", f"{asst['refusal_accuracy']:.0%}", f"of {asst['out_of_scope']} questions")])
    st.dataframe(pd.DataFrame([{"id": q["id"], "question": q["question"], "confidence": q["confidence"],
                                "answer": q["answer_mode"], "verified": "yes" if q["verified"] else "no"}
                               for q in asst["per_question"]]), hide_index=True, use_container_width=True)
    if asst.get("run1"):
        r1 = asst["run1"]
        ui.note(f"First run: {r1['understanding']['all_three']:.0%} understood, {r1['refusal_accuracy']:.0%} of "
                "out-of-scope questions declined. It answered questions about occupations that are not in the data "
                "(pastry chef, airline pilot) and missed a skill named without context (Excel). Both parser bugs were "
                "fixed and the same questions rerun, so the current numbers are optimistic.")

rec = data.get("recommendations", {})
if rec.get("status") == "measured":
    st.subheader("Career recommendations")
    st.markdown(f'<div class="ss-sub">{rec["postings"]:,} held-out real postings (not used for any design '
                'decision). No hiring outcomes exist, so two checkable proxies are used.</div>',
                unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        rr = rec["role_ranking"]["methods"]
        names = {"compatibility_score": "Compatibility score", "coverage_only": "Coverage only",
                 "largest_role": "Always the largest role"}
        st.markdown("**Ranking the posting's actual role**")
        st.dataframe(pd.DataFrame([{"method": names.get(k, k), "top-1": f"{v['exact']['top1']:.1%}",
                                    "top-3": f"{v['exact']['top3']:.1%}",
                                    "top-3, seniority collapsed": f"{v['seniority_collapsed']['top3']:.1%}"}
                                   for k, v in rr.items()]), hide_index=True, use_container_width=True)
    with right:
        ns = rec["next_skill"]["methods"]
        names = {"roadmap": "Roadmap (share + affinity)", "roadmap_share_order": "Roadmap, share only (before)",
                 "role_popular": "Role's most common skills", "global_popular": "Most common skills overall",
                 "cooccurrence": "Co-occurrence only"}
        st.markdown("**Recovering a hidden skill of the posting**")
        st.dataframe(pd.DataFrame([{"method": names.get(k, k), "hit@1": f"{v['hit@1']:.1%}",
                                    "hit@5": f"{v['hit@5']:.1%}", "MRR": round(v["mrr"], 3)}
                                   for k, v in ns.items()]), hide_index=True, use_container_width=True)
    ui.note("Top-1 role accuracy is close to always guessing the largest role, because neighbouring roles (Data "
            "Analyst and Business Analyst, senior and non-senior) ask for very similar skills; top-3 is far better. "
            "The score measures skill fit, not a hiring probability.")

other = [{"component": k.replace("_", " "), "status": v["status"].replace("_", " "), "planned measurement": v.get("planned", "")}
         for k, v in data.items() if v.get("status") != "measured"]
if other:
    st.subheader("Not evaluated yet")
    st.dataframe(pd.DataFrame(other), hide_index=True, use_container_width=True)
    ui.note("Each script writes its results to backend/evaluation/results; run it to measure the component.")
