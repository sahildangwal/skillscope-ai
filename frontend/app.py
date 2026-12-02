"""SkillScope AI dashboard.

Run:  streamlit run frontend/app.py   (the API must be running: uvicorn backend.main:app)
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="SkillScope AI", page_icon="◆", layout="wide",
                   initial_sidebar_state="expanded")

from frontend.components import theme  # noqa: E402

theme.inject_css()

V = ROOT / "frontend" / "views"
pages = {
    "Market analytics": [
        st.Page(V / "overview.py", title="Executive Overview", icon=":material/dashboard:", default=True),
        st.Page(V / "trends.py", title="Skill Trends", icon=":material/trending_up:"),
        st.Page(V / "roles.py", title="Role Intelligence", icon=":material/work:"),
    ],
    "Explore": [
        st.Page(V / "evidence.py", title="Research & Evidence", icon=":material/search:"),
    ],
    "AI tools": [
        st.Page(V / "assistant.py", title="AI Job Market Assistant", icon=":material/forum:"),
        st.Page(V / "nl2sql.py", title="Ask the Data (SQL)", icon=":material/database:"),
        st.Page(V / "graph.py", title="Knowledge Graph", icon=":material/hub:"),
        st.Page(V / "careers.py", title="Career Recommendations", icon=":material/route:"),
        st.Page(V / "resume.py", title="Resume Analyser", icon=":material/description:"),
    ],
    "AI tools · planned": [
        st.Page(V / "forecasting.py", title="Forecasting Centre", icon=":material/insights:"),
    ],
    "Quality": [
        st.Page(V / "evaluation.py", title="Model Evaluation", icon=":material/fact_check:"),
    ],
}

with st.sidebar:
    st.markdown("### ◆ SkillScope AI")
    st.caption("Technology job market & career intelligence")

st.navigation(pages).run()
