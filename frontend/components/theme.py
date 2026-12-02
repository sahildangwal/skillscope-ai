"""Design tokens, page CSS and the Plotly chart template.

Colours are the dataviz reference palette's dark-mode steps, validated against
the #191919 chart surface (scripts/validate_palette.js: all checks pass).
Categorical slots are assigned in fixed order and follow the entity (a series
keeps its colour when filters change).
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

SURFACE = "#191919"  # chart / card surface
PAGE = "#0b0b0b"
INK = "#efefef"
INK_2 = "#9c9c9c"
GRID = "#303030"
AXIS = "#474747"
BORDER = "rgba(255,255,255,0.10)"

SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
SEQ_BLUE = "#338ced"
DIVERGING_UP = "#338ced"  # blue pole
DIVERGING_DOWN = "#eb6263"  # red pole
NEUTRAL = "#383838"
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'


def series_colors(names: list[str], order: list[str] | None = None) -> dict[str, str]:
    """Stable colour per entity: position in ``order`` (default: given order)."""
    ref = order or names
    return {n: SERIES[ref.index(n) % len(SERIES)] if n in ref else SERIES[-1] for n in names}


def _template() -> go.layout.Template:
    axis = dict(gridcolor=GRID, gridwidth=1, zeroline=False, linecolor=AXIS, linewidth=1,
                tickfont=dict(color=INK_2, size=12), title=dict(font=dict(color=INK_2, size=12)),
                ticks="", showline=True)
    return go.layout.Template(layout=dict(
        font=dict(family=FONT, color=INK, size=13),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        colorway=SERIES,
        xaxis=axis, yaxis=axis,
        margin=dict(l=12, r=24, t=48, b=12),
        title=dict(font=dict(size=15, color=INK), x=0.01, xanchor="left", y=0.97),
        legend=dict(font=dict(color=INK_2, size=12), bgcolor="rgba(0,0,0,0)", orientation="h",
                    yanchor="bottom", y=1.0, xanchor="left", x=0, title=None),
        hoverlabel=dict(bgcolor=PAGE, bordercolor=AXIS, font=dict(family=FONT, color=INK, size=12)),
        hovermode="closest",
        bargap=0.35,
    ))


pio.templates["skillscope"] = _template()
pio.templates.default = "skillscope"

CSS = f"""
<style>
:root {{ --surface:{SURFACE}; --ink:{INK}; --ink2:{INK_2}; --border:{BORDER}; --accent:{SEQ_BLUE}; }}
html, body, [class*="css"] {{ font-family: {FONT}; }}
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
h1 {{ font-size: 1.9rem !important; font-weight: 650 !important; }}
.ss-sub {{ color: var(--ink2); margin-top: -0.6rem; margin-bottom: 1.2rem; font-size: 0.98rem; }}
.ss-tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 0.4rem 0 1.2rem; }}
.ss-tile {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }}
.ss-tile .k {{ color: var(--ink2); font-size: 0.80rem; text-transform: uppercase; letter-spacing: 0.04em; }}
.ss-tile .v {{ font-size: 1.65rem; font-weight: 650; margin-top: 4px; line-height: 1.2; }}
.ss-tile .h {{ color: var(--ink2); font-size: 0.80rem; margin-top: 4px; }}
.ss-badge {{ display:inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.75rem; font-weight: 600;
             border: 1px solid var(--border); color: var(--ink2); margin-right: 6px; }}
.ss-badge.real {{ color: {STATUS['good']}; border-color: {STATUS['good']}55; }}
.ss-badge.synthetic {{ color: {STATUS['warning']}; border-color: {STATUS['warning']}55; }}
.ss-badge.planned {{ color: #9887ef; border-color: #9887ef55; }}
.ss-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; margin-bottom: 12px; }}
.ss-card .meta {{ color: var(--ink2); font-size: 0.82rem; margin-top: 6px; }}
.ss-note {{ border-left: 3px solid var(--accent); background: var(--surface); padding: 10px 14px; border-radius: 6px;
            color: var(--ink2); font-size: 0.90rem; margin: 0.4rem 0 1rem; }}
.ss-note.warn {{ border-left-color: {STATUS['warning']}; }}
div[data-testid="stPlotlyChart"] {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 6px; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid var(--border); }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
