"""Reusable dashboard components: scope selector, headers, tiles, notes and the
chart builders used across pages (one place for mark specs)."""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.components import theme
from frontend.components.api import safe_get

# ---------------------------------------------------------------------------- formatting


def pct(x: float | None, digits: int = 1) -> str:
    return "–" if x is None else f"{x * 100:.{digits}f}%"


def num(x: float | int | None) -> str:
    if x is None:
        return "–"
    x = float(x)
    for div, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(x) >= div:
            return f"{x / div:.1f}{suffix}"
    if x.is_integer():
        return f"{x:,.0f}"
    return f"{x:,.2f}".rstrip("0").rstrip(".")  # keep small values such as 1.45 or 0.35 readable


# ---------------------------------------------------------------------------- scope


@dataclass
class Scope:
    source: str
    source_name: str
    is_synthetic: bool
    it_only: bool
    skills_listed_only: bool

    def params(self, **extra: Any) -> dict[str, Any]:
        return {"source": self.source, "it_only": self.it_only,
                "skills_listed_only": self.skills_listed_only, **extra}

    def label(self) -> str:
        parts = [self.source_name]
        if self.it_only:
            parts.append("original 32-title IT subset")
        if self.skills_listed_only:
            parts.append("postings that list skills")
        return " · ".join(parts)


def scope_selector() -> Scope | None:
    """Sidebar control shared by every analytics page (kept in session state)."""
    sources = safe_get("/api/analytics/sources")
    if not sources:
        return None
    keys = [s["key"] for s in sources]
    by_key = {s["key"]: s for s in sources}
    default = "lukebarousse_data_jobs" if "lukebarousse_data_jobs" in keys else keys[0]
    with st.sidebar:
        st.markdown("#### Data scope")
        key = st.selectbox(
            "Dataset", keys, index=keys.index(st.session_state.get("scope_source", default)),
            format_func=lambda k: ("Real · " if not by_key[k]["is_synthetic"] else "Original (synthetic) · ")
            + by_key[k]["name"], key="scope_source")
        src = by_key[key]
        it_only = False
        listed_only = False
        if src.get("has_it_subset"):
            it_only = st.toggle("Original project's IT subset", value=st.session_state.get("scope_it", True),
                                key="scope_it", help="The 32 IT job titles used by the original notebook")
        if not src["is_synthetic"]:
            listed_only = st.toggle(
                "Only postings that list skills", value=st.session_state.get("scope_listed", True),
                key="scope_listed",
                help="Shares use postings with at least one listed skill as the denominator. The data "
                     "provider listed skills less often late in 2023; this keeps that from looking "
                     "like falling demand.")
        st.caption(f"{num(src['postings'])} postings · {src['date_min']} → {src['date_max']}")
    return Scope(key, src["name"], src["is_synthetic"], it_only, listed_only)


# ---------------------------------------------------------------------------- page chrome


def header(title: str, subtitle: str, scope: Scope | None = None) -> None:
    st.title(title)
    badges = ""
    if scope is not None:
        cls, label = ("synthetic", "Synthetic data") if scope.is_synthetic else ("real", "Real postings")
        badges = f'<span class="ss-badge {cls}">{label}</span><span class="ss-badge">{html.escape(scope.label())}</span>'
    st.markdown(f'<div class="ss-sub">{html.escape(subtitle)}</div>{badges}', unsafe_allow_html=True)
    if scope is not None and scope.is_synthetic:
        note("The original dataset is synthetic: each role has one fixed text and there is no measurable change "
             "over time. Use it to reproduce the original project, not to draw market conclusions.", warn=True)


def note(text: str, warn: bool = False) -> None:
    st.markdown(f'<div class="ss-note{" warn" if warn else ""}">{text}</div>', unsafe_allow_html=True)


def tiles(items: list[tuple[str, str, str | None]]) -> None:
    cells = "".join(
        f'<div class="ss-tile"><div class="k">{html.escape(k)}</div><div class="v">{html.escape(v)}</div>'
        + (f'<div class="h">{html.escape(h)}</div>' if h else "") + "</div>"
        for k, v, h in items)
    st.markdown(f'<div class="ss-tiles">{cells}</div>', unsafe_allow_html=True)


def table_view(df: pd.DataFrame, label: str = "View as table", **kw: Any) -> None:
    with st.expander(label):
        st.dataframe(df, hide_index=True, use_container_width=True, **kw)


def planned(title: str, phase: str, summary: str, will_do: list[str], depends_on: str) -> None:
    st.title(title)
    st.markdown(f'<span class="ss-badge planned">Planned · {html.escape(phase)}</span>', unsafe_allow_html=True)
    st.markdown(f'<div class="ss-sub" style="margin-top:0.8rem">{html.escape(summary)}</div>',
                unsafe_allow_html=True)
    items = "".join(f"<li>{html.escape(x)}</li>" for x in will_do)
    st.markdown(f'<div class="ss-card"><b>What this page will do</b><ul style="margin:8px 0 0 0">{items}</ul>'
                f'<div class="meta">Builds on: {html.escape(depends_on)}</div></div>', unsafe_allow_html=True)
    note("This feature is not implemented yet, so the page shows no sample outputs. Nothing here is mocked.")


# ---------------------------------------------------------------------------- charts


def _fig_height(n: int, per: int = 28, base: int = 90) -> int:
    return max(220, base + per * n)


def bar_h(df: pd.DataFrame, label: str, value: str, title: str, value_fmt: str = "pct",
          color: str = theme.SEQ_BLUE, hover_extra: list[str] | None = None) -> go.Figure:
    """Single-series horizontal bar, largest at top. No legend (the title names it)."""
    df = df.iloc[::-1]
    text = [pct(v) if value_fmt == "pct" else num(v) for v in df[value]]
    custom = df[hover_extra].to_numpy() if hover_extra else None
    hover = f"<b>%{{y}}</b><br>{'Share' if value_fmt == 'pct' else 'Value'}: %{{text}}"
    if hover_extra:
        hover += "".join(f"<br>{c.replace('_', ' ').capitalize()}: %{{customdata[{i}]:,}}"
                         for i, c in enumerate(hover_extra))
    fig = go.Figure(go.Bar(
        x=df[value], y=df[label], orientation="h", marker=dict(color=color, cornerradius=4),
        text=text, textposition="outside", cliponaxis=False, textfont=dict(color=theme.INK_2, size=11),
        customdata=custom, hovertemplate=hover + "<extra></extra>"))
    fig.update_layout(title=title, height=_fig_height(len(df)), showlegend=False,
                      margin=dict(l=12, r=24, t=48, b=40))
    top = float(df[value].max()) if len(df) else 1.0
    fig.update_xaxes(tickformat=".0%" if value_fmt == "pct" else ",", showgrid=True, showline=False,
                     range=[0, top * 1.18 if top > 0 else 1])  # room for outside value labels
    fig.update_yaxes(showgrid=False)
    return fig


def lines(df: pd.DataFrame, x: str, y: str, series: str, title: str, order: list[str],
          y_fmt: str = ".0%") -> go.Figure:
    """Multi-series line chart: 2px lines, 8px markers, legend + end labels (≤4 series)."""
    colors = theme.series_colors(order, order)
    fig = go.Figure()
    ends: list[tuple[float, Any, str]] = []
    for name in order:
        d = df[df[series] == name].sort_values(x)
        if d.empty:
            continue
        fig.add_trace(go.Scatter(
            x=d[x], y=d[y], name=name, mode="lines+markers",
            line=dict(color=colors[name], width=2), marker=dict(size=8, color=colors[name],
                                                                  line=dict(color=theme.SURFACE, width=2)),
            hovertemplate=f"<b>{html.escape(name)}</b><br>%{{x|%b %Y}}: %{{y:{y_fmt.replace('%', '')}%}}<extra></extra>"
            if y_fmt.endswith("%") else f"<b>{html.escape(name)}</b><br>%{{x|%b %Y}}: %{{y:,}}<extra></extra>"))
        if len(order) <= 4:
            ends.append((float(d.iloc[-1][y]), d.iloc[-1][x], name))
    # End-of-line labels, nudged apart so close lines do not overprint each other.
    if ends:
        ymax = max(float(df[y].max()), 1e-9)
        gap = ymax * 0.06
        ends.sort()
        placed: list[float] = []
        for val, _, _ in ends:
            placed.append(max(val, placed[-1] + gap) if placed else val)
        for (val, xv, name), ypos in zip(ends, placed):
            fig.add_annotation(x=xv, y=ypos, text=f" {html.escape(name)}", showarrow=False, xanchor="left",
                               font=dict(color=theme.INK_2, size=11))
    fig.update_layout(title=title, height=420, hovermode="x unified",
                      margin=dict(l=12, r=110 if len(order) <= 4 else 24, t=64, b=40))
    fig.update_yaxes(tickformat=y_fmt, rangemode="tozero")
    fig.update_xaxes(showgrid=False)
    return fig


def diverging_h(df: pd.DataFrame, label: str, value: str, title: str) -> go.Figure:
    """Polarity bars: blue = increase, red = decrease, zero line as the neutral midpoint."""
    df = df.sort_values(value)
    colors = [theme.DIVERGING_UP if v >= 0 else theme.DIVERGING_DOWN for v in df[value]]
    fig = go.Figure(go.Bar(
        x=df[value], y=df[label], orientation="h", marker=dict(color=colors, cornerradius=4),
        text=[f"{v:+.0%}" for v in df[value]], textposition="outside", cliponaxis=False,
        textfont=dict(color=theme.INK_2, size=11),
        hovertemplate="<b>%{y}</b><br>Fitted change over period: %{text}<extra></extra>"))
    fig.add_vline(x=0, line_color=theme.AXIS, line_width=1)
    fig.update_layout(title=title, height=_fig_height(len(df), per=24), showlegend=False,
                      margin=dict(l=12, r=24, t=48, b=40))
    lo, hi = float(df[value].min()), float(df[value].max())
    span = max(hi, 0) - min(lo, 0) or 1
    fig.update_xaxes(tickformat="+.0%", showgrid=True, showline=False,
                     range=[min(lo, 0) - 0.22 * span, max(hi, 0) + 0.22 * span])
    fig.update_yaxes(showgrid=False)
    return fig


def grouped_h(df: pd.DataFrame, label: str, groups: list[str], title: str) -> go.Figure:
    """Grouped horizontal bars for 2–4 entities (roles), with legend."""
    colors = theme.series_colors(groups, groups)
    df = df.iloc[::-1]
    fig = go.Figure()
    # Horizontal groups stack the first trace at the bottom: add in reverse so the
    # first entity is the top bar, and reverse the legend to match.
    for g in reversed(groups):
        fig.add_trace(go.Bar(
            x=df[g], y=df[label], name=g, orientation="h", marker=dict(color=colors[g], cornerradius=4,
                                                                       line=dict(color=theme.SURFACE, width=2)),
            hovertemplate=f"<b>%{{y}}</b><br>{html.escape(g)}: %{{x:.1%}}<extra></extra>"))
    fig.update_layout(title=title, barmode="group", height=_fig_height(len(df), per=22 * len(groups) + 6),
                      bargap=0.25, bargroupgap=0.05, margin=dict(l=12, r=24, t=72, b=40),
                      legend=dict(traceorder="reversed"))
    fig.update_xaxes(tickformat=".0%", showline=False)
    fig.update_yaxes(showgrid=False)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False,
                                                           "modeBarButtonsToRemove": ["lasso2d", "select2d"]})
