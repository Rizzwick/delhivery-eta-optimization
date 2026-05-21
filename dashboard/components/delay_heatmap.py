"""Delay heatmaps: day-of-week × hour-of-day, plus by-state delay ratio."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


_DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def render_dow_hour_heatmap(trips: pd.DataFrame, route_type: str | None = None) -> go.Figure:
    df = trips.copy()
    if route_type and route_type != "All":
        df = df[df["route_type"] == route_type]
    pivot = df.pivot_table(
        values="delay_ratio", index="day_of_week", columns="hour_of_day", aggfunc="median",
    )
    z = pivot.values
    fig = px.imshow(
        z, x=[str(c) for c in pivot.columns], y=[_DOW[i] for i in pivot.index],
        color_continuous_scale="RdYlGn_r", aspect="auto",
        labels=dict(x="hour-of-day", y="day-of-week", color="median delay ratio"),
    )
    fig.update_layout(
        title=f"Median delay ratio (route = {route_type or 'All'})",
        height=380, margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def render_state_breach_bar(trips: pd.DataFrame, top_n: int = 15) -> go.Figure:
    g = (
        trips.dropna(subset=["source_state"])
        .groupby("source_state")
        .agg(breach_rate=("is_breach", "mean"), trips=("trip_uuid", "count"))
        .query("trips >= 50")
        .sort_values("breach_rate", ascending=False)
        .head(top_n)
        .reset_index()
    )
    fig = px.bar(
        g, x="breach_rate", y="source_state", orientation="h",
        color="breach_rate", color_continuous_scale="Reds",
        text=g["trips"].map(lambda v: f"n={v:,}"),
        labels={"breach_rate": "SLA breach rate", "source_state": "source state"},
    )
    fig.update_layout(
        title=f"Top {top_n} source states by SLA breach rate (≥50 trips)",
        yaxis=dict(autorange="reversed"), height=480,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    fig.update_traces(textposition="outside")
    return fig
