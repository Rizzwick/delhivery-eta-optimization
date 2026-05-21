"""Delhivery Network Intelligence — Streamlit dashboard.

Run from the project root:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import networkx as nx
import pandas as pd
import plotly.express as px
import streamlit as st

from src.utils.config import (
    GRAPH_FILE, TRIP_LEVEL_FILE, OUT_BENCH, OUT_REPORTS, EMBEDDING_FILE,
)
from dashboard.components.network_view import render_network
from dashboard.components.delay_heatmap import (
    render_dow_hour_heatmap, render_state_breach_bar,
)
from dashboard.components.hub_detail import render_hub_detail


st.set_page_config(
    page_title="Delhivery Network Intelligence",
    page_icon=":truck:",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_trips() -> pd.DataFrame:
    return pd.read_parquet(TRIP_LEVEL_FILE)


@st.cache_data(show_spinner=False)
def load_node_metrics() -> pd.DataFrame:
    return pd.read_csv(OUT_BENCH / "node_metrics.csv")


@st.cache_data(show_spinner=False)
def load_corridors() -> pd.DataFrame:
    return pd.read_csv(OUT_BENCH / "top_corridors.csv")


@st.cache_data(show_spinner=False)
def load_model_comparison() -> pd.DataFrame:
    return pd.read_csv(OUT_BENCH / "model_comparison.csv")


@st.cache_data(show_spinner=False)
def load_ftl_carting() -> pd.DataFrame:
    p = OUT_BENCH / "ftl_vs_carting_corridors.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_hub_breach_share() -> pd.DataFrame:
    p = OUT_BENCH / "hub_breach_share.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_resource(show_spinner=False)
def load_graph() -> nx.DiGraph:
    return nx.read_graphml(GRAPH_FILE)


def _check_artifacts() -> list[str]:
    needed = [GRAPH_FILE, TRIP_LEVEL_FILE,
              OUT_BENCH / "node_metrics.csv",
              OUT_BENCH / "top_corridors.csv",
              OUT_BENCH / "model_comparison.csv"]
    return [str(p) for p in needed if not Path(p).exists()]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title(":truck: Delhivery Intelligence")
st.sidebar.markdown("A graph-based view of the Delhivery logistics network.")

page = st.sidebar.radio(
    "View",
    ["Overview", "Network", "Bottleneck Hubs", "Corridors", "Hub Detail",
     "FTL vs Carting", "Model Performance", "Strategy Memo"],
    index=0,
)

missing = _check_artifacts()
if missing:
    st.error(
        "Pipeline artifacts are missing — run `python scripts/run_pipeline.py` first.\n\n"
        "Missing:\n- " + "\n- ".join(missing)
    )
    st.stop()


# ---------------------------------------------------------------------------
# Common data
# ---------------------------------------------------------------------------
trips = load_trips()
nm = load_node_metrics()
corridors = load_corridors()
bench = load_model_comparison()
ftl_corridors = load_ftl_carting()
hub_breach = load_hub_breach_share()
G = load_graph()


def _kpi_row():
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Facilities (nodes)", f"{G.number_of_nodes():,}")
    c2.metric("Corridors (edges)", f"{G.number_of_edges():,}")
    c3.metric("Trips analysed", f"{len(trips):,}")
    breach = trips["is_breach"].mean()
    c4.metric("Overall breach rate", f"{breach:.1%}",
              help="actual_time > 1.20 × osrm_time")


# ===========================================================================
# OVERVIEW
# ===========================================================================
if page == "Overview":
    st.title("Delhivery Network Intelligence — Overview")
    st.caption("Graph-based ETA optimisation, bottleneck audit, and route-type recommendations.")
    _kpi_row()

    st.markdown("---")
    col1, col2 = st.columns([1.1, 1])
    with col1:
        st.subheader("Top 5 bottleneck hubs")
        top5 = nm.head(5)[["facility", "city", "state", "bottleneck_score",
                            "betweenness", "avg_edge_breach_rate", "total_trips"]].copy()
        top5["avg_edge_breach_rate"] = (top5["avg_edge_breach_rate"] * 100).round(1)
        top5 = top5.rename(columns={"avg_edge_breach_rate": "adj_breach_%"})
        st.dataframe(top5, hide_index=True, use_container_width=True)
    with col2:
        st.subheader("Model comparison")
        view = bench.copy()
        view["baseline"] = view["baseline"].round(3)
        view["graph_enhanced"] = view["graph_enhanced"].round(3)
        view["delta_pct"] = view["delta_pct"].round(2)
        st.dataframe(view, hide_index=True, use_container_width=True)

    st.markdown("---")
    st.subheader("Median delay ratio · day-of-week × hour-of-day")
    st.plotly_chart(render_dow_hour_heatmap(trips, route_type="All"),
                    use_container_width=True)

    st.markdown("---")
    st.info(
        "Use the sidebar to drill into the **network plot**, **specific hubs**, "
        "**delayed corridors**, **FTL vs Carting recommendations**, and the "
        "**strategy memo** for ops leadership."
    )


# ===========================================================================
# NETWORK
# ===========================================================================
elif page == "Network":
    st.title("Network — interactive graph view")
    _kpi_row()

    col1, col2 = st.columns([2, 1])
    with col1:
        top_n = st.slider("Highlight top-N bottleneck hubs", 5, 30, 10)
    with col2:
        max_nodes = st.slider("Max nodes shown", 50, 500, 200, step=50)

    st.plotly_chart(render_network(G, nm, top_n_highlight=top_n,
                                     max_nodes=max_nodes),
                    use_container_width=True)
    st.caption("Node size ∝ bottleneck score · color ∝ adjacent breach rate")


# ===========================================================================
# BOTTLENECK HUBS
# ===========================================================================
elif page == "Bottleneck Hubs":
    st.title("Bottleneck Hub Rankings")
    _kpi_row()

    top_n = st.slider("Show top-N hubs", 5, 50, 20)
    view = nm.head(top_n).copy()

    fig = px.bar(view, x="bottleneck_score", y="city", orientation="h",
                  color="avg_edge_breach_rate", color_continuous_scale="Reds",
                  hover_data=["facility", "state", "betweenness", "pagerank",
                              "total_trips", "clustering_coeff"],
                  labels={"bottleneck_score": "composite bottleneck score",
                          "avg_edge_breach_rate": "adj. breach rate"})
    fig.update_layout(yaxis=dict(autorange="reversed"), height=600,
                       margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Full table")
    cols = ["facility", "city", "state", "bottleneck_score",
            "betweenness", "pagerank", "clustering_coeff",
            "weighted_deg_total", "avg_edge_breach_rate", "total_trips",
            "in_degree", "out_degree"]
    st.dataframe(view[cols], hide_index=True, use_container_width=True)


# ===========================================================================
# CORRIDORS
# ===========================================================================
elif page == "Corridors":
    st.title("Chronically delayed corridors")
    _kpi_row()

    if corridors.empty:
        st.info("No corridors above the 1.20× threshold.")
    else:
        view = corridors.copy()
        view["breach_rate_%"] = (view["breach_rate"] * 100).round(1)
        view = view.drop(columns=["breach_rate"])

        col1, col2 = st.columns(2)
        with col1:
            route_filter = st.selectbox("Route type", ["All", "FTL", "Carting"])
        with col2:
            min_trips = st.slider("Min trip count", 0, 100, 0)
        v2 = view.copy()
        if route_filter != "All":
            v2 = v2[v2["primary_route_type"] == route_filter]
        v2 = v2[v2["trip_count"] >= min_trips]
        st.dataframe(v2, hide_index=True, use_container_width=True)

        fig = px.scatter(
            v2, x="trip_count", y="median_delay_ratio",
            size="delay_impact", color="breach_rate_%",
            color_continuous_scale="Reds",
            hover_data=["source", "destination", "primary_route_type"],
            labels={"trip_count": "trips", "median_delay_ratio": "median delay ratio"},
        )
        fig.update_layout(height=480, margin=dict(l=10, r=10, t=30, b=10),
                          title="Corridors — volume vs. delay (bubble = total delay impact)")
        st.plotly_chart(fig, use_container_width=True)


# ===========================================================================
# HUB DETAIL
# ===========================================================================
elif page == "Hub Detail":
    st.title("Hub drill-down")
    options = nm[["facility", "city", "state"]].copy()
    options["label"] = options.apply(
        lambda r: f"{(r['city'] or 'Unknown')} ({r['state'] or 'Unknown'}) — {r['facility']}",
        axis=1,
    )
    selection = st.selectbox(
        "Select a hub", options["label"].tolist(),
        index=0, help="Pre-sorted by bottleneck score (worst first)."
    )
    facility = options.loc[options["label"] == selection, "facility"].iloc[0]
    render_hub_detail(facility, G, nm, trips)


# ===========================================================================
# FTL vs CARTING
# ===========================================================================
elif page == "FTL vs Carting":
    st.title("FTL vs Carting — corridor-level recommendations")

    if ftl_corridors.empty:
        st.info("No corridors with both FTL and Carting trips above threshold.")
    else:
        view = ftl_corridors.copy()
        view["abs_savings"] = view["time_savings_ftl"].abs()
        view = view.sort_values("abs_savings", ascending=False)

        c1, c2, c3 = st.columns(3)
        c1.metric("Corridors compared", f"{len(view):,}")
        c2.metric("Recommend FTL", f"{(view['recommended'] == 'FTL').sum():,}")
        c3.metric("Recommend Carting", f"{(view['recommended'] == 'Carting').sum():,}")

        st.markdown("### Distribution of time savings")
        fig = px.histogram(view, x="time_savings_ftl", nbins=25,
                            color="recommended", barmode="overlay",
                            labels={"time_savings_ftl": "carting_time − ftl_time (min)"})
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Top corridors by impact")
        cols = ["source_center", "destination_center", "recommended",
                "median_time_FTL", "median_time_Carting", "time_savings_ftl",
                "breach_rate_FTL", "breach_rate_Carting", "n_FTL", "n_Carting"]
        st.dataframe(view[cols].head(30), hide_index=True, use_container_width=True)


# ===========================================================================
# MODEL PERFORMANCE
# ===========================================================================
elif page == "Model Performance":
    st.title("ETA model performance")

    st.subheader("Baseline vs Graph-Enhanced LightGBM")
    view = bench.copy()
    st.dataframe(view.round(4), hide_index=True, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        mae = view[view["metric"] == "MAE"].iloc[0]
        fig = px.bar(x=["Baseline", "Graph-enhanced"],
                      y=[mae["baseline"], mae["graph_enhanced"]],
                      color=["Baseline", "Graph-enhanced"],
                      color_discrete_sequence=["#3498db", "#e74c3c"],
                      labels={"x": "", "y": "MAE (min)"})
        fig.update_layout(showlegend=False, title="Mean Absolute Error",
                          height=380, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        w15 = view[view["metric"] == "within_15pct"].iloc[0]
        fig = px.bar(x=["Baseline", "Graph-enhanced"],
                      y=[w15["baseline"] * 100, w15["graph_enhanced"] * 100],
                      color=["Baseline", "Graph-enhanced"],
                      color_discrete_sequence=["#3498db", "#e74c3c"],
                      labels={"x": "", "y": "% within 15%"})
        fig.update_layout(showlegend=False, title="15%-accuracy",
                          height=380, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Delay-rate heatmap (day-of-week × hour-of-day)")
    route_type = st.selectbox("Filter by route type", ["All", "FTL", "Carting"])
    st.plotly_chart(render_dow_hour_heatmap(trips, route_type),
                    use_container_width=True)

    st.markdown("### Source states by breach rate")
    st.plotly_chart(render_state_breach_bar(trips), use_container_width=True)


# ===========================================================================
# STRATEGY MEMO
# ===========================================================================
elif page == "Strategy Memo":
    st.title("Strategy Memo")
    memo_path = OUT_REPORTS / "strategy_memo.md"
    if not memo_path.exists():
        st.warning("`outputs/reports/strategy_memo.md` not found. "
                   "Run `python scripts/run_pipeline.py` to generate it.")
    else:
        st.markdown(memo_path.read_text(encoding="utf-8"))
