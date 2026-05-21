"""Drill-down view for a single hub: incoming/outgoing corridors + KPIs."""
from __future__ import annotations

import networkx as nx
import pandas as pd
import plotly.express as px
import streamlit as st


def render_hub_detail(facility: str, G: nx.DiGraph, node_metrics: pd.DataFrame,
                      trips: pd.DataFrame) -> None:
    nm = node_metrics.set_index("facility")
    if facility not in nm.index:
        st.warning(f"Facility `{facility}` not in node metrics.")
        return

    row = nm.loc[facility]
    city = G.nodes[facility].get("city", "Unknown") if facility in G else "Unknown"
    state = G.nodes[facility].get("state", "Unknown") if facility in G else "Unknown"
    st.subheader(f"{city} ({state}) — `{facility}`")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Bottleneck score", f"{row['bottleneck_score']:.3f}")
    c2.metric("Betweenness", f"{row['betweenness']:.4f}")
    c3.metric("PageRank", f"{row['pagerank']:.4f}")
    c4.metric("Trips (total)", f"{int(row['total_trips']):,}")

    c1, c2, c3 = st.columns(3)
    c1.metric("In-degree", int(row["in_degree"]))
    c2.metric("Out-degree", int(row["out_degree"]))
    c3.metric("Adj. breach rate", f"{row['avg_edge_breach_rate']:.1%}")

    # Outgoing corridors
    if facility in G:
        rows = []
        for _, v, data in G.out_edges(facility, data=True):
            rows.append({
                "destination": v,
                "destination_city": G.nodes[v].get("city", "Unknown"),
                "trip_count": data["trip_count"],
                "median_delay_ratio": data["median_delay_ratio"],
                "breach_rate": data["breach_rate"],
                "route_type": data["primary_route_type"],
            })
        out_df = pd.DataFrame(rows).sort_values("median_delay_ratio", ascending=False)

        rows_in = []
        for u, _, data in G.in_edges(facility, data=True):
            rows_in.append({
                "source": u,
                "source_city": G.nodes[u].get("city", "Unknown"),
                "trip_count": data["trip_count"],
                "median_delay_ratio": data["median_delay_ratio"],
                "breach_rate": data["breach_rate"],
                "route_type": data["primary_route_type"],
            })
        in_df = pd.DataFrame(rows_in).sort_values("median_delay_ratio", ascending=False)

        st.markdown("### Outgoing corridors")
        if out_df.empty:
            st.info("No outgoing corridors meet the trip-count threshold.")
        else:
            st.dataframe(out_df, use_container_width=True, hide_index=True)
            fig = px.bar(
                out_df.head(15), x="median_delay_ratio", y="destination_city",
                color="breach_rate", color_continuous_scale="Reds",
                hover_data=["destination", "trip_count", "route_type"],
                orientation="h", labels={"median_delay_ratio": "median delay ratio"},
            )
            fig.update_layout(yaxis=dict(autorange="reversed"), height=400,
                              margin=dict(l=10, r=10, t=30, b=10),
                              title="Top 15 outgoing corridors by delay")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Incoming corridors")
        if in_df.empty:
            st.info("No incoming corridors meet the trip-count threshold.")
        else:
            st.dataframe(in_df, use_container_width=True, hide_index=True)

    # Trip-level delay distribution at this hub
    sub = trips[(trips["source_center"] == facility) | (trips["destination_center"] == facility)]
    if not sub.empty:
        st.markdown("### Delay-ratio distribution for trips touching this hub")
        clipped = sub["delay_ratio"].clip(upper=sub["delay_ratio"].quantile(0.99))
        fig = px.histogram(clipped, nbins=40, labels={"value": "delay_ratio"},
                            color_discrete_sequence=["#c0392b"])
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10),
                          showlegend=False, title=f"n = {len(sub):,} trips")
        st.plotly_chart(fig, use_container_width=True)
