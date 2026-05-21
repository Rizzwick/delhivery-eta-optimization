"""Build the Delhivery logistics network as a directed weighted graph.

Nodes  = facilities (source_center / destination_center IDs)
Edges  = corridors (source -> destination), aggregated over trips
Weight = median delay ratio (robust to outliers)
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from src.utils.config import GRAPH_FILE, MIN_EDGE_TRIPS
from src.utils.helpers import get_logger

log = get_logger("graph.builder")


def aggregate_edges(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate trip-level rows into one row per corridor."""
    g = df.groupby(["source_center", "destination_center"], sort=False)
    edges = g.agg(
        trip_count=("trip_uuid", "nunique" if "trip_uuid" in df.columns else "size"),
        median_delay_ratio=("delay_ratio", "median"),
        mean_delay_ratio=("delay_ratio", "mean"),
        std_delay_ratio=("delay_ratio", "std"),
        mean_actual_time=("actual_time", "mean"),
        mean_osrm_time=("osrm_time", "mean"),
        mean_osrm_distance=("osrm_distance", "mean"),
        breach_rate=("is_breach", "mean"),
        primary_route_type=("route_type", lambda s: s.mode().iat[0] if len(s) else "FTL"),
    ).reset_index()
    edges["std_delay_ratio"] = edges["std_delay_ratio"].fillna(0.0)
    return edges


def aggregate_nodes(df: pd.DataFrame) -> pd.DataFrame:
    out = df["source_center"].value_counts().rename_axis("facility").rename("out_trips")
    inn = df["destination_center"].value_counts().rename_axis("facility").rename("in_trips")
    nodes = pd.concat([out, inn], axis=1).fillna(0).astype(int).reset_index()
    nodes["total_trips"] = nodes["out_trips"] + nodes["in_trips"]

    # Attach state/city if available (use first non-null we see)
    name_lookup: dict[str, dict] = {}
    for _, row in df.iterrows():
        for side in ("source", "destination"):
            fid = row[f"{side}_center"]
            if fid not in name_lookup:
                name_lookup[fid] = {
                    "state": row.get(f"{side}_state"),
                    "city": row.get(f"{side}_city"),
                    "facility_type": row.get(f"{side}_facility_type"),
                    "name": row.get(f"{side}_name"),
                }

    nodes["state"] = nodes["facility"].map(lambda f: name_lookup.get(f, {}).get("state"))
    nodes["city"] = nodes["facility"].map(lambda f: name_lookup.get(f, {}).get("city"))
    nodes["facility_type"] = nodes["facility"].map(lambda f: name_lookup.get(f, {}).get("facility_type"))
    nodes["name"] = nodes["facility"].map(lambda f: name_lookup.get(f, {}).get("name"))
    return nodes


def build_graph(df: pd.DataFrame, min_trips: int = MIN_EDGE_TRIPS) -> nx.DiGraph:
    edges = aggregate_edges(df)
    nodes = aggregate_nodes(df)

    edges_kept = edges[edges["trip_count"] >= min_trips].copy()
    log.info(f"edges before filter: {len(edges):,}; with >= {min_trips} trips: {len(edges_kept):,}")

    G = nx.DiGraph()
    for _, r in nodes.iterrows():
        G.add_node(
            r["facility"],
            state=r["state"] if pd.notna(r["state"]) else "Unknown",
            city=r["city"] if pd.notna(r["city"]) else "Unknown",
            facility_type=r["facility_type"] if pd.notna(r["facility_type"]) else "Unknown",
            name=r["name"] if pd.notna(r["name"]) else "Unknown",
            total_trips=int(r["total_trips"]),
            in_trips=int(r["in_trips"]),
            out_trips=int(r["out_trips"]),
        )
    for _, e in edges_kept.iterrows():
        G.add_edge(
            e["source_center"], e["destination_center"],
            weight=float(e["median_delay_ratio"]),
            median_delay_ratio=float(e["median_delay_ratio"]),
            mean_delay_ratio=float(e["mean_delay_ratio"]),
            std_delay_ratio=float(e["std_delay_ratio"]),
            mean_actual_time=float(e["mean_actual_time"]),
            mean_osrm_time=float(e["mean_osrm_time"]),
            mean_osrm_distance=float(e["mean_osrm_distance"]),
            breach_rate=float(e["breach_rate"]),
            trip_count=int(e["trip_count"]),
            primary_route_type=str(e["primary_route_type"]),
        )

    log.info(f"Graph: |V|={G.number_of_nodes():,}  |E|={G.number_of_edges():,}  "
             f"density={nx.density(G):.5f}")
    return G


def save_graph(G: nx.DiGraph, path=GRAPH_FILE) -> None:
    nx.write_graphml(G, path)
    log.info(f"Wrote graph to {path}")


def summarize_graph(G: nx.DiGraph) -> dict:
    info = {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "density": nx.density(G),
        "is_weakly_connected": nx.is_weakly_connected(G),
        "n_weakly_connected_components": nx.number_weakly_connected_components(G),
        "n_strongly_connected_components": nx.number_strongly_connected_components(G),
        "avg_in_degree": float(np.mean([d for _, d in G.in_degree()])),
        "avg_out_degree": float(np.mean([d for _, d in G.out_degree()])),
    }
    return info
