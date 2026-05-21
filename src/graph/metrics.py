"""Centrality + bottleneck scoring on the Delhivery network graph."""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from src.utils.helpers import get_logger

log = get_logger("graph.metrics")


def _minmax(x: pd.Series) -> pd.Series:
    rng = x.max() - x.min()
    if rng == 0 or np.isnan(rng):
        return pd.Series(np.zeros(len(x)), index=x.index)
    return (x - x.min()) / rng


def compute_node_metrics(G: nx.DiGraph, *, betweenness_k: int | None = None) -> pd.DataFrame:
    """Return one row per node with centrality features.

    `betweenness_k` lets you sample sources for approximate betweenness on large
    graphs. None = exact (use only for graphs with < 5k nodes).
    """
    log.info("Computing degree / pagerank ...")
    indeg = dict(G.in_degree())
    outdeg = dict(G.out_degree())

    # Weighted degree: sum of edge median_delay_ratio over outgoing + incoming
    wdeg_out = {n: 0.0 for n in G.nodes()}
    wdeg_in = {n: 0.0 for n in G.nodes()}
    breach_sum = {n: 0.0 for n in G.nodes()}
    breach_n = {n: 0 for n in G.nodes()}
    for u, v, data in G.edges(data=True):
        w = data.get("median_delay_ratio", 1.0)
        wdeg_out[u] = wdeg_out.get(u, 0.0) + w
        wdeg_in[v] = wdeg_in.get(v, 0.0) + w
        br = data.get("breach_rate", 0.0)
        breach_sum[u] += br
        breach_n[u] += 1
        breach_sum[v] += br
        breach_n[v] += 1

    log.info("Computing betweenness centrality ...")
    bet = nx.betweenness_centrality(G, k=betweenness_k, normalized=True, seed=42)

    log.info("Computing PageRank ...")
    try:
        pr = nx.pagerank(G, alpha=0.85, max_iter=200)
    except nx.PowerIterationFailedConvergence:
        pr = nx.pagerank(G, alpha=0.85, max_iter=500, tol=1e-4)

    log.info("Computing clustering coefficient ...")
    UG = G.to_undirected()
    cc = nx.clustering(UG)

    rows = []
    for n in G.nodes():
        avg_breach = breach_sum[n] / breach_n[n] if breach_n[n] > 0 else 0.0
        rows.append({
            "facility": n,
            "state": G.nodes[n].get("state", "Unknown"),
            "city": G.nodes[n].get("city", "Unknown"),
            "facility_type": G.nodes[n].get("facility_type", "Unknown"),
            "name": G.nodes[n].get("name", "Unknown"),
            "in_degree": indeg.get(n, 0),
            "out_degree": outdeg.get(n, 0),
            "total_trips": G.nodes[n].get("total_trips", 0),
            "weighted_deg_in": wdeg_in.get(n, 0.0),
            "weighted_deg_out": wdeg_out.get(n, 0.0),
            "betweenness": bet.get(n, 0.0),
            "pagerank": pr.get(n, 0.0),
            "clustering_coeff": cc.get(n, 0.0),
            "avg_edge_breach_rate": avg_breach,
        })
    df = pd.DataFrame(rows)
    df["weighted_deg_total"] = df["weighted_deg_in"] + df["weighted_deg_out"]
    return df


def bottleneck_score(node_df: pd.DataFrame,
                      w_betweenness: float = 0.30,
                      w_weighted_deg: float = 0.25,
                      w_breach: float = 0.30,
                      w_isolation: float = 0.15) -> pd.DataFrame:
    df = node_df.copy()
    df["_n_bet"] = _minmax(df["betweenness"])
    df["_n_wdeg"] = _minmax(df["weighted_deg_total"])
    df["_n_breach"] = _minmax(df["avg_edge_breach_rate"])
    df["_n_isol"] = 1 - _minmax(df["clustering_coeff"])

    df["bottleneck_score"] = (
        w_betweenness * df["_n_bet"]
        + w_weighted_deg * df["_n_wdeg"]
        + w_breach * df["_n_breach"]
        + w_isolation * df["_n_isol"]
    )
    df = df.drop(columns=["_n_bet", "_n_wdeg", "_n_breach", "_n_isol"])
    return df.sort_values("bottleneck_score", ascending=False).reset_index(drop=True)


def top_delayed_corridors(G: nx.DiGraph, min_ratio: float = 1.20,
                           top_n: int = 30) -> pd.DataFrame:
    rows = []
    for u, v, data in G.edges(data=True):
        if data.get("median_delay_ratio", 0) > min_ratio:
            rows.append({
                "source": u,
                "destination": v,
                "median_delay_ratio": data["median_delay_ratio"],
                "mean_delay_ratio": data["mean_delay_ratio"],
                "trip_count": data["trip_count"],
                "breach_rate": data["breach_rate"],
                "primary_route_type": data["primary_route_type"],
                "delay_impact": data["trip_count"] * (data["median_delay_ratio"] - 1.0),
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("delay_impact", ascending=False).head(top_n).reset_index(drop=True)


def hub_breach_contribution(df_trips: pd.DataFrame) -> pd.DataFrame:
    """Share of network-wide breached trips that pass through each hub
    (counted on the source side)."""
    breaches = df_trips[df_trips["is_breach"] == 1]
    total = len(breaches)
    if total == 0:
        return pd.DataFrame(columns=["facility", "breach_count", "breach_share"])
    by_src = breaches.groupby("source_center").size().rename("breach_count")
    by_dst = breaches.groupby("destination_center").size().rename("breach_count_dst")
    combined = pd.concat([by_src, by_dst], axis=1).fillna(0)
    combined["breach_count_total"] = combined["breach_count"] + combined["breach_count_dst"]
    combined["breach_share"] = combined["breach_count_total"] / (2 * total)
    combined = combined.reset_index().rename(columns={"index": "facility",
                                                       combined.index.name or "source_center": "facility"})
    if "source_center" in combined.columns:
        combined = combined.rename(columns={"source_center": "facility"})
    return combined.sort_values("breach_share", ascending=False).reset_index(drop=True)
