"""Plot the Delhivery network with bottlenecks highlighted."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from src.utils.config import OUT_FIGURES
from src.utils.helpers import get_logger

log = get_logger("graph.viz")


def plot_network(G: nx.DiGraph, node_metrics: pd.DataFrame, *,
                  top_n_highlight: int = 10,
                  save_to: Path = OUT_FIGURES / "network_bottlenecks.png") -> None:
    nm = node_metrics.set_index("facility")
    top_nodes = node_metrics.head(top_n_highlight)["facility"].tolist()

    # Subgraph: top hubs + their immediate neighbors (else too dense to read)
    keep = set(top_nodes)
    for n in top_nodes:
        keep.update(G.successors(n))
        keep.update(G.predecessors(n))
    H = G.subgraph(keep).copy()
    log.info(f"plot_network: |V|={H.number_of_nodes()} |E|={H.number_of_edges()}")

    pos = nx.spring_layout(H, seed=42, k=0.5, iterations=50)
    sizes = []
    colors = []
    for n in H.nodes():
        b = float(nm.loc[n, "betweenness"]) if n in nm.index else 0.0
        br = float(nm.loc[n, "avg_edge_breach_rate"]) if n in nm.index else 0.0
        sizes.append(40 + 4000 * b)
        colors.append(br)

    fig, ax = plt.subplots(figsize=(14, 10))
    edges = nx.draw_networkx_edges(H, pos, alpha=0.15, arrows=False, ax=ax,
                                     edge_color="#888888", width=0.6)
    nodes = nx.draw_networkx_nodes(H, pos, node_size=sizes, node_color=colors,
                                     cmap="Reds", vmin=0, vmax=max(colors) or 1,
                                     ax=ax, edgecolors="black", linewidths=0.4)
    # Label only top bottlenecks
    top_set = set(top_nodes)
    labels = {n: (G.nodes[n].get("city") or n)[:12] for n in H.nodes() if n in top_set}
    nx.draw_networkx_labels(H, pos, labels=labels, font_size=8, font_weight="bold",
                              ax=ax)
    ax.set_title(f"Delhivery network — top {top_n_highlight} bottleneck hubs "
                 f"(size = betweenness, color = avg corridor breach rate)")
    ax.axis("off")
    plt.colorbar(nodes, ax=ax, label="Avg adjacent corridor breach rate", shrink=0.7)
    fig.tight_layout()
    fig.savefig(save_to, dpi=140)
    plt.close(fig)
    log.info(f"Saved {save_to}")


def plot_top_corridors(corridor_df: pd.DataFrame, *, save_to: Path = OUT_FIGURES / "top_corridors.png",
                        top_n: int = 20) -> None:
    df = corridor_df.head(top_n).copy()
    if df.empty:
        log.info("No delayed corridors above threshold; skipping plot")
        return
    df["label"] = (df["source"].astype(str).str[-6:] + " → " + df["destination"].astype(str).str[-6:])

    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(df["label"], df["delay_impact"],
                    color=plt.cm.Reds(df["median_delay_ratio"] / df["median_delay_ratio"].max()))
    ax.set_xlabel("Total delay impact  =  trip_count × (median delay ratio − 1)")
    ax.set_title(f"Top {top_n} chronically delayed corridors")
    ax.invert_yaxis()
    for bar, ratio in zip(bars, df["median_delay_ratio"]):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                f"  {ratio:.2f}x", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(save_to, dpi=140)
    plt.close(fig)
    log.info(f"Saved {save_to}")


def plot_bottleneck_bars(node_metrics: pd.DataFrame, *,
                          top_n: int = 10,
                          save_to: Path = OUT_FIGURES / "top_hubs_bottleneck.png") -> None:
    df = node_metrics.head(top_n).copy()
    df["label"] = df.apply(lambda r: f"{(r['city'] or 'Unknown')[:14]} ({str(r['facility'])[-5:]})", axis=1)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(df["label"], df["bottleneck_score"], color="#c0392b")
    ax.set_xlabel("Composite bottleneck score")
    ax.set_title(f"Top {top_n} bottleneck hubs in Delhivery's network")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(save_to, dpi=140)
    plt.close(fig)
    log.info(f"Saved {save_to}")
