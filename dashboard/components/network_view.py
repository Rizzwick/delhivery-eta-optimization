"""Interactive network visualisation using Plotly."""
from __future__ import annotations

import networkx as nx
import pandas as pd
import plotly.graph_objects as go


def render_network(G: nx.DiGraph, node_metrics: pd.DataFrame, *,
                    top_n_highlight: int = 10, max_nodes: int = 200) -> go.Figure:
    """Plotly network plot. Highlights top-N bottleneck hubs."""
    nm = node_metrics.set_index("facility")
    top_nodes = node_metrics.head(top_n_highlight)["facility"].tolist()

    # Keep top hubs + their neighbours so plot stays readable
    keep = set(top_nodes)
    for n in top_nodes:
        keep.update(G.successors(n))
        keep.update(G.predecessors(n))
    if len(keep) > max_nodes:
        # cap by total_trips
        ranked = sorted(keep, key=lambda x: G.nodes[x].get("total_trips", 0), reverse=True)
        keep = set(ranked[:max_nodes]) | set(top_nodes)
    H = G.subgraph(keep).copy()

    pos = nx.spring_layout(H, seed=42, k=0.6, iterations=60)
    top_set = set(top_nodes)

    edge_x, edge_y = [], []
    for u, v in H.edges():
        x0, y0 = pos[u]; x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y, mode="lines",
        line=dict(width=0.4, color="rgba(150,150,150,0.4)"),
        hoverinfo="none", showlegend=False,
    )

    nx_x, nx_y, sizes, colors, texts = [], [], [], [], []
    for n in H.nodes():
        x, y = pos[n]; nx_x.append(x); nx_y.append(y)
        b = float(nm.loc[n, "betweenness"]) if n in nm.index else 0.0
        br = float(nm.loc[n, "avg_edge_breach_rate"]) if n in nm.index else 0.0
        bs = float(nm.loc[n, "bottleneck_score"]) if n in nm.index else 0.0
        city = G.nodes[n].get("city", "Unknown")
        state = G.nodes[n].get("state", "Unknown")
        trips = G.nodes[n].get("total_trips", 0)
        sizes.append(8 + 60 * bs)
        colors.append(br)
        texts.append(
            f"<b>{city}</b> ({state})<br>id: {n}<br>"
            f"betweenness: {b:.4f}<br>breach rate (adj): {br:.1%}<br>"
            f"bottleneck score: {bs:.3f}<br>trips: {trips}"
        )

    node_trace = go.Scatter(
        x=nx_x, y=nx_y, mode="markers",
        marker=dict(size=sizes, color=colors, colorscale="Reds",
                    colorbar=dict(title="adj. breach rate", thickness=12),
                    line=dict(width=0.6, color="black"), cmin=0, cmax=max(colors) or 1),
        text=texts, hoverinfo="text", showlegend=False,
    )

    label_x, label_y, label_text = [], [], []
    for n in H.nodes():
        if n in top_set:
            x, y = pos[n]
            label_x.append(x); label_y.append(y)
            label_text.append((G.nodes[n].get("city") or "")[:12])
    label_trace = go.Scatter(
        x=label_x, y=label_y, mode="text", text=label_text,
        textfont=dict(size=11, color="black"), textposition="top center",
        hoverinfo="none", showlegend=False,
    )

    fig = go.Figure([edge_trace, node_trace, label_trace])
    fig.update_layout(
        title=f"Network — top {top_n_highlight} bottleneck hubs (size = bottleneck score)",
        margin=dict(l=10, r=10, t=40, b=10), height=640,
        plot_bgcolor="white",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig
