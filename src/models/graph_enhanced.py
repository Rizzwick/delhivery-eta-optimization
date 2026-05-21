"""Graph-enhanced ETA model: baseline features + node centrality + Node2Vec
embeddings (concatenated source/destination)."""
from __future__ import annotations

import lightgbm as lgb
import pandas as pd

from src.models.baseline import fit_lightgbm, evaluate
from src.utils.helpers import get_logger

log = get_logger("models.graph_enhanced")


def build_graph_features(trip_df: pd.DataFrame, node_metrics: pd.DataFrame,
                          emb_df: pd.DataFrame) -> pd.DataFrame:
    """Attach centrality + embedding columns onto a trip-level df.

    Returns a new DataFrame with the original columns plus
    src_/dst_ centrality (5 each) and src_emb_/dst_emb_ (dim each).
    """
    from src.graph.embeddings import attach_centrality_features, attach_embeddings
    out = attach_centrality_features(trip_df, node_metrics)
    out = attach_embeddings(out, emb_df, prefix_src="src_emb", prefix_dst="dst_emb")
    return out


def graph_feature_columns(emb_df: pd.DataFrame) -> list[str]:
    centrality_cols = [f"{p}_{c}" for p in ("src", "dst")
                        for c in ["betweenness", "pagerank", "clustering_coeff",
                                   "weighted_deg_total", "avg_edge_breach_rate"]]
    emb_cols = [c for c in [f"src_emb_{e}" for e in emb_df.columns] + [f"dst_emb_{e}" for e in emb_df.columns]]
    return centrality_cols + emb_cols
