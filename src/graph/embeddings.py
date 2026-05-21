"""Node2Vec embeddings on the Delhivery DiGraph.

Embeddings are computed once from the *training* graph and reused at
inference time. New (test-only) facilities fall back to the mean training
embedding.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import EMBEDDING_FILE, NODE2VEC_PARAMS
from src.utils.helpers import get_logger

log = get_logger("graph.embeddings")


def fit_node2vec(G, dimensions: int = NODE2VEC_PARAMS["dimensions"],
                 walk_length: int = NODE2VEC_PARAMS["walk_length"],
                 num_walks: int = NODE2VEC_PARAMS["num_walks"],
                 p: float = NODE2VEC_PARAMS["p"],
                 q: float = NODE2VEC_PARAMS["q"],
                 workers: int = NODE2VEC_PARAMS["workers"],
                 seed: int = NODE2VEC_PARAMS["seed"]) -> pd.DataFrame:
    """Train Node2Vec and return a DataFrame indexed by facility id."""
    from node2vec import Node2Vec

    log.info(f"Node2Vec: dim={dimensions} walks={num_walks} len={walk_length} p={p} q={q}")
    nv = Node2Vec(G, dimensions=dimensions, walk_length=walk_length,
                   num_walks=num_walks, p=p, q=q, workers=workers, seed=seed,
                   quiet=True)
    model = nv.fit(window=10, min_count=1, seed=seed, workers=workers, epochs=5)
    vectors = {n: model.wv[str(n)] for n in G.nodes() if str(n) in model.wv}
    log.info(f"Embeddings: covered {len(vectors)} / {G.number_of_nodes()} nodes")
    df = pd.DataFrame.from_dict(vectors, orient="index",
                                  columns=[f"emb_{i}" for i in range(dimensions)])
    df.index.name = "facility"
    return df


def save_embeddings(df: pd.DataFrame, path=EMBEDDING_FILE) -> None:
    df.reset_index().to_parquet(path, index=False)
    log.info(f"Wrote embeddings to {path}")


def load_embeddings(path=EMBEDDING_FILE) -> pd.DataFrame:
    return pd.read_parquet(path).set_index("facility")


def attach_embeddings(trips: pd.DataFrame, emb_df: pd.DataFrame,
                       prefix_src: str = "src", prefix_dst: str = "dst") -> pd.DataFrame:
    """Join source + destination embeddings onto a trip-level DataFrame.

    Missing facilities (cold start in test set) fall back to the mean embedding.
    """
    dim = emb_df.shape[1]
    fallback = emb_df.mean(axis=0).values

    src_emb = emb_df.add_prefix(f"{prefix_src}_").reindex(trips["source_center"]).reset_index(drop=True)
    dst_emb = emb_df.add_prefix(f"{prefix_dst}_").reindex(trips["destination_center"]).reset_index(drop=True)

    src_mask = src_emb.isna().any(axis=1)
    dst_mask = dst_emb.isna().any(axis=1)
    if src_mask.any():
        for i, c in enumerate(src_emb.columns):
            src_emb.loc[src_mask, c] = fallback[i]
    if dst_mask.any():
        for i, c in enumerate(dst_emb.columns):
            dst_emb.loc[dst_mask, c] = fallback[i]

    out = pd.concat([trips.reset_index(drop=True), src_emb, dst_emb], axis=1)
    return out


def attach_centrality_features(trips: pd.DataFrame, node_metrics: pd.DataFrame) -> pd.DataFrame:
    cols = ["betweenness", "pagerank", "clustering_coeff", "weighted_deg_total",
            "avg_edge_breach_rate"]
    nm = node_metrics.set_index("facility")[cols]
    src = nm.add_prefix("src_").reindex(trips["source_center"]).reset_index(drop=True)
    dst = nm.add_prefix("dst_").reindex(trips["destination_center"]).reset_index(drop=True)
    src = src.fillna(src.mean(numeric_only=True))
    dst = dst.fillna(dst.mean(numeric_only=True))
    return pd.concat([trips.reset_index(drop=True), src, dst], axis=1)
