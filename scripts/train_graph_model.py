"""Train the graph-enhanced LightGBM model from cached graph + embeddings."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import networkx as nx
import pandas as pd

from src.utils.config import (
    TRIP_LEVEL_FILE, GRAPH_FILE, EMBEDDING_FILE, OUT_MODELS, OUT_BENCH, TEST_FRACTION,
)
from src.utils.helpers import get_logger, timed
from src.data.feature_engineering import build_feature_matrix
from src.models.baseline import time_split, fit_lightgbm, evaluate, save_model
from src.models.graph_enhanced import build_graph_features, graph_feature_columns
from src.graph.metrics import compute_node_metrics, bottleneck_score
from src.graph.embeddings import load_embeddings

log = get_logger("train_graph")


def main() -> None:
    trips = pd.read_parquet(TRIP_LEVEL_FILE)
    G = nx.read_graphml(GRAPH_FILE)
    nm = bottleneck_score(compute_node_metrics(G))
    emb = load_embeddings(EMBEDDING_FILE)

    train_idx, test_idx = time_split(trips, "trip_creation_time", TEST_FRACTION)
    t_train = build_graph_features(trips.loc[train_idx], nm, emb)
    t_test = build_graph_features(trips.loc[test_idx], nm, emb)

    cols = graph_feature_columns(emb)
    X_train, y_train = build_feature_matrix(t_train, include_graph=True, graph_feat_cols=cols)
    X_test, y_test = build_feature_matrix(t_test, include_graph=True, graph_feat_cols=cols)
    n_val = int(0.1 * len(X_train))
    with timed("graph-enhanced fit"):
        model = fit_lightgbm(X_train.iloc[:-n_val], y_train.iloc[:-n_val],
                              X_train.iloc[-n_val:], y_train.iloc[-n_val:])
    metrics = evaluate(model, X_test, y_test)
    log.info(f"Graph-enhanced metrics: {metrics}")
    save_model(model, OUT_MODELS / "graph_lgbm.joblib")
    pd.DataFrame([metrics]).to_csv(OUT_BENCH / "graph_metrics.csv", index=False)


if __name__ == "__main__":
    main()
