"""End-to-end orchestration: raw CSV -> processed -> graph -> models -> memo.

Run from the project root:
    python scripts/run_pipeline.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Allow `python scripts/run_pipeline.py` from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

warnings.filterwarnings("ignore")

from src.utils.config import (
    OUT_BENCH, OUT_MODELS, OUT_REPORTS, DATA_PROCESSED, PROCESSED_FILE,
    TRIP_LEVEL_FILE, GRAPH_FILE, EMBEDDING_FILE, TEST_FRACTION,
)
from src.utils.helpers import get_logger, timed
from src.data.loader import load_raw
from src.data.cleaner import clean, aggregate_to_trip
from src.data.feature_engineering import (
    add_time_features, add_historical_features, build_feature_matrix,
)
from src.graph.builder import build_graph, save_graph, summarize_graph
from src.graph.metrics import (
    compute_node_metrics, bottleneck_score, top_delayed_corridors, hub_breach_contribution,
)
from src.graph.visualizer import plot_network, plot_top_corridors, plot_bottleneck_bars
from src.graph.embeddings import fit_node2vec, save_embeddings
from src.models.baseline import time_split, fit_lightgbm, evaluate, save_model
from src.models.evaluation import metric_table, comparison_table
from src.models.graph_enhanced import build_graph_features, graph_feature_columns
from src.models.ftl_carting_classifier import (
    corridor_route_comparison, label_each_trip, train_classifier,
)

log = get_logger("pipeline")


def main() -> None:
    # ----------------------------------------------------------------
    # 1. Load + clean
    # ----------------------------------------------------------------
    with timed("load + clean"):
        df_raw = load_raw()
        df_clean = clean(df_raw)
        df_clean.to_parquet(PROCESSED_FILE, index=False)

    # ----------------------------------------------------------------
    # 2. Aggregate to trip level
    # ----------------------------------------------------------------
    with timed("aggregate to trip level"):
        trips = aggregate_to_trip(df_clean)
        trips = add_time_features(trips, time_col="trip_creation_time")
        trips = add_historical_features(trips, time_col="trip_creation_time",
                                          delay_col="delay_ratio")
        trips.to_parquet(TRIP_LEVEL_FILE, index=False)
        log.info(f"Trip-level table: {trips.shape}")

    # ----------------------------------------------------------------
    # 3. Chronological train / test split
    # ----------------------------------------------------------------
    train_idx, test_idx = time_split(trips, "trip_creation_time", TEST_FRACTION)
    trips_train = trips.loc[train_idx].copy()
    trips_test = trips.loc[test_idx].copy()
    log.info(f"Train: {len(trips_train):,}  Test: {len(trips_test):,}")

    # ----------------------------------------------------------------
    # 4. Build graph from TRAIN only (avoid leakage)
    # ----------------------------------------------------------------
    with timed("build graph (train only)"):
        G = build_graph(trips_train)
        save_graph(G)
        gsummary = summarize_graph(G)
        log.info(f"Graph summary: {gsummary}")

    # ----------------------------------------------------------------
    # 5. Node metrics + bottleneck score + corridor audit
    # ----------------------------------------------------------------
    with timed("graph metrics"):
        # For graphs of ~1500 nodes exact betweenness is fast enough
        bk = None if G.number_of_nodes() < 2000 else 500
        nm_raw = compute_node_metrics(G, betweenness_k=bk)
        nm = bottleneck_score(nm_raw)
        nm.to_csv(OUT_BENCH / "node_metrics.csv", index=False)
        log.info(f"Top 5 bottleneck hubs:\n{nm.head(5).to_string(index=False)}")

        corridors = top_delayed_corridors(G, min_ratio=1.20, top_n=30)
        corridors.to_csv(OUT_BENCH / "top_corridors.csv", index=False)

        hub_breaches = hub_breach_contribution(trips_train)
        hub_breaches.to_csv(OUT_BENCH / "hub_breach_share.csv", index=False)

        plot_network(G, nm, top_n_highlight=10)
        plot_top_corridors(corridors, top_n=20)
        plot_bottleneck_bars(nm, top_n=10)

    # ----------------------------------------------------------------
    # 6. Baseline ETA model
    # ----------------------------------------------------------------
    with timed("baseline LightGBM"):
        X_train, y_train = build_feature_matrix(trips_train)
        X_test, y_test = build_feature_matrix(trips_test)
        # Inner validation split for early stopping
        n_val = int(0.1 * len(X_train))
        baseline_model = fit_lightgbm(X_train.iloc[:-n_val], y_train.iloc[:-n_val],
                                        X_train.iloc[-n_val:], y_train.iloc[-n_val:])
        baseline_metrics = evaluate(baseline_model, X_test, y_test)
        log.info(f"Baseline metrics: {baseline_metrics}")
        save_model(baseline_model, OUT_MODELS / "baseline_lgbm.joblib")

    # ----------------------------------------------------------------
    # 7. Node2Vec embeddings
    # ----------------------------------------------------------------
    with timed("Node2Vec embeddings"):
        emb_df = fit_node2vec(G)
        save_embeddings(emb_df)

    # ----------------------------------------------------------------
    # 8. Graph-enhanced ETA model
    # ----------------------------------------------------------------
    with timed("graph-enhanced LightGBM"):
        trips_train_g = build_graph_features(trips_train, nm, emb_df)
        trips_test_g = build_graph_features(trips_test, nm, emb_df)
        graph_cols = graph_feature_columns(emb_df)
        X_train_g, y_train_g = build_feature_matrix(
            trips_train_g, include_graph=True, graph_feat_cols=graph_cols,
        )
        X_test_g, y_test_g = build_feature_matrix(
            trips_test_g, include_graph=True, graph_feat_cols=graph_cols,
        )
        n_val = int(0.1 * len(X_train_g))
        graph_model = fit_lightgbm(
            X_train_g.iloc[:-n_val], y_train_g.iloc[:-n_val],
            X_train_g.iloc[-n_val:], y_train_g.iloc[-n_val:],
        )
        graph_metrics = evaluate(graph_model, X_test_g, y_test_g)
        log.info(f"Graph-enhanced metrics: {graph_metrics}")
        save_model(graph_model, OUT_MODELS / "graph_lgbm.joblib")

    # ----------------------------------------------------------------
    # 9. Benchmark comparison
    # ----------------------------------------------------------------
    bench = comparison_table(baseline_metrics, graph_metrics)
    bench.to_csv(OUT_BENCH / "model_comparison.csv", index=False)
    log.info(f"Benchmark table:\n{bench.to_string(index=False)}")

    # ----------------------------------------------------------------
    # 10. FTL vs Carting framework (use train data only)
    # ----------------------------------------------------------------
    with timed("FTL vs Carting framework"):
        comp = corridor_route_comparison(trips_train, min_trips_per_type=3)
        comp.to_csv(OUT_BENCH / "ftl_vs_carting_corridors.csv", index=False)
        if not comp.empty:
            labelled = label_each_trip(trips_train_g, comp)
            feat_cols = [
                "osrm_distance", "osrm_time", "n_segments",
                "hour_of_day", "day_of_week", "is_weekend",
                "src_betweenness", "src_pagerank", "src_clustering_coeff",
                "dst_betweenness", "dst_pagerank", "dst_clustering_coeff",
                "corridor_hist_delay",
            ]
            feat_cols = [c for c in feat_cols if c in labelled.columns]
            clf, report = train_classifier(labelled, feat_cols)
            joblib.dump(clf, OUT_MODELS / "ftl_carting_xgb.joblib")
            with open(OUT_BENCH / "ftl_carting_classifier_report.json", "w") as f:
                json.dump(report, f, indent=2)
            log.info(f"FTL/Carting classifier accuracy: {report['accuracy']:.3f}")
        else:
            log.info("No corridors with both FTL and Carting trips above threshold.")

    # ----------------------------------------------------------------
    # 11. Strategy memo
    # ----------------------------------------------------------------
    from scripts.generate_memo import write_memo  # type: ignore
    write_memo(nm=nm, corridors=corridors, hub_breaches=hub_breaches,
                bench=bench, gsummary=gsummary,
                ftl_comparison=comp if not comp.empty else None,
                n_trips_train=len(trips_train), n_trips_test=len(trips_test),
                overall_breach_rate=float(trips["is_breach"].mean()))

    log.info("Pipeline complete. Artifacts:")
    for d in [OUT_BENCH, OUT_MODELS, OUT_REPORTS, DATA_PROCESSED]:
        log.info(f"  - {d}")


if __name__ == "__main__":
    main()
