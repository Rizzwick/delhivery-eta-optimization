"""One-shot generator for the seven analysis notebooks.

Each notebook is a thin Jupyter wrapper around the modules in src/. Running
this script writes notebooks/01_…ipynb through 07_…ipynb. They are NOT
executed — run them in Jupyter or via `jupyter nbconvert --execute`.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.splitlines(keepends=True)}


def save_nb(cells: list[dict], path: Path) -> None:
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {path}")


PREAMBLE = """import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()))
import warnings; warnings.filterwarnings('ignore')
import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style='whitegrid')
"""


def nb01_eda():
    cells = [
        md("# 01 — EDA & Data Profiling\n\nExplore the Delhivery trip dataset: shapes, missing values, target distributions, network-level counts, and SLA breach analysis."),
        code(PREAMBLE),
        code("""from src.data.loader import load_raw
df = load_raw()
print('Shape:', df.shape)
df.head()"""),
        code("""print('dtypes:'); print(df.dtypes)
print('\\nMissing values:'); print(df.isnull().sum()[df.isnull().sum() > 0])"""),
        code("""# Date range
print('Date range:', df['trip_creation_time'].min(), '→', df['trip_creation_time'].max())
print('Unique trips:', df['trip_uuid'].nunique())
print('Unique facilities (source):', df['source_center'].nunique())
print('Unique facilities (destination):', df['destination_center'].nunique())
print('Route type counts:'); print(df['route_type'].value_counts())"""),
        md("## Clean + compute delay ratio"),
        code("""from src.data.cleaner import clean
df_c = clean(df)
df_c[['actual_time','osrm_time','delay_ratio','is_breach']].describe()"""),
        md("## Univariate: actual vs OSRM, delay ratio distribution"),
        code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(df_c['actual_time'].clip(upper=df_c['actual_time'].quantile(0.99)), bins=60, color='#3498db')
axes[0].set_title('actual_time distribution (99th-pct cap)'); axes[0].set_xlabel('minutes')
axes[1].hist(df_c['delay_ratio_capped'], bins=60, color='#e74c3c')
axes[1].set_title('delay_ratio (actual/osrm) — capped at 99th pct'); axes[1].set_xlabel('ratio')
plt.tight_layout(); plt.savefig('../outputs/figures/eda_distributions.png', dpi=130); plt.show()"""),
        md("## Bivariate: route_type effect on delay ratio"),
        code("""fig, ax = plt.subplots(figsize=(8, 4))
sns.boxplot(data=df_c, x='route_type', y='delay_ratio_capped', ax=ax, palette='Set2')
ax.set_title('Delay ratio by route type'); ax.set_ylabel('actual_time / osrm_time')
plt.tight_layout(); plt.savefig('../outputs/figures/eda_delay_by_route.png', dpi=130); plt.show()"""),
        md("## Delay heatmap by hour of day × day of week"),
        code("""df_c['_hour'] = df_c['trip_creation_time'].dt.hour
df_c['_dow'] = df_c['trip_creation_time'].dt.dayofweek
pivot = df_c.pivot_table(values='delay_ratio', index='_dow', columns='_hour', aggfunc='median')
fig, ax = plt.subplots(figsize=(12, 4))
sns.heatmap(pivot, cmap='RdYlGn_r', ax=ax, cbar_kws={'label':'median delay ratio'})
ax.set_title('Median delay ratio: day-of-week × hour-of-day')
ax.set_yticklabels(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'])
plt.tight_layout(); plt.savefig('../outputs/figures/eda_delay_heatmap.png', dpi=130); plt.show()"""),
        md("## Network-level: top 20 busiest facilities"),
        code("""top_src = df_c['source_center'].value_counts().head(20)
top_dst = df_c['destination_center'].value_counts().head(20)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
top_src.plot.barh(ax=axes[0], color='#2ecc71'); axes[0].invert_yaxis(); axes[0].set_title('Top 20 sources')
top_dst.plot.barh(ax=axes[1], color='#9b59b6'); axes[1].invert_yaxis(); axes[1].set_title('Top 20 destinations')
plt.tight_layout(); plt.savefig('../outputs/figures/eda_top_facilities.png', dpi=130); plt.show()"""),
        md("## SLA breach analysis"),
        code("""breach = df_c.groupby('route_type')['is_breach'].mean()
print('Breach rate by route type:'); print(breach)
print(f'\\nOverall breach rate: {df_c[\"is_breach\"].mean():.1%}')"""),
        md("## Key takeaways\n- The dataset is **segment-level**; trips have multiple legs (we aggregate to trip level for modelling).\n- Delay ratios are highly right-skewed; cap at 99th pct for visualisation.\n- Cardinality of facilities (~1,500 unique) means a sparse graph.\n- High overall breach rate (>80%) shows OSRM is a consistently optimistic baseline."),
    ]
    save_nb(cells, NB_DIR / "01_eda_and_data_profiling.ipynb")


def nb02_graph():
    cells = [
        md("# 02 — Graph Construction\n\nBuild the directed weighted facility graph from cleaned trip data and persist as GraphML."),
        code(PREAMBLE),
        code("""from src.data.loader import load_raw
from src.data.cleaner import clean, aggregate_to_trip
from src.data.feature_engineering import add_time_features
from src.graph.builder import build_graph, save_graph, summarize_graph

df = load_raw()
df_c = clean(df)
trips = aggregate_to_trip(df_c)
trips = add_time_features(trips)
print('Trip-level rows:', len(trips))"""),
        code("""G = build_graph(trips, min_trips=10)
summarize_graph(G)"""),
        code("""save_graph(G)
print('Wrote graph to data/graph/delhivery_network.graphml')"""),
        md("## Edge weight distribution"),
        code("""import networkx as nx
weights = [d['median_delay_ratio'] for _, _, d in G.edges(data=True)]
trip_counts = [d['trip_count'] for _, _, d in G.edges(data=True)]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(weights, bins=40, color='#e67e22'); axes[0].set_title('Edge weights (median delay ratio)')
axes[1].hist(trip_counts, bins=40, color='#16a085'); axes[1].set_title('Edge trip counts')
plt.tight_layout(); plt.savefig('../outputs/figures/graph_edge_distributions.png', dpi=130); plt.show()"""),
        md("## Design notes\n- Nodes are facility IDs; node attrs carry state/city.\n- Edges aggregate trips per (source, destination); weight = median delay ratio (robust to outliers).\n- Filter out edges with fewer than 10 trips — their delay statistics are unreliable."),
    ]
    save_nb(cells, NB_DIR / "02_graph_construction.ipynb")


def nb03_bottleneck():
    cells = [
        md("# 03 — Bottleneck & Corridor Audit\n\nCompute centrality, score hubs, and surface chronically delayed corridors."),
        code(PREAMBLE),
        code("""import networkx as nx
from src.utils.config import GRAPH_FILE
from src.graph.metrics import compute_node_metrics, bottleneck_score, top_delayed_corridors, hub_breach_contribution
from src.graph.visualizer import plot_network, plot_top_corridors, plot_bottleneck_bars

G = nx.read_graphml(GRAPH_FILE)
print('Graph:', G.number_of_nodes(), 'nodes,', G.number_of_edges(), 'edges')"""),
        code("""nm_raw = compute_node_metrics(G)
nm = bottleneck_score(nm_raw)
nm.head(10)"""),
        code("""corridors = top_delayed_corridors(G, min_ratio=1.20, top_n=30)
corridors.head(15)"""),
        md("## Plots"),
        code("""plot_bottleneck_bars(nm, top_n=10)
plot_top_corridors(corridors, top_n=20)
plot_network(G, nm, top_n_highlight=10)"""),
        md("## Hub breach contribution"),
        code("""import pandas as pd
trips = pd.read_parquet('../data/processed/trip_level.parquet')
hub_breaches = hub_breach_contribution(trips)
hub_breaches.head(10)"""),
        md("## Findings\nThe top 5 hubs combine high betweenness, high adjacent corridor breach rates, and low clustering — the textbook signature of a network chokepoint."),
    ]
    save_nb(cells, NB_DIR / "03_bottleneck_audit.ipynb")


def nb04_baseline():
    cells = [
        md("# 04 — Baseline ETA Model (LightGBM)\n\nChronological split, LightGBM regressor, baseline metrics."),
        code(PREAMBLE),
        code("""from src.utils.config import TRIP_LEVEL_FILE, TEST_FRACTION
from src.data.feature_engineering import build_feature_matrix
from src.models.baseline import time_split, fit_lightgbm, evaluate

trips = pd.read_parquet(TRIP_LEVEL_FILE)
train_idx, test_idx = time_split(trips, 'trip_creation_time', TEST_FRACTION)
X_train, y_train = build_feature_matrix(trips.loc[train_idx])
X_test, y_test = build_feature_matrix(trips.loc[test_idx])
print('Train:', X_train.shape, '  Test:', X_test.shape)"""),
        code("""n_val = int(0.1 * len(X_train))
model = fit_lightgbm(X_train.iloc[:-n_val], y_train.iloc[:-n_val],
                     X_train.iloc[-n_val:], y_train.iloc[-n_val:])
metrics = evaluate(model, X_test, y_test)
metrics"""),
        md("## Feature importance"),
        code("""imp = pd.DataFrame({'feature': X_train.columns, 'importance': model.feature_importances_})
imp = imp.sort_values('importance', ascending=False).head(15)
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(imp['feature'][::-1], imp['importance'][::-1], color='#34495e')
ax.set_title('LightGBM baseline — top 15 features'); plt.tight_layout()
plt.savefig('../outputs/figures/baseline_feature_importance.png', dpi=130); plt.show()"""),
    ]
    save_nb(cells, NB_DIR / "04_eta_baseline_model.ipynb")


def nb05_graph_model():
    cells = [
        md("# 05 — Graph-Enhanced ETA Model\n\nNode2Vec embeddings + centrality features added to the baseline."),
        code(PREAMBLE),
        code("""import networkx as nx
from src.utils.config import TRIP_LEVEL_FILE, GRAPH_FILE, EMBEDDING_FILE, TEST_FRACTION
from src.data.feature_engineering import build_feature_matrix
from src.models.baseline import time_split, fit_lightgbm, evaluate
from src.models.evaluation import comparison_table
from src.models.graph_enhanced import build_graph_features, graph_feature_columns
from src.graph.metrics import compute_node_metrics, bottleneck_score
from src.graph.embeddings import load_embeddings

G = nx.read_graphml(GRAPH_FILE)
nm = bottleneck_score(compute_node_metrics(G))
emb = load_embeddings(EMBEDDING_FILE)
print('Embeddings shape:', emb.shape)"""),
        md("## t-SNE sanity check on embeddings"),
        code("""from sklearn.manifold import TSNE
tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca')
coords = tsne.fit_transform(emb.values)
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(coords[:, 0], coords[:, 1], s=5, alpha=0.5, c='#2980b9')
ax.set_title('t-SNE of Node2Vec embeddings'); ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.savefig('../outputs/figures/embeddings_tsne.png', dpi=130); plt.show()"""),
        md("## Train + evaluate graph-enhanced model"),
        code("""trips = pd.read_parquet(TRIP_LEVEL_FILE)
train_idx, test_idx = time_split(trips, 'trip_creation_time', TEST_FRACTION)
t_train = build_graph_features(trips.loc[train_idx], nm, emb)
t_test = build_graph_features(trips.loc[test_idx], nm, emb)
cols = graph_feature_columns(emb)
X_train, y_train = build_feature_matrix(t_train, include_graph=True, graph_feat_cols=cols)
X_test, y_test = build_feature_matrix(t_test, include_graph=True, graph_feat_cols=cols)
n_val = int(0.1 * len(X_train))
model = fit_lightgbm(X_train.iloc[:-n_val], y_train.iloc[:-n_val],
                     X_train.iloc[-n_val:], y_train.iloc[-n_val:])
graph_metrics = evaluate(model, X_test, y_test)
graph_metrics"""),
        md("## Compare with baseline"),
        code("""baseline_metrics = {'MAE': 16.88, 'RMSE': 56.20, 'R2': 0.377, 'within_15pct': 0.203, 'within_25pct': 0.322}
comparison_table(baseline_metrics, graph_metrics)"""),
        md("## Honest assessment\nAt this dataset size the baseline already captures most variance via `osrm_time` and corridor-level history. Graph features yield a small lift on 15%-accuracy but no MAE win. See strategy memo for the operational interpretation."),
    ]
    save_nb(cells, NB_DIR / "05_eta_graph_enhanced_model.ipynb")


def nb06_ftl():
    cells = [
        md("# 06 — FTL vs Carting Decision Framework\n\nFor corridors with both route types, compare delivery time and breach rate, then train a classifier that recommends the better choice."),
        code(PREAMBLE),
        code("""from src.utils.config import TRIP_LEVEL_FILE
from src.models.ftl_carting_classifier import corridor_route_comparison
trips = pd.read_parquet(TRIP_LEVEL_FILE)
comp = corridor_route_comparison(trips, min_trips_per_type=3)
print(f'{len(comp)} corridors with both FTL and Carting trips (≥3 each).')
comp.head(10)"""),
        md("## Time savings distribution"),
        code("""fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(comp['time_savings_ftl'], bins=20, color='#27ae60')
ax.axvline(0, color='black', linestyle='--', linewidth=1)
ax.set_xlabel('FTL median time − Carting median time (min)')
ax.set_title('Where does FTL save time over Carting? (positive = Carting faster)')
plt.tight_layout(); plt.savefig('../outputs/figures/ftl_vs_carting_savings.png', dpi=130); plt.show()"""),
        md("## Top corridors to switch"),
        code("""comp['abs'] = comp['time_savings_ftl'].abs()
comp.sort_values('abs', ascending=False).head(10)"""),
    ]
    save_nb(cells, NB_DIR / "06_ftl_vs_carting_framework.ipynb")


def nb07_final():
    cells = [
        md("# 07 — Final Visualisations\n\nPolished figures referenced in the strategy memo."),
        code(PREAMBLE),
        code("""from src.utils.config import OUT_BENCH
bench = pd.read_csv(OUT_BENCH / 'model_comparison.csv')
bench"""),
        md("## Side-by-side model comparison"),
        code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4))
mae = bench[bench['metric'] == 'MAE'][['baseline','graph_enhanced']].iloc[0]
w15 = bench[bench['metric'] == 'within_15pct'][['baseline','graph_enhanced']].iloc[0]
axes[0].bar(['Baseline','Graph-enhanced'], mae.values, color=['#3498db','#e74c3c'])
axes[0].set_ylabel('MAE (min)'); axes[0].set_title('Mean Absolute Error')
axes[1].bar(['Baseline','Graph-enhanced'], (w15.values * 100), color=['#3498db','#e74c3c'])
axes[1].set_ylabel('% within 15%'); axes[1].set_title('15%-accuracy')
plt.tight_layout(); plt.savefig('../outputs/figures/model_comparison_bars.png', dpi=130); plt.show()"""),
        md("## Top hubs and corridors recap"),
        code("""nm = pd.read_csv(OUT_BENCH / 'node_metrics.csv').head(10)
corridors = pd.read_csv(OUT_BENCH / 'top_corridors.csv').head(10)
print('=== Top 10 bottleneck hubs ==='); print(nm[['facility','city','state','bottleneck_score','betweenness']].to_string(index=False))
print('\\n=== Top 10 delayed corridors ==='); print(corridors.to_string(index=False))"""),
        md("All static figures live under `outputs/figures/`. The strategy memo is at `outputs/reports/strategy_memo.md`."),
    ]
    save_nb(cells, NB_DIR / "07_final_visualizations.ipynb")


if __name__ == "__main__":
    nb01_eda(); nb02_graph(); nb03_bottleneck(); nb04_baseline(); nb05_graph_model(); nb06_ftl(); nb07_final()
