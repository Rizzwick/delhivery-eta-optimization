# Delhivery ETA Optimization — Graph-Based Network Intelligence

A graph-based intelligence system for Delhivery's logistics network that:

- Models the network as a directed weighted graph (facilities = nodes, corridors = edges).
- Produces ETA predictions enhanced by Node2Vec embeddings + centrality features.
- Surfaces bottleneck hubs and chronically delayed corridors.
- Provides an FTL-vs-Carting route-type decision framework.
- Generates an operations strategy memo with concrete recommendations.
- Ships an interactive Streamlit dashboard for ops teams.

> Built against `delivery_data.csv` (~145k segment rows / ~14.8k trips over ~21 days).

---

## Deliverables

| Asset | Path |
|---|---|
| End-to-end pipeline | [scripts/run_pipeline.py](scripts/run_pipeline.py) |
| Operations strategy memo | [outputs/reports/strategy_memo.md](outputs/reports/strategy_memo.md) |
| Baseline vs graph-enhanced benchmark | [outputs/benchmarks/model_comparison.csv](outputs/benchmarks/model_comparison.csv) |
| Ranked bottleneck hubs | [outputs/benchmarks/node_metrics.csv](outputs/benchmarks/node_metrics.csv) |
| Chronically delayed corridors | [outputs/benchmarks/top_corridors.csv](outputs/benchmarks/top_corridors.csv) |
| FTL vs Carting comparison | [outputs/benchmarks/ftl_vs_carting_corridors.csv](outputs/benchmarks/ftl_vs_carting_corridors.csv) |
| Trained models (joblib) | [outputs/models/](outputs/models/) |
| Network figures (PNG) | [outputs/figures/](outputs/figures/) |
| Analysis notebooks | [notebooks/](notebooks/) |
| Streamlit dashboard | [dashboard/app.py](dashboard/app.py) |

---

## Quick start

```powershell
# 1. Install dependencies (Python 3.10+)
pip install -r requirements.txt

# 2. Drop the dataset in data/raw/
#    (already present as data/raw/delivery_data.csv)

# 3. Run the end-to-end pipeline (~1 minute)
python scripts/run_pipeline.py

# 4. Launch the dashboard
streamlit run dashboard/app.py
```

After step 3 you'll have:

```
outputs/
├── benchmarks/
│   ├── model_comparison.csv          # baseline vs graph-enhanced ETA
│   ├── node_metrics.csv              # one row per hub: centrality + bottleneck score
│   ├── top_corridors.csv             # chronically delayed corridors (≥1.20x median ratio)
│   ├── hub_breach_share.csv          # % of breached trips touching each hub
│   ├── ftl_vs_carting_corridors.csv  # corridor-level FTL/Carting comparison
│   └── ftl_carting_classifier_report.json
├── figures/                          # network, top corridors, hub bars — PNGs
├── models/                           # trained LightGBM + XGBoost models
└── reports/
    └── strategy_memo.md              # 1–2 page deliverable for ops leadership
```

---

## Repository layout

```
delhivery-eta-optimization/
├── data/
│   ├── raw/              # original CSV
│   ├── processed/        # cleaned + trip-level Parquet
│   └── graph/            # GraphML + Node2Vec embeddings (parquet)
├── notebooks/            # 01..07 — EDA → final viz (see "Notebooks" below)
├── src/
│   ├── data/             # loader, cleaner, feature_engineering
│   ├── graph/            # builder, metrics, embeddings, visualizer
│   ├── models/           # baseline, graph_enhanced, ftl_carting, evaluation
│   └── utils/            # config, helpers
├── scripts/
│   ├── run_pipeline.py       # end-to-end orchestration
│   ├── train_baseline.py     # baseline LGBM only
│   ├── train_graph_model.py  # graph-enhanced LGBM only
│   ├── generate_memo.py      # render strategy_memo.md from cached artifacts
│   └── _build_notebooks.py   # regenerate the seven .ipynb files
├── dashboard/
│   ├── app.py                # Streamlit entry point
│   └── components/
│       ├── network_view.py   # Plotly graph
│       ├── delay_heatmap.py  # DoW × hour + state-level breach bars
│       └── hub_detail.py     # per-hub drill-down
├── outputs/              # populated by the pipeline run
├── requirements.txt
└── README.md
```

---

## How the pipeline works

1. **Load + clean** the raw segment-level CSV. Drop rows with zero/missing
   OSRM time, cap delay ratios at the 99th percentile, parse city/state from
   facility names. ([src/data/cleaner.py](src/data/cleaner.py))
2. **Aggregate to trip level** (one row per `trip_uuid`).
3. **Causal feature engineering**: cyclical time features, expanding-mean
   historical delay per corridor/hub, 7-day rolling source-hub volume — all
   leakage-safe. ([src/data/feature_engineering.py](src/data/feature_engineering.py))
4. **Chronological train/test split** (last 20% by trip creation time — never
   a random split on time-series data).
5. **Build the graph** from training trips only. Edges with <10 trips are
   dropped (unreliable delay statistics). ([src/graph/builder.py](src/graph/builder.py))
6. **Centrality + bottleneck scoring**: betweenness, PageRank, clustering
   coefficient, weighted degree, breach rate → composite score.
   ([src/graph/metrics.py](src/graph/metrics.py))
7. **Node2Vec embeddings** (64-dim, `p=1, q=2`) on the training graph.
   ([src/graph/embeddings.py](src/graph/embeddings.py))
8. **LightGBM baseline** vs **LightGBM + graph features** (10 centrality cols +
   128 src/dst embedding dims = 138 extra features).
9. **FTL-vs-Carting framework**: per-corridor comparison + XGBoost classifier
   over corridors that contain both route types.
   ([src/models/ftl_carting_classifier.py](src/models/ftl_carting_classifier.py))
10. **Strategy memo** auto-generated from the cached CSV artifacts.
    ([scripts/generate_memo.py](scripts/generate_memo.py))

---

## Reproducing individual steps

```powershell
python scripts/train_baseline.py       # baseline LGBM only
python scripts/train_graph_model.py    # graph-enhanced LGBM only (needs graph + embeddings)
python scripts/generate_memo.py        # re-render the memo from cached CSVs
python scripts/_build_notebooks.py     # regenerate notebooks/01..07
```

Each individual script reads from `data/processed/` and `data/graph/`
populated by `run_pipeline.py`, so the orchestrator must be run at least once.

---

## Notebooks

Run them in order in Jupyter, or `jupyter nbconvert --execute notebooks/01_…ipynb`.

| # | Notebook | What it covers |
|---|---|---|
| 01 | `01_eda_and_data_profiling.ipynb` | Shapes, missing values, delay distributions, SLA breach by route/state/time |
| 02 | `02_graph_construction.ipynb` | Build the DiGraph, edge/weight distributions, GraphML write |
| 03 | `03_bottleneck_audit.ipynb` | Centrality, composite bottleneck score, top corridors, network plot |
| 04 | `04_eta_baseline_model.ipynb` | LightGBM baseline + feature importance |
| 05 | `05_eta_graph_enhanced_model.ipynb` | Node2Vec, t-SNE check, graph-enhanced model, side-by-side comparison |
| 06 | `06_ftl_vs_carting_framework.ipynb` | Corridor-level FTL vs Carting comparison + savings histogram |
| 07 | `07_final_visualizations.ipynb` | Polished figures referenced in the memo |

---

## Dashboard

After running `scripts/run_pipeline.py`, launch the Streamlit dashboard:

```powershell
streamlit run dashboard/app.py
```

It opens at <http://localhost:8501> by default. Pages:

| Page | What you see |
|---|---|
| **Overview** | KPI strip (facilities, corridors, trips, breach rate), top 5 hubs, model comparison table, DoW × hour heatmap |
| **Network** | Interactive Plotly graph; sliders for top-N highlight and max-nodes |
| **Bottleneck Hubs** | Ranked bar chart + full sortable table of all hubs |
| **Corridors** | Chronically delayed corridors — filter by route type and min trip count; volume × delay bubble chart |
| **Hub Detail** | Pick any hub → KPIs, top in/out corridors, delay-ratio histogram |
| **FTL vs Carting** | Recommendation counts, savings histogram, top corridors by impact |
| **Model Performance** | Baseline vs graph-enhanced bar charts, DoW × hour heatmap by route type, state-level breach rates |
| **Strategy Memo** | Renders `outputs/reports/strategy_memo.md` in-app |

If pipeline artifacts are missing the app surfaces a clear error pointing you back to `python scripts/run_pipeline.py`.

---

## Headline numbers from the latest run

- Graph: **1,245 facilities · 378 corridors** (edges with ≥10 trips).
- Overall SLA breach rate (`actual_time > 1.20 × osrm_time`): **~86%** — OSRM
  is structurally optimistic on the Delhivery network.
- Top 5 bottleneck hubs: **Gurgaon, Bhiwandi, Bangalore, Hyderabad, Pune**.
- Top 3 hubs touch **15.5%** of all breached trips in the network.
- Baseline LightGBM: **MAE 16.9 min · 15%-acc 20.3% · R² 0.377**.
- Graph-enhanced LightGBM: **MAE 16.9 min · 15%-acc 20.8% · R² 0.372** —
  graph features deliver a modest 15%-accuracy lift but no MAE win at this
  dataset size. The memo documents this honestly.

Full write-up: [outputs/reports/strategy_memo.md](outputs/reports/strategy_memo.md).

---

## Design choices worth knowing

- **Trip-level granularity** (not segment-level) for ETA, per the project plan.
- **Median** delay ratio (not mean) for edge weights — robust to outliers.
- **Causal historical features**: expanding-mean only, never global aggregates.
- **Node2Vec parameters**: `p=1, q=2` biases walks toward local neighborhoods.
- **Time-based train/test split**: random splits would leak future info.
- **Cold-start nodes**: facilities only present in the test split fall back to
  the mean training embedding (Node2Vec is transductive).
- **Graph built on train only**: prevents leakage of test-period trip volumes
  and corridor delay statistics into the model.

---

## Tech stack

- **Data**: pandas, numpy, pyarrow (Parquet)
- **Graph**: networkx, node2vec (gensim Word2Vec under the hood)
- **ML**: LightGBM (ETA regression), XGBoost (FTL/Carting classifier), scikit-learn
- **Viz**: matplotlib, seaborn, plotly
- **Dashboard**: streamlit
- **Persistence**: joblib (models), parquet (data), GraphML (graph)

---

## Known limitations

- ~21 days of data is short; centrality estimates are noisy in the long tail.
- Geocoordinates aren't in the dataset — graph plots are spring-layout, not map-based.
- The graph-enhanced model's MAE win is marginal at trip level; the project
  documents this honestly rather than tuning toward a false improvement.
- Node2Vec is transductive — facilities new in production need a fallback
  (currently the training-set mean embedding).

---

## License & attribution

Built for the IIT Guwahati Consulting & Analytics Club hackathon, following the
blueprint in `DELHIVERY_PROJECT_PLAN.md` (in the repo root above this folder).
