from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_GRAPH = ROOT / "data" / "graph"

OUT_FIGURES = ROOT / "outputs" / "figures"
OUT_MODELS = ROOT / "outputs" / "models"
OUT_REPORTS = ROOT / "outputs" / "reports"
OUT_BENCH = ROOT / "outputs" / "benchmarks"

RAW_FILE = DATA_RAW / "delivery_data.csv"
PROCESSED_FILE = DATA_PROCESSED / "delivery_clean.parquet"
TRIP_LEVEL_FILE = DATA_PROCESSED / "trip_level.parquet"
GRAPH_FILE = DATA_GRAPH / "delhivery_network.graphml"
EMBEDDING_FILE = DATA_GRAPH / "node2vec_embeddings.parquet"

RANDOM_STATE = 42
TEST_FRACTION = 0.2
MIN_EDGE_TRIPS = 10
SLA_BREACH_MULTIPLIER = 1.20
DELAY_RATIO_CAP_QUANTILE = 0.99

NODE2VEC_PARAMS = dict(
    dimensions=64,
    walk_length=30,
    num_walks=100,
    p=1.0,
    q=2.0,
    workers=2,
    seed=RANDOM_STATE,
)

LGBM_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.05,
    num_leaves=64,
    max_depth=-1,
    min_child_samples=30,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

TIME_BIN_EDGES = [0, 6, 12, 18, 24]
TIME_BIN_LABELS = ["night", "morning", "afternoon", "evening"]

for d in [DATA_RAW, DATA_PROCESSED, DATA_GRAPH, OUT_FIGURES, OUT_MODELS, OUT_REPORTS, OUT_BENCH]:
    d.mkdir(parents=True, exist_ok=True)
