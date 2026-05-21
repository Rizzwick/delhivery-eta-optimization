"""Load the raw Delhivery dataset and apply correct dtypes."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.utils.config import RAW_FILE
from src.utils.helpers import get_logger

log = get_logger("data.loader")

DATETIME_COLS = ["trip_creation_time", "od_start_time", "od_end_time", "cutoff_timestamp"]


def load_raw(path: Path | str = RAW_FILE) -> pd.DataFrame:
    log.info(f"Loading raw file: {path}")
    df = pd.read_csv(path)
    for c in DATETIME_COLS:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    log.info(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} cols")
    return df
