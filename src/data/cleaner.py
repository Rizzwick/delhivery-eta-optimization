"""Clean the Delhivery dataset:
- drop rows with missing/zero osrm_time (delay ratio undefined)
- cap delay ratios at a high quantile to remove implausible outliers
- parse source/destination location strings into city/state where possible
- drop duplicate segment rows
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import DELAY_RATIO_CAP_QUANTILE
from src.utils.helpers import get_logger

log = get_logger("data.cleaner")


def _split_location(name: str | float) -> tuple[str | None, str | None, str | None]:
    """Best-effort parse of 'Code (City_Hub_State)' style names.

    Examples observed in the data:
        'IND463111AAA (Bhopal_Hbjnsi_D)'
        'Anjar_MotiChandrani_D (Gujarat)'
        'Khambhat_MotvdDPP_D (Gujarat)'
    """
    if not isinstance(name, str):
        return None, None, None
    n = name.strip()
    city = state = facility_type = None
    # try to find parenthetical
    if "(" in n and n.endswith(")"):
        head, paren = n[:-1].split("(", 1)
        head = head.strip()
        paren = paren.strip()
        parts = paren.split("_")
        if len(parts) >= 2:
            city = parts[0]
            state = parts[-1]
        else:
            state = paren
        if head:
            ht = head.split("_")
            if len(ht) >= 3:
                facility_type = ht[-1]
            if not city:
                city = ht[0]
    else:
        parts = n.split("_")
        if len(parts) >= 2:
            city = parts[0]
            facility_type = parts[-1]
    return city, state, facility_type


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the standard cleaning pipeline. Returns a new DataFrame."""
    start_rows = len(df)
    df = df.copy()

    # 1. Drop rows where osrm_time is 0/null (delay ratio undefined)
    mask_valid = df["osrm_time"].notna() & (df["osrm_time"] > 0) & df["actual_time"].notna()
    dropped_osrm = int((~mask_valid).sum())
    df = df.loc[mask_valid].copy()

    # 2. Drop duplicate segment rows
    dedup_cols = [
        "trip_uuid", "source_center", "destination_center",
        "od_start_time", "od_end_time", "segment_actual_time", "segment_osrm_time",
    ]
    keep = [c for c in dedup_cols if c in df.columns]
    before = len(df)
    df = df.drop_duplicates(subset=keep, keep="first").copy()
    dropped_dup = before - len(df)

    # 3. Compute delay_ratio and cap outliers
    df["delay_ratio"] = df["actual_time"] / df["osrm_time"]
    cap = df["delay_ratio"].quantile(DELAY_RATIO_CAP_QUANTILE)
    df["delay_ratio_capped"] = df["delay_ratio"].clip(upper=cap)

    # 4. SLA breach flag
    df["is_breach"] = (df["delay_ratio"] > 1.20).astype(int)

    # 5. Parse city/state from source / destination names
    for prefix in ("source", "destination"):
        col = f"{prefix}_name"
        if col in df.columns:
            parsed = df[col].apply(_split_location)
            df[f"{prefix}_city"] = [p[0] for p in parsed]
            df[f"{prefix}_state"] = [p[1] for p in parsed]
            df[f"{prefix}_facility_type"] = [p[2] for p in parsed]

    # 6. Time features
    if "trip_creation_time" in df.columns:
        df["trip_creation_hour"] = df["trip_creation_time"].dt.hour
        df["trip_creation_dow"] = df["trip_creation_time"].dt.dayofweek
    if "od_start_time" in df.columns:
        df["od_start_hour"] = df["od_start_time"].dt.hour
        df["od_start_dow"] = df["od_start_time"].dt.dayofweek

    log.info(
        f"clean(): start={start_rows:,}  dropped_osrm={dropped_osrm:,}  "
        f"dropped_dup={dropped_dup:,}  cap={cap:.2f}  out={len(df):,}"
    )
    return df


def aggregate_to_trip(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate segment-level rows to trip level (one row per trip_uuid).

    Each trip has a single source and destination (overall) plus the
    sum of segment actual/osrm times.
    """
    grp = df.groupby("trip_uuid", sort=False)

    out = grp.agg(
        route_type=("route_type", "first"),
        trip_creation_time=("trip_creation_time", "first"),
        n_segments=("trip_uuid", "size"),
        source_center=("source_center", "first"),
        destination_center=("destination_center", "last"),
        source_name=("source_name", "first"),
        destination_name=("destination_name", "last"),
        source_state=("source_state", "first"),
        destination_state=("destination_state", "last"),
        source_city=("source_city", "first"),
        destination_city=("destination_city", "last"),
        source_facility_type=("source_facility_type", "first"),
        destination_facility_type=("destination_facility_type", "last"),
        actual_time=("actual_time", "first"),
        osrm_time=("osrm_time", "first"),
        osrm_distance=("osrm_distance", "first"),
        actual_distance_to_destination=("actual_distance_to_destination", "first"),
        seg_actual_time_sum=("segment_actual_time", "sum"),
        seg_osrm_time_sum=("segment_osrm_time", "sum"),
        start_scan_to_end_scan=("start_scan_to_end_scan", "first"),
        od_start_time=("od_start_time", "min"),
        od_end_time=("od_end_time", "max"),
    ).reset_index()

    out["delay_ratio"] = out["actual_time"] / out["osrm_time"]
    cap = out["delay_ratio"].quantile(DELAY_RATIO_CAP_QUANTILE)
    out["delay_ratio_capped"] = out["delay_ratio"].clip(upper=cap)
    out["is_breach"] = (out["delay_ratio"] > 1.20).astype(int)

    if "trip_creation_time" in out.columns:
        out["hour_of_day"] = out["trip_creation_time"].dt.hour
        out["day_of_week"] = out["trip_creation_time"].dt.dayofweek
        out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    log.info(f"aggregate_to_trip(): {out.shape[0]:,} trips x {out.shape[1]} cols")
    return out
