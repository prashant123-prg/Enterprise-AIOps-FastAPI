import json
import numpy as np
import pandas as pd

from app.config import RAW_DATA_PATH, CLEAN_DATA_PATH, REPORT_DIR, TARGET_COLUMNS

PERCENT_COLUMNS = [
    "cpu_usage_pct", "cpu_iowait_pct", "memory_usage_pct", "swap_usage_pct",
    "disk_usage_pct", "packet_loss_pct", "error_rate_pct", "cache_hit_pct",
    "container_cpu_throttling_pct",
]
NONNEGATIVE_COLUMNS = [
    "cpu_load_1m", "memory_available_mb", "disk_read_mb_s", "disk_write_mb_s",
    "disk_iops", "disk_latency_ms", "network_in_mbps", "network_out_mbps",
    "network_latency_ms", "tcp_connections", "request_rate_rps",
    "response_time_ms", "p95_response_time_ms", "http_5xx_count",
    "http_4xx_count", "db_connections", "db_query_latency_ms",
    "db_lock_wait_ms", "queue_depth", "active_pods", "pod_restarts",
    "http_status_code", "uptime_hours", "thread_count", "gc_pause_ms",
]
NUMERIC_COLUMNS = PERCENT_COLUMNS + NONNEGATIVE_COLUMNS + ["cpu_temp_c", "deployment_recent"]

CATEGORY_COLUMNS = [
    "region", "environment", "os", "service", "instance_type",
    "log_level", "http_status_code",
]
MISSING_TEXT = {"nan", "unknown", "not_recorded", "--", ""}


def clean_dataset(input_path=RAW_DATA_PATH, output_path=CLEAN_DATA_PATH):
    """Read as text first so exact CSV duplicate rows are detected before type conversion."""
    df = pd.read_csv(input_path, dtype="string", keep_default_na=False)
    original_rows = len(df)

    exact_duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    # Normalize text columns and turn known placeholder strings into missing values.
    for column in df.columns:
        if df[column].dtype == "string":
            cleaned = df[column].str.strip()
            lower = cleaned.str.lower()
            df[column] = cleaned.mask(lower.isin(MISSING_TEXT), pd.NA)

    # Parse timestamps as UTC. Invalid timestamps are excluded from time-based modeling.
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    invalid_timestamps = int(df["timestamp"].isna().sum())
    df = df.dropna(subset=["timestamp"]).copy()

    # Convert numeric-looking columns safely. Unparseable values become missing.
    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    # Validate percentages; impossible values become missing rather than being clipped.
    invalid_percentages = {}
    for column in PERCENT_COLUMNS:
        if column in df.columns:
            bad = df[column].notna() & ~df[column].between(0, 100)
            invalid_percentages[column] = int(bad.sum())
            df.loc[bad, column] = np.nan

    # Counts, latencies and other nonnegative measurements cannot be negative.
    invalid_nonnegative = {}
    for column in NONNEGATIVE_COLUMNS:
        if column in df.columns:
            bad = df[column].notna() & (df[column] < 0)
            invalid_nonnegative[column] = int(bad.sum())
            df.loc[bad, column] = np.nan

    # Broad plausibility guard for temperature, not a claim about every hardware platform.
    invalid_temperature = 0
    if "cpu_temp_c" in df.columns:
        bad = df["cpu_temp_c"].notna() & ~df["cpu_temp_c"].between(-20, 150)
        invalid_temperature = int(bad.sum())
        df.loc[bad, "cpu_temp_c"] = np.nan

    # Flag extreme but nonnegative latency values; preserve them as potentially useful signals.
    if "network_latency_ms" in df.columns:
        df["network_latency_extreme_flag"] = (
            df["network_latency_ms"].gt(800).fillna(False).astype("int8")
        )
    if "response_time_ms" in df.columns:
        df["response_time_extreme_flag"] = (
            df["response_time_ms"].gt(2500).fillna(False).astype("int8")
        )

    # Record IDs should be unique after exact duplicate removal. If any conflict remains,
    # keep the first occurrence and report how many were removed.
    duplicate_ids = int(df["record_id"].duplicated().sum()) if "record_id" in df else 0
    if duplicate_ids:
        df = df.drop_duplicates(subset=["record_id"], keep="first").copy()

    # Do not fill missing target labels. In particular, missing future labels mean
    # the full 30-minute horizon is not available.
    df = df.sort_values(["timestamp", "server_id"]).reset_index(drop=True)

    report = {
        "original_rows": original_rows,
        "exact_duplicate_rows_removed": exact_duplicates,
        "invalid_timestamp_rows_removed": invalid_timestamps,
        "duplicate_record_ids_after_exact_deduplication": duplicate_ids,
        "rows_after_cleaning": len(df),
        "missing_cells_after_cleaning": int(df.isna().sum().sum()),
        "invalid_percentage_values_set_missing": invalid_percentages,
        "negative_nonnegative_measurements_set_missing": invalid_nonnegative,
        "implausible_cpu_temperatures_set_missing": invalid_temperature,
        "extreme_latency_values_flagged_and_preserved": {
            "network_latency_ms_over_800": int(df.get("network_latency_extreme_flag", pd.Series(dtype=int)).sum()),
            "response_time_ms_over_2500": int(df.get("response_time_extreme_flag", pd.Series(dtype=int)).sum()),
        },
        "missing_target_counts_not_imputed": {
            target: int(df[target].isna().sum())
            for target in TARGET_COLUMNS if target in df.columns
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "cleaning_report.json").write_text(json.dumps(report, indent=2))
    return df, report


def load_clean_data():
    if not CLEAN_DATA_PATH.exists():
        clean_dataset()
    return pd.read_csv(CLEAN_DATA_PATH, parse_dates=["timestamp"])
