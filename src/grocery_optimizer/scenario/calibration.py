"""Read narrowly scoped reference parameters from local Phase 1 data."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


FRESHRETAILNET_CARD = "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fallback_profile(opening_hour: int, closing_hour: int) -> dict[int, float]:
    """Return a smooth, explicitly assumed daily profile for missing source data."""
    weights = {}
    for hour in range(opening_hour, closing_hour):
        morning = math.exp(-0.5 * ((hour - 10.0) / 2.0) ** 2)
        evening = 0.85 * math.exp(-0.5 * ((hour - 18.0) / 2.4) ** 2)
        weights[hour] = 0.25 + morning + evening
    total = sum(weights.values()) or 1.0
    return {hour: value / total for hour, value in weights.items()}


def freshretail_hourly_profile(
    project_root: Path, opening_hour: int, closing_hour: int, batch_size: int = 32_768
) -> tuple[dict[int, float], dict[str, Any]]:
    """Estimate an open-hour relative profile from FreshRetailNet train only.

    Source hourly values are normalized amounts. For each row, available open-hour
    values are normalized to a within-row share; hours marked out-of-stock are
    omitted. The resulting profile is a relative time shape, never a unit forecast.
    """
    train_path = project_root / "data/raw/freshretailnet/data/train.parquet"
    if not train_path.is_file():
        profile = fallback_profile(opening_hour, closing_hour)
        return profile, {
            "status": "assumed_fallback",
            "source_dataset": "FreshRetailNet-50K training split",
            "source_file": str(train_path.relative_to(project_root)),
            "source_column": "hours_sale, hours_stock_status",
            "method": "Smooth two-peak profile; source file unavailable.",
            "rows_processed": 0,
            "limitations": ["No source calibration was available; profile is an explicit assumption."],
        }

    sums = np.zeros(24, dtype=np.float64)
    observed = np.zeros(24, dtype=np.int64)
    rows_processed = 0
    positive_rows = 0
    parquet = pq.ParquetFile(train_path)
    for batch in parquet.iter_batches(
        batch_size=batch_size, columns=["hours_sale", "hours_stock_status"]
    ):
        sales_list = batch.column(0)
        status_list = batch.column(1)
        sales = np.asarray(sales_list.flatten().to_numpy(zero_copy_only=False), dtype=np.float64)
        status = np.asarray(status_list.flatten().to_numpy(zero_copy_only=False), dtype=np.int8)
        if sales.size != batch.num_rows * 24 or status.size != batch.num_rows * 24:
            raise ValueError("FreshRetailNet hourly arrays do not have the expected 24 values per row.")
        sales = sales.reshape(batch.num_rows, 24)
        status = status.reshape(batch.num_rows, 24)
        rows_processed += batch.num_rows
        open_hours = np.arange(opening_hour, closing_hour, dtype=np.int64)
        in_stock = status[:, open_hours] == 0
        available_sales = np.where(in_stock, sales[:, open_hours], 0.0)
        totals = available_sales.sum(axis=1)
        positive = totals > 0
        positive_rows += int(positive.sum())
        if not positive.any():
            continue
        shares = np.zeros_like(available_sales)
        shares[positive] = available_sales[positive] / totals[positive, None]
        sums[open_hours] += np.where(in_stock, shares, 0.0).sum(axis=0)
        observed[open_hours] += in_stock.sum(axis=0)

    hour_means = np.divide(sums, observed, out=np.zeros_like(sums), where=observed > 0)
    hour_means[hour_means <= 0] = 1e-8
    hour_means[:opening_hour] = 0.0
    hour_means[closing_hour:] = 0.0
    total = float(hour_means.sum())
    if not total or positive_rows == 0:
        profile = fallback_profile(opening_hour, closing_hour)
        status = "assumed_fallback"
    else:
        profile = {hour: float(hour_means[hour] / total) for hour in range(opening_hour, closing_hour)}
        status = "empirical_relative_profile"
    return profile, {
        "status": status,
        "source_dataset": "FreshRetailNet-50K training split only",
        "source_file": str(train_path.relative_to(project_root)),
        "source_url": FRESHRETAILNET_CARD,
        "source_column": "hours_sale and hours_stock_status",
        "method": (
            "For each training row, normalize hours_sale over configured open hours that have "
            "hours_stock_status == 0; average relative shares by hour over in-stock observations; "
            "renormalize over project open hours. No values from eval.parquet are read."
        ),
        "rows_processed": rows_processed,
        "rows_with_positive_in_stock_sales": positive_rows,
        "in_stock_observations_by_hour": {str(hour): int(observed[hour]) for hour in range(opening_hour, closing_hour)},
        "sha256": _sha256(train_path),
        "limitations": [
            "Source amounts are normalized and are used only for relative time-of-day shape.",
            "Stockout hours (status 1) are censored and excluded.",
            "The estimated profile is not a unit-demand, price-elasticity, or causal estimate.",
            "The dataset and synthetic scenario have no matching store or product identifiers.",
        ],
    }


def foodkeeper_shelf_life(
    project_root: Path, source_name: str | None, condition: str | None
) -> dict[str, Any] | None:
    """Convert only numeric FoodKeeper durations with recognized units."""
    if not source_name or not condition:
        return None
    workbook = project_root / "data/raw/foodkeeper/FoodKeeper-Data.xls"
    if not workbook.is_file():
        return None
    try:
        products = pd.read_excel(workbook, sheet_name="Product")
    except Exception:
        return None
    names = products["Name"].astype(str).str.strip().str.casefold()
    candidates = products.loc[names == source_name.strip().casefold()]
    prefix = "Pantry" if condition.casefold() == "pantry" else "Refrigerate"
    metric_col = f"{prefix}_Metric"
    min_col = f"{prefix}_Min"
    max_col = f"{prefix}_Max"
    conversions = {"days": 1.0, "weeks": 7.0, "months": 30.4375, "years": 365.2425}
    intervals: list[tuple[float, float, str]] = []
    for _, row in candidates.iterrows():
        metric = str(row.get(metric_col, "")).strip().casefold()
        if metric not in conversions:
            continue
        minimum = pd.to_numeric(row.get(min_col), errors="coerce")
        maximum = pd.to_numeric(row.get(max_col), errors="coerce")
        if pd.isna(minimum) and pd.isna(maximum):
            continue
        low = float(minimum if pd.notna(minimum) else maximum) * conversions[metric]
        high = float(maximum if pd.notna(maximum) else minimum) * conversions[metric]
        if 0 < low <= high:
            intervals.append((low, high, metric))
    if not intervals:
        return None
    midpoints = [0.5 * (low + high) for low, high, _ in intervals]
    return {
        "days": float(np.median(midpoints)),
        "source_name": source_name,
        "condition": condition,
        "metric_values": sorted({metric for _, _, metric in intervals}),
        "valid_rows": len(intervals),
        "source_intervals_days": [[low, high] for low, high, _ in intervals],
        "extraction_method": "Median of numeric interval midpoints after explicit unit conversion.",
        "limitations": "General consumer guidance; not a lot expiry date or food-safety guarantee.",
    }


def build_calibration(project_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    hours = config["operating_hours"]
    profile, profile_record = freshretail_hourly_profile(
        project_root, int(hours["opening_hour"]), int(hours["closing_hour"])
    )
    return {"hourly_profile": profile, "hourly_profile_record": profile_record}
