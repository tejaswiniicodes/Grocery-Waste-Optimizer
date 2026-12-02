"""Common metrics, segment tables and diagnostics for Unit II models."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance, mean_squared_error, r2_score


def forecast_metrics(y_true, y_pred, *, count_target: bool = False) -> dict[str, Any]:
    actual = np.asarray(y_true, dtype=float).reshape(-1)
    prediction = np.asarray(y_pred, dtype=float).reshape(-1)
    if len(actual) != len(prediction) or not len(actual):
        raise ValueError("Metric inputs must have the same nonzero length")
    if not np.isfinite(actual).all() or not np.isfinite(prediction).all():
        raise ValueError("Metric inputs must be finite")
    denominator = float(np.abs(actual).sum())
    wape = float(np.abs(actual - prediction).sum() / denominator * 100.0) if denominator > 0 else None
    result: dict[str, Any] = {
        "rows": int(len(actual)),
        "mae": float(mean_absolute_error(actual, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(actual, prediction))),
        "wape_percent": wape,
        "r2": float(r2_score(actual, prediction)) if len(actual) > 1 else None,
    }
    if count_target:
        if (actual < 0).any():
            raise ValueError("Poisson deviance requires nonnegative actual counts")
        positive = np.maximum(prediction, 1e-9)
        result["mean_poisson_deviance"] = float(mean_poisson_deviance(actual, positive))
        result["poisson_prediction_floor_applied_rows"] = int((prediction <= 0).sum())
    return result


def comparison_row(track: str, split: str, model_name: str, y_true, raw_prediction, *, count_target: bool = False) -> dict[str, Any]:
    raw = np.asarray(raw_prediction, dtype=float).reshape(-1)
    clipped = np.maximum(raw, 0.0)
    raw_metrics = forecast_metrics(y_true, raw, count_target=count_target)
    clipped_metrics = forecast_metrics(y_true, clipped, count_target=count_target)
    return {
        "track": track,
        "split": split,
        "model": model_name,
        "rows": raw_metrics["rows"],
        "mae_raw": raw_metrics["mae"],
        "rmse_raw": raw_metrics["rmse"],
        "wape_raw_percent": raw_metrics["wape_percent"],
        "r2_raw": raw_metrics["r2"],
        "mae_operational_clipped": clipped_metrics["mae"],
        "rmse_operational_clipped": clipped_metrics["rmse"],
        "wape_operational_clipped_percent": clipped_metrics["wape_percent"],
        "r2_operational_clipped": clipped_metrics["r2"],
        "negative_raw_predictions": int((raw < 0).sum()),
        "mean_poisson_deviance_clipped": clipped_metrics.get("mean_poisson_deviance"),
    }


def segment_metrics(frame: pd.DataFrame, y_true, y_pred, *, track: str, model_name: str, count_target: bool = False) -> pd.DataFrame:
    """Compute metrics on the same scored rows by useful operating segments."""
    work = frame.reset_index(drop=True).copy()
    work["_actual"] = np.asarray(y_true, dtype=float)
    work["_predicted"] = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    segment_columns = ["store_id", "category", "first_category_id", "expiry_urgency_bin", "hours_stock_status", "stockout_target_audit", "hour"]
    if "markdown_fraction" in work:
        work["markdown_range"] = pd.cut(
            pd.to_numeric(work["markdown_fraction"], errors="coerce"),
            bins=[-0.001, 0.0001, 0.1001, 0.2001, 0.3001, 0.5001, np.inf],
            labels=["0%", "1-10%", "10-20%", "20-30%", "30-50%", ">50%"], include_lowest=True,
        )
        segment_columns.append("markdown_range")
    rows: list[dict[str, Any]] = []
    for column in segment_columns:
        if column not in work:
            continue
        for value, group in work.groupby(column, dropna=False, observed=True):
            metrics = forecast_metrics(group["_actual"], group["_predicted"], count_target=count_target)
            rows.append({"track": track, "model": model_name, "segment": column, "segment_value": str(value), **metrics})
    return pd.DataFrame(rows)
