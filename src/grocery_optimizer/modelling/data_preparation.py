"""Leakage-aware, key-validated training data preparation for Unit II."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEMAND_KEY = ["store_id", "sku_id", "decision_ts"]
LOT_KEY = ["store_id", "lot_id", "decision_ts"]
SYNTHETIC_NUMERIC = [
    "markdown_fraction", "remaining_hours_min", "hour", "day_of_week",
    "lag_sales_1h", "lag_sales_24h", "rolling_mean_sales_7d", "stock_qty",
    "quarantined_qty", "lag_footfall_1h", "lag_footfall_24h",
    "lagged_ambient_temp_c", "lagged_rain_mm",
]
SYNTHETIC_CATEGORICAL = ["category", "store_id", "sku_id"]
REAL_NUMERIC = [
    "markdown_fraction", "hour", "day_of_week", "lag_sales_1h", "lag_sales_24h",
    "rolling_mean_sales_7d", "weather_temp_lag_24h", "weather_rain_lag_24h", "holiday_flag",
]
REAL_CATEGORICAL = ["store_id", "product_id", "first_category_id"]
LOT_NUMERIC = ["markdown_fraction", "remaining_hours", "day_of_week", "footfall_lag", "lag_sales_1d"]
LOT_CATEGORICAL = ["category", "store_id", "sku_id"]
ALLOWED_MARKDOWNS = (0.0, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _assert_unique(frame: pd.DataFrame, keys: list[str], label: str) -> None:
    missing = set(keys) - set(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing key columns {sorted(missing)}")
    duplicate_count = int(frame.duplicated(keys).sum())
    if duplicate_count:
        raise ValueError(f"{label} contains {duplicate_count} duplicate key rows for {keys}")


def _split_summary(frame: pd.DataFrame, *, date_column: str, target_column: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, group in frame.groupby("split", sort=True, dropna=False):
        row: dict[str, Any] = {
            "rows": int(len(group)),
            "date_min": str(group[date_column].min()),
            "date_max": str(group[date_column].max()),
            "distinct_dates": int(group[date_column].nunique()),
        }
        if target_column:
            target = pd.to_numeric(group[target_column], errors="raise")
            row.update({
                "target_sum": float(target.sum()),
                "target_mean": float(target.mean()),
                "target_zero_rows": int(target.eq(0).sum()),
            })
        result[str(name)] = row
    return result


def _prepare_hourly_demand(root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    base = root / "data" / "processed" / "unit1"
    features = pd.read_parquet(base / "demand_features.parquet")
    labels = pd.read_parquet(base / "demand_labels.parquet")
    _assert_unique(features, DEMAND_KEY, "Unit I hourly features")
    _assert_unique(labels, DEMAND_KEY, "Unit I hourly labels")
    feature_count, label_count = len(features), len(labels)
    merged = features.merge(labels, on=DEMAND_KEY, how="outer", suffixes=("", "_label"),
                            validate="one_to_one", indicator=True)
    unmatched_feature = int(merged["_merge"].eq("left_only").sum())
    unmatched_label = int(merged["_merge"].eq("right_only").sum())
    if unmatched_feature or unmatched_label:
        raise ValueError(f"Hourly feature/label keys do not align: unmatched_features={unmatched_feature}, unmatched_labels={unmatched_label}")
    if len(merged) != feature_count or len(merged) != label_count:
        raise ValueError("Hourly feature/label join changed row count")
    split_mismatch = int(merged["split"].astype(str).ne(merged["split_label"].astype(str)).sum())
    if split_mismatch:
        raise ValueError(f"Hourly feature/label split mismatch rows={split_mismatch}")
    if not merged["origin"].astype(str).eq("synthetic").all():
        raise ValueError("Hourly synthetic inputs contain non-synthetic provenance")

    frame = merged[DEMAND_KEY + ["split", "origin"]].copy()
    frame["list_price_inr"] = pd.to_numeric(merged["list_price_inr"], errors="coerce")
    frame["product_name"] = merged["name"].astype("string").fillna(merged["sku_id"].astype(str))
    numeric_fields = [
        "markdown_fraction", "remaining_hours_min", "lag_sales_1h", "lag_sales_24h",
        "rolling_mean_sales_7d", "stock_qty", "quarantined_qty", "lag_footfall_1h",
        "lag_footfall_24h", "lagged_ambient_temp_c", "lagged_rain_mm",
    ]
    missing = sorted(set(numeric_fields + ["category"]) - set(merged.columns))
    if missing:
        raise ValueError(f"Hourly allowlist features are unavailable: {missing}")
    for column in numeric_fields:
        frame[column] = pd.to_numeric(merged[column], errors="coerce")
    frame["category"] = merged["category"].astype("string").fillna("__MISSING__")
    frame["demand_target"] = pd.to_numeric(merged["demand_target"], errors="raise")
    target = frame["demand_target"].to_numpy(dtype=float)
    if not np.isfinite(target).all() or (target < 0).any() or not np.equal(target, np.floor(target)).all():
        raise ValueError("Synthetic hourly demand_target must be a finite nonnegative integer count")
    frame["demand_target"] = frame["demand_target"].astype("int64")
    frame["decision_ts"] = pd.to_datetime(frame["decision_ts"], utc=True).dt.tz_convert("Asia/Kolkata")
    frame["hour"] = frame["decision_ts"].dt.hour.astype("int8")
    frame["day_of_week"] = frame["decision_ts"].dt.dayofweek.astype("int8")
    frame["remaining_hours_model"] = frame["remaining_hours_min"]
    frame["is_open_selling_hour"] = frame["hour"].between(8, 21).astype(bool)
    remaining = frame["remaining_hours_min"]
    frame["expiry_urgency_bin"] = pd.cut(
        remaining, bins=[-np.inf, 24, 48, 72, np.inf],
        labels=["0_24h", "24_48h", "48_72h", "over_72h"], right=True,
    ).astype("string").fillna("unknown")
    frame["stockout_target_audit"] = pd.to_numeric(merged["stockout_target"], errors="raise").astype("int8")
    counts = frame.groupby("split", sort=True).size().to_dict()
    expected = {"train": 136080, "validation": 28080, "test": 30240}
    if counts != expected:
        raise ValueError(f"Unit I hourly row counts differ from the validated split contract: {counts}")
    return frame, {
        "feature_rows": int(feature_count), "label_rows": int(label_count),
        "joined_rows": int(len(frame)), "unmatched_feature_rows": unmatched_feature,
        "unmatched_label_rows": unmatched_label, "duplicate_feature_keys": 0,
        "duplicate_label_keys": 0, "split_mismatch_rows": split_mismatch,
        "expected_split_rows": expected,
    }


def _prepare_lot_sales(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    base = root / "data" / "processed" / "unit1"
    features = pd.read_parquet(base / "joined_features.parquet")
    labels = pd.read_parquet(base / "lot_labels.parquet")
    _assert_unique(features, LOT_KEY, "Unit I lot features")
    _assert_unique(labels, LOT_KEY, "Unit I lot labels")
    feature_count, label_count = len(features), len(labels)
    labels = labels.rename(columns={"split": "split_label", "origin": "origin_label"})
    merged = features.merge(labels, on=LOT_KEY, how="left", suffixes=("", "_label"),
                            validate="one_to_one", indicator=True)
    unmatched_features = int(merged["_merge"].eq("left_only").sum())
    feature_keys = pd.MultiIndex.from_frame(features[LOT_KEY])
    label_keys = pd.MultiIndex.from_frame(labels[LOT_KEY])
    unmatched_labels = int((~label_keys.isin(feature_keys)).sum())
    if unmatched_labels or len(merged) != feature_count:
        raise ValueError(f"Lot key join mismatch: unmatched_labels={unmatched_labels}; row multiplication={len(merged) != feature_count}")
    labeled = merged.loc[merged["_merge"].eq("both")].copy()
    if len(labeled) != label_count:
        raise ValueError("Lot left join did not preserve the expected labeled rows")
    if int(merged["_merge"].eq("left_only").sum()) != feature_count - label_count:
        raise ValueError("Unexpected count of unlabeled boundary-crossing lot snapshots")
    if "split" in labeled:
        split_mismatch = int(labeled["split"].astype(str).ne(labeled["split_label"].astype(str)).sum())
    else:
        split_mismatch = 0
        merged["split"] = merged["split_label"]
        unlabeled_mask = merged["_merge"].eq("left_only")
        ts = pd.to_datetime(merged.loc[unlabeled_mask, "decision_ts"], utc=True).dt.tz_convert("Asia/Kolkata")
        merged.loc[unlabeled_mask, "split"] = np.select(
            [ts < pd.Timestamp("2026-03-05", tz="Asia/Kolkata"), ts < pd.Timestamp("2026-03-18", tz="Asia/Kolkata")],
            ["train", "validation"], default="test",
        )
        labeled = merged.loc[merged["_merge"].eq("both")].copy()
    window_crossings = int(labeled["target_window_hours"].ne(24).sum())
    if split_mismatch or window_crossings:
        raise ValueError(f"Lot labels cross incompatible split/horizon: split_mismatch={split_mismatch}, horizons={window_crossings}")
    frame = labeled[LOT_KEY + ["split", "origin", "sku_id"]].copy()
    columns = {
        "markdown_fraction": "phase2_markdown_fraction",
        "remaining_hours": "phase2_remaining_hours",
        "category": "phase2_category",
        "footfall_lag": "phase2_footfall_lag",
        "lag_sales_1d": "phase2_lag_sales_1d",
        "day_of_week": "phase2_day_of_week",
    }
    for output, source in columns.items():
        if source not in labeled:
            raise ValueError(f"Lot model allowlist feature {source!r} is missing")
        frame[output] = labeled[source].to_numpy()
    for column in LOT_NUMERIC:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["category"] = frame["category"].astype("string").fillna("__MISSING__")
    frame["allocated_sales_target"] = pd.to_numeric(labeled["demand_target"], errors="raise")
    frame["target_window_hours"] = pd.to_numeric(labeled["target_window_hours"], errors="raise").astype("int16")
    target = frame["allocated_sales_target"].to_numpy(dtype=float)
    if not np.isfinite(target).all() or (target < 0).any() or not np.equal(target, np.floor(target)).all():
        raise ValueError("Lot allocated-sales target must be a finite nonnegative integer quantity")
    frame["allocated_sales_target"] = frame["allocated_sales_target"].astype("int64")
    frame["decision_ts"] = pd.to_datetime(frame["decision_ts"], utc=True).dt.tz_convert("Asia/Kolkata")
    frame["expiry_urgency_bin"] = pd.cut(
        frame["remaining_hours"], bins=[-np.inf, 24, 48, 72, np.inf],
        labels=["0_24h", "24_48h", "48_72h", "over_72h"], right=True,
    ).astype("string").fillna("unknown")
    frame["day_of_week"] = pd.to_numeric(frame["day_of_week"], errors="coerce")
    if len(frame) != 14380:
        raise ValueError(f"Unexpected labeled lot row count: {len(frame)}")
    unlabeled = merged.loc[merged["_merge"].eq("left_only"), LOT_KEY + ["split", "origin"]].copy()
    unlabeled["decision_ts"] = pd.to_datetime(unlabeled["decision_ts"], utc=True).dt.tz_convert("Asia/Kolkata")
    return frame, unlabeled, {
        "feature_rows": int(feature_count), "label_rows": int(label_count),
        "joined_labeled_rows": int(len(frame)), "unlabeled_inference_rows": int(len(unlabeled)),
        "unmatched_label_rows": unmatched_labels, "duplicate_feature_keys": 0,
        "duplicate_label_keys": 0, "split_mismatch_rows": split_mismatch,
        "target_window_crossing_rows": window_crossings,
    }


def _add_real_history(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values(["city_id", "store_id", "product_id", "dt", "hour"], kind="stable").reset_index(drop=True)
    frame["dt"] = pd.to_datetime(frame["dt"], errors="raise")
    frame["hour"] = pd.to_numeric(frame["hour"], errors="raise").astype("int8")
    frame["day_of_week"] = frame["dt"].dt.dayofweek.astype("int8")
    frame["markdown_fraction"] = 1.0 - pd.to_numeric(frame["discount"], errors="raise")
    frame["normalized_hourly_sale"] = pd.to_numeric(frame["normalized_hourly_sale"], errors="raise")
    status = pd.to_numeric(frame["hours_stock_status"], errors="raise")
    if not status.isin([0, 1]).all():
        raise ValueError(f"Unexpected FreshRetailNet availability codes: {sorted(status.unique())}")
    frame["hours_stock_status"] = status.astype("int8")
    frame["is_fully_available"] = status.eq(0)
    frame["stockout_censored"] = status.eq(1)
    history = frame["normalized_hourly_sale"].where(frame["is_fully_available"])
    groups = frame.groupby(["city_id", "store_id", "product_id"], sort=False)["normalized_hourly_sale"]
    masked = frame.assign(_observed_instock=history).groupby(["city_id", "store_id", "product_id"], sort=False)["_observed_instock"]
    frame["lag_sales_1h"] = masked.shift(1)
    frame["lag_sales_24h"] = masked.shift(24)
    frame["rolling_mean_sales_7d"] = masked.transform(lambda values: values.shift(1).rolling(168, min_periods=1).mean())
    for source, target in [("avg_temperature", "weather_temp_lag_24h"), ("precpt", "weather_rain_lag_24h")]:
        if source in frame:
            frame[target] = frame.groupby(["city_id", "store_id", "product_id"], sort=False)[source].shift(24)
        else:
            frame[target] = np.nan
    frame["origin"] = frame.get("origin", "real_world_freshretailnet_train")
    return frame.drop(columns=["_observed_instock"], errors="ignore")


def _prepare_real_train(root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    hourly_path = root / "data" / "processed" / "unit1" / "hourly_sales_long.parquet"
    frame = pd.read_parquet(hourly_path)
    frame = _add_real_history(frame)
    dates = pd.Series(sorted(frame["dt"].dt.normalize().unique()))
    if len(dates) != 90:
        raise ValueError(f"FreshRetailNet development train sample should contain 90 dates, found {len(dates)}")
    train_end = dates.iloc[62]
    validation_end = dates.iloc[75]
    normalized_dates = frame["dt"].dt.normalize()
    frame["split"] = np.select(
        [normalized_dates.le(train_end), normalized_dates.le(validation_end)],
        ["train", "validation"], default="test",
    )
    required = set(REAL_NUMERIC + REAL_CATEGORICAL + ["normalized_hourly_sale", "split", "is_fully_available"])
    if missing := sorted(required - set(frame.columns)):
        raise ValueError(f"FreshRetailNet real-track features are missing: {missing}")
    if frame.duplicated(["city_id", "store_id", "product_id", "dt", "hour"]).any():
        raise ValueError("FreshRetailNet hourly train sample contains duplicate entity/time keys")
    sample_audit = {
        "source": "data/processed/unit1/hourly_sales_long.parquet",
        "source_origin": "real_world_freshretailnet_train",
        "rows": int(len(frame)),
        "distinct_dates": int(len(dates)),
        "date_min": str(dates.iloc[0].date()), "date_max": str(dates.iloc[-1].date()),
        "entity_series": int(frame[["city_id", "store_id", "product_id"]].drop_duplicates().shape[0]),
        "stockout_rows": int(frame["stockout_censored"].sum()),
        "stockout_coverage_percent": float(frame["stockout_censored"].mean() * 100),
        "fully_available_rows": int(frame["is_fully_available"].sum()),
        "fully_available_fraction": float(frame["is_fully_available"].mean()),
        "split_date_ranges": {
            split: [str(group["dt"].min().date()), str(group["dt"].max().date())]
            for split, group in frame.groupby("split", sort=True)
        },
    }
    return frame, sample_audit


def prepare_training_data(project_root: str | Path, *, development: bool = False) -> dict[str, Any]:
    """Build the three Unit II tracks without reading FreshRetailNet eval data."""
    root = Path(project_root).resolve()
    output = root / "data" / "processed" / "unit2" / "training_data"
    output.mkdir(parents=True, exist_ok=True)
    safe_inputs = [
        root / "data/processed/unit1/demand_features.parquet",
        root / "data/processed/unit1/demand_labels.parquet",
        root / "data/processed/unit1/joined_features.parquet",
        root / "data/processed/unit1/lot_labels.parquet",
        root / "data/processed/unit1/hourly_sales_long.parquet",
    ]
    before = {str(path.relative_to(root)): _sha256(path) for path in safe_inputs}
    synthetic, hourly_join = _prepare_hourly_demand(root)
    lot, lot_inference, lot_join = _prepare_lot_sales(root)
    real, real_audit = _prepare_real_train(root)

    if development:
        stores = sorted(synthetic.store_id.astype(str).unique())[:1]
        skus = sorted(synthetic.sku_id.astype(str).unique())[:8]
        synthetic = synthetic.loc[synthetic.store_id.astype(str).isin(stores) & synthetic.sku_id.astype(str).isin(skus)].copy()
        lot = lot.loc[lot.store_id.astype(str).isin(stores) & lot.sku_id.astype(str).isin(skus)].copy()
        lot_inference = lot_inference.loc[lot_inference.store_id.astype(str).isin(stores) & lot_inference.sku_id.astype(str).isin(skus)].copy()
        real_stores = sorted(real.store_id.unique())[:1]
        real_products = sorted(real.product_id.unique())[:16]
        real = real.loc[real.store_id.isin(real_stores) & real.product_id.isin(real_products)].copy()

    synthetic.to_parquet(output / "synthetic_hourly.parquet", index=False)
    synthetic.loc[synthetic.is_open_selling_hour].to_parquet(output / "synthetic_hourly_open.parquet", index=False)
    lot.to_parquet(output / "lot_allocated_sales.parquet", index=False)
    lot_inference.to_parquet(output / "lot_unlabeled_inference.parquet", index=False)
    real.to_parquet(output / "real_freshretailnet_train.parquet", index=False)
    after = {str(path.relative_to(root)): _sha256(path) for path in safe_inputs}
    if before != after:
        raise RuntimeError("One or more Unit I source artifacts changed while preparing Unit II")

    expected_hourly = {"train": 136080, "validation": 28080, "test": 30240}
    expected_lot = {"train": 10302, "validation": 1937, "test": 2141}
    hourly_open_counts = synthetic.loc[synthetic.is_open_selling_hour].groupby("split").size().astype(int).to_dict()
    lot_counts = lot.groupby("split").size().astype(int).to_dict()
    split_audit = {
        "synthetic_hourly": {
            "all_rows_by_split": synthetic.groupby("split").size().astype(int).to_dict(),
            "open_hour_rows_by_split": hourly_open_counts,
            "closed_hour_rows_by_split": synthetic.loc[~synthetic.is_open_selling_hour].groupby("split").size().astype(int).to_dict(),
            "expected_all_rows_by_split": expected_hourly,
            "actual_equals_contract": bool(not development and synthetic.groupby("split").size().astype(int).to_dict() == expected_hourly),
            "open_hours": [8, 21], "horizon_hours": 1,
            "target_definition": "synthetic latent integer customer demand at store/SKU/hour grain",
        },
        "lot_allocated_sales": {
            "labeled_rows_by_split": lot_counts,
            "expected_labeled_rows_by_split": expected_lot,
            "unlabeled_boundary_rows_preserved_for_inference": int(len(lot_inference)),
            "horizon_hours": 24,
            "target_definition": "FEFO-allocated POS sales for this lot during its 24-hour window; not SKU latent demand",
        },
        "freshretailnet_train_sample": {
            "rows_by_split": real.groupby("split").size().astype(int).to_dict(),
            "fully_available_rows_by_split": real.loc[real.is_fully_available].groupby("split").size().astype(int).to_dict(),
            "stockout_rows_by_split": real.loc[real.stockout_censored].groupby("split").size().astype(int).to_dict(),
            "row_counts": real_audit,
            "split_method": "first 63, next 13, final 14 dates from the reproducible 90-day train sample",
            "target_definition": "observed normalized hourly sales on fully available (status 0) observations",
        },
        "join_audits": {"synthetic_hourly": hourly_join, "lot": lot_join},
        "development_mode": bool(development),
        "no_eval_data_read_during_prepare": True,
    }
    (root / "reports/unit2").mkdir(parents=True, exist_ok=True)
    (root / "reports/unit2/split_audit.json").write_text(json.dumps(split_audit, indent=2, default=str), encoding="utf-8")
    (root / "reports/unit2/source_checksums_before_after.json").write_text(json.dumps({"before": before, "after": after, "all_match": before == after}, indent=2), encoding="utf-8")
    leakage = {
        "explicit_allowlists_used": True,
        "excluded_columns": [
            "current realized sales", "current latent demand", "sales_target", "lost_demand_target",
            "stockout_target", "spoilage_target", "expired_target", "quarantine_disposal_target",
            "future waste", "future stockout outcomes", "closing stock", "base_daily_demand",
            "price_elasticity simulator parameter", "customer_count current interval", "same-day realized weather",
            "current/future sensor observations", "raw current sales in the FreshRetailNet target interval",
        ],
        "synthetic_current_sales_feature_columns": [],
        "real_stockout_observations_excluded_from_primary_target": True,
        "unlabeled_lot_boundary_rows_excluded_from_fit": int(len(lot_inference)),
        "features": {
            "synthetic_hourly": ["markdown_fraction", "remaining_hours_min", "hour", "day_of_week", "lag_sales_1h", "lag_sales_24h", "rolling_mean_sales_7d", "stock_qty", "quarantined_qty", "lag_footfall_1h", "lag_footfall_24h", "lagged_ambient_temp_c", "lagged_rain_mm", "category", "store_id", "sku_id"],
            "real_freshretailnet": REAL_NUMERIC + REAL_CATEGORICAL,
            "lot_allocated_sales": LOT_NUMERIC + LOT_CATEGORICAL,
        },
        "lag_construction": "shifted prior fully available normalized sales; current target values masked when stock status is censored",
        "no_fit_transform_on_validation_test": True,
        "split_horizon_boundary_checked": True,
        "development_mode": bool(development),
    }
    (root / "reports/unit2/leakage_audit.json").write_text(json.dumps(leakage, indent=2), encoding="utf-8")
    feature_schema = {
        "synthetic_hourly": {"target": "demand_target", "grain": DEMAND_KEY, "numeric": SYNTHETIC_NUMERIC, "categorical": ["category", "store_id", "sku_id"]},
        "real_freshretailnet": {"target": "normalized_hourly_sale", "grain": ["city_id", "store_id", "product_id", "dt", "hour"], "numeric": REAL_NUMERIC, "categorical": REAL_CATEGORICAL, "stockout_label": "hours_stock_status"},
        "lot_allocated_sales": {"target": "allocated_sales_target", "grain": LOT_KEY, "numeric": LOT_NUMERIC, "categorical": LOT_CATEGORICAL},
        "allowed_markdowns": list(ALLOWED_MARKDOWNS),
        "development_mode": bool(development),
    }
    (root / "reports/unit2/feature_schema.json").write_text(json.dumps(feature_schema, indent=2), encoding="utf-8")
    return {"split_audit": split_audit, "leakage_audit": leakage, "feature_schema": feature_schema}
