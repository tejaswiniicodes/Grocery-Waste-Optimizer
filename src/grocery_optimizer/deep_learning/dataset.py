"""Leakage-aware store/SKU/day construction for two aligned 24-hour targets."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "opening_stock_qty", "opening_quarantine_qty", "opening_lot_count",
    "min_remaining_shelf_life_hours", "max_temperature_exposure_degree_hours",
    "lag_sales_1h", "lag_sales_24h", "rolling_mean_sales_7d",
    "markdown_fraction", "lag_footfall_1h", "lag_footfall_24h",
    "lagged_ambient_temp_c", "lagged_rain_mm", "temp_c", "humidity_pct",
    "zone_cumulative_exposure_degree_hours", "day_of_week_sin", "day_of_week_cos",
]
CATEGORICAL_FEATURES = ["store_id", "sku_id", "category"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass
class DatasetPartitions:
    """Daily decision rows and their chronological split labels."""

    frame: pd.DataFrame
    feature_columns: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    audit: dict[str, Any]

    def split(self, name: str) -> pd.DataFrame:
        return self.frame.loc[self.frame["split"].eq(name)].copy().reset_index(drop=True)


def _read_unit1(root: Path, filename: str) -> pd.DataFrame:
    path = root / "data" / "processed" / "unit1" / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required Unit I artifact is missing: {path}")
    return pd.read_parquet(path)


def _key_date(frame: pd.DataFrame, timestamp: str) -> pd.Series:
    return pd.to_datetime(frame[timestamp]).dt.strftime("%Y-%m-%d")


def build_joint_daily_dataset(project_root: str | Path) -> DatasetPartitions:
    """Build one row per store/SKU/opening day using only time-t features.

    At 08:00, demand is the sum of 24 hourly latent-demand labels in
    ``[decision_ts, decision_ts + 24h)``. Closed-hour labels are zero, so the
    sum represents that day's open selling hours. Spoilage is represented as
    affected units out of saleable opening units, using Unit I's lot labels for
    the same 24-hour window. This supports the blueprint's per-unit risk head
    and exposure-weighted binomial loss. A separate binary store/SKU event
    target is retained for event-level precision/recall reporting. Expiry and
    quarantine disposal are audit-only counts. Hourly demand is aggregated
    before joining lot labels, preventing demand duplication across lots.
    """
    root = Path(project_root).resolve()
    demand_features = _read_unit1(root, "demand_features.parquet")
    demand_labels = _read_unit1(root, "demand_labels.parquet")
    lot_features = _read_unit1(root, "joined_features.parquet")
    lot_labels = _read_unit1(root, "lot_labels.parquet")

    for frame, name in ((demand_features, "demand_features"), (demand_labels, "demand_labels"), (lot_features, "joined_features"), (lot_labels, "lot_labels")):
        frame["decision_ts"] = pd.to_datetime(frame["decision_ts"])
        if "origin" in frame and not frame["origin"].dropna().astype(str).eq("synthetic").all():
            raise ValueError(f"{name} contains rows without synthetic provenance")
    keys = ["store_id", "sku_id", "decision_ts"]

    opened = demand_features.loc[demand_features.decision_ts.dt.hour.eq(8)].copy()
    if opened.duplicated(keys).any():
        raise ValueError("demand_features has duplicate 08:00 store/SKU decision keys")
    opened["decision_date"] = _key_date(opened, "decision_ts")

    # The Unit I lot table is at lot grain. Collapse it before joining to any
    # demand labels, which remain at store/SKU/hour grain.
    lot_open = lot_features.loc[lot_features.decision_ts.dt.hour.eq(8)].copy()
    lot_open["decision_date"] = _key_date(lot_open, "decision_ts")
    opening_inventory = (
        lot_open.groupby(["store_id", "sku_id", "decision_ts", "decision_date"], as_index=False, sort=False)
        .agg(
            opening_stock_qty=("stock_qty", "sum"),
            opening_quarantine_qty=("quarantined_qty", "sum"),
            opening_lot_count=("lot_id", "nunique"),
            min_remaining_shelf_life_hours=("remaining_hours", "min"),
            max_temperature_exposure_degree_hours=("temp_exposure_degree_hours", "max"),
        )
    )
    # Unit I demand features may carry their own rolled-up inventory columns.
    # Use the lot-level point-in-time snapshot as the canonical source so the
    # daily model never gets suffixed or ambiguous inventory features.
    inventory_features = [
        "opening_stock_qty", "opening_quarantine_qty", "opening_lot_count",
        "min_remaining_shelf_life_hours", "max_temperature_exposure_degree_hours",
    ]
    opened = opened.drop(columns=[column for column in inventory_features if column in opened.columns])
    opened = opened.merge(
        opening_inventory,
        on=["store_id", "sku_id", "decision_ts", "decision_date"],
        how="left", validate="one_to_one",
    )
    for column in ("opening_stock_qty", "opening_quarantine_qty", "opening_lot_count", "max_temperature_exposure_degree_hours"):
        opened[column] = opened[column].fillna(0.0)
    # A SKU with no lot snapshot has no remaining shelf life at decision time.
    # It remains missing and is imputed using the training partition only.
    stock_mismatch = int((
        opened["stock_qty"].fillna(0).astype(float) - opened["opening_stock_qty"].astype(float)
    ).abs().gt(1e-8).sum())
    quarantine_mismatch = int((
        opened["quarantined_qty"].fillna(0).astype(float) - opened["opening_quarantine_qty"].astype(float)
    ).abs().gt(1e-8).sum())
    if stock_mismatch or quarantine_mismatch:
        raise ValueError(
            "Aggregated lot snapshots do not reconcile to the Unit I point-in-time "
            f"SKU snapshot (stock={stock_mismatch}, quarantine={quarantine_mismatch})"
        )

    # Map each hourly label to the 08:00 window that contains it. This creates
    # exactly 24 labels per decision window, including closed-hour zero rows.
    labels = demand_labels.copy()
    label_hour = labels.decision_ts.dt.hour
    label_day = labels.decision_ts.dt.normalize()
    labels["window_start"] = label_day.where(label_hour.ge(8), label_day - pd.Timedelta(days=1)) + pd.Timedelta(hours=8)
    demand_daily = (
        labels.groupby(["store_id", "sku_id", "window_start", "split"], as_index=False, sort=False)
        .agg(demand_target=("demand_target", "sum"), demand_label_rows=("demand_target", "size"))
    )
    # Keep only complete 24-hour targets that remain inside one chronological
    # split. No target windows are truncated or allowed to cross partitions.
    demand_daily = demand_daily.loc[demand_daily.demand_label_rows.eq(24)].copy()
    demand_daily["decision_date"] = demand_daily.window_start.dt.strftime("%Y-%m-%d")
    if demand_daily.duplicated(["store_id", "sku_id", "window_start"]).any():
        raise ValueError("Demand labels have multiple split rows for one 24-hour decision window")

    lot_targets = lot_labels.loc[lot_labels.decision_ts.dt.hour.eq(8)].copy()
    lot_targets["decision_date"] = _key_date(lot_targets, "decision_ts")
    spoilage_daily = (
        lot_targets.groupby(["store_id", "sku_id", "decision_ts", "decision_date", "split"], as_index=False, sort=False)
        .agg(
            spoilage_units_target=("spoilage_target", "sum"),
            expired_units_excluded=("expired_target", "sum"),
            quarantine_disposal_units_excluded=("quarantine_disposal_target", "sum"),
            lot_label_rows=("lot_id", "nunique"),
        )
    )
    if spoilage_daily.duplicated(keys).any():
        raise ValueError("Lot labels contain duplicate store/SKU/decision/split groups")

    daily = opened.merge(
        demand_daily.drop(columns="window_start"),
        left_on=["store_id", "sku_id", "decision_date", "split"],
        right_on=["store_id", "sku_id", "decision_date", "split"],
        how="inner", validate="one_to_one",
    )
    daily = daily.merge(
        spoilage_daily.drop(columns="split"),
        on=keys + ["decision_date"], how="left", validate="one_to_one",
    )
    daily["spoilage_units_target"] = daily["spoilage_units_target"].fillna(0).astype("int64")
    for column in ("expired_units_excluded", "quarantine_disposal_units_excluded", "lot_label_rows"):
        daily[column] = daily[column].fillna(0)
    daily["spoilage_exposure_units"] = daily["opening_stock_qty"].fillna(0).astype("int64")
    if (daily.spoilage_units_target > daily.spoilage_exposure_units).any():
        bad = daily.loc[daily.spoilage_units_target > daily.spoilage_exposure_units,
                        ["store_id", "sku_id", "decision_ts", "spoilage_units_target", "spoilage_exposure_units"]]
        raise ValueError(f"Spoilage labels exceed saleable opening exposure: {bad.head().to_dict(orient='records')}")
    daily["spoilage_target"] = daily.spoilage_units_target.gt(0).astype("int64")
    daily["spoilage_rate_target"] = np.divide(
        daily.spoilage_units_target.to_numpy(dtype=float),
        daily.spoilage_exposure_units.to_numpy(dtype=float),
        out=np.zeros(len(daily), dtype=float), where=daily.spoilage_exposure_units.to_numpy() > 0,
    )
    daily["decision_hour"] = daily.decision_ts.dt.hour
    weekday = daily.decision_ts.dt.dayofweek.astype(float)
    daily["day_of_week_sin"] = np.sin(2 * np.pi * weekday / 7.0)
    daily["day_of_week_cos"] = np.cos(2 * np.pi * weekday / 7.0)

    if daily.duplicated(["store_id", "sku_id", "decision_date"]).any():
        raise ValueError("Joint training table is not unique at store/SKU/day grain")
    if not daily["demand_label_rows"].eq(24).all():
        raise ValueError("A retained demand target does not contain a full 24-hour window")
    if not daily["spoilage_target"].isin([0, 1]).all() or not daily["spoilage_rate_target"].between(0, 1).all():
        raise ValueError("Spoilage event/rate targets are outside their valid ranges")
    if set(daily["split"].unique()) != {"train", "validation", "test"}:
        raise ValueError(f"Expected train/validation/test partitions, found {daily.split.unique().tolist()}")

    root_output = root / "data" / "processed" / "unit5"
    root_output.mkdir(parents=True, exist_ok=True)
    feature_columns = MODEL_FEATURES.copy()
    daily.to_parquet(root_output / "joint_daily_dataset.parquet", index=False)
    audit = {
        "rows": int(len(daily)),
        "grain": "one store/SKU/08:00 decision per local day",
        "partition_rows": {str(k): int(v) for k, v in daily.split.value_counts().to_dict().items()},
        "spoilage_event_positive_counts": {str(k): int(v) for k, v in daily.groupby("split").spoilage_target.sum().items()},
        "spoilage_event_negative_counts": {str(k): int(v) for k, v in daily.groupby("split").spoilage_target.apply(lambda s: (s == 0).sum()).items()},
        "spoilage_exposure_units": {str(k): int(v) for k, v in daily.groupby("split").spoilage_exposure_units.sum().items()},
        "spoilage_positive_units": {str(k): int(v) for k, v in daily.groupby("split").spoilage_units_target.sum().items()},
        "spoilage_zero_exposure_rows": int(daily.spoilage_exposure_units.eq(0).sum()),
        "demand_target_window_hours": 24,
        "demand_open_hours_per_window": 14,
        "spoilage_target_window_hours": 24,
        "demand_label_rows_per_sample": 24,
        "stock_snapshot_mismatches": stock_mismatch,
        "quarantine_snapshot_mismatches": quarantine_mismatch,
        "lot_grain_aggregated_before_demand_join": True,
        "expiry_and_quarantine_used_as_predictors": False,
        "expiry_and_quarantine_counts_are_audit_only": True,
        "feature_names": feature_columns,
        "target_definitions": {
            "demand_target": "sum of 24 hourly latent-demand labels from 08:00 inclusive to next-day 08:00 exclusive; closed hours are zero",
            "spoilage_target": "binary event flag derived from positive spoilage units among saleable opening units over the 24-hour Unit I label window",
            "spoilage_rate_target": "spoilage units divided by saleable opening units; trained as per-unit risk with binomial exposure weighting",
        },
    }
    (root_output / "joint_dataset_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return DatasetPartitions(daily, feature_columns, NUMERIC_FEATURES.copy(), CATEGORICAL_FEATURES.copy(), audit)


def make_preprocessor(numeric: list[str] | None = None, categorical: list[str] | None = None) -> ColumnTransformer:
    """Create train-fitted imputation, scaling and one-hot preprocessing."""
    numeric = NUMERIC_FEATURES if numeric is None else numeric
    categorical = CATEGORICAL_FEATURES if categorical is None else categorical
    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]), numeric),
            ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
