"""Daily forecast adapter over the frozen Phase 4 hourly model."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from grocery_optimizer.modelling.forecasting import predict_demand

from .multi_lot import LotBucket
from .pricing import REQUIRED_FORECAST_FEATURES


@dataclass(frozen=True)
class DecisionPeriod:
    """One SKU price interval: open time until close, followed by expiry checks."""

    start: pd.Timestamp
    close: pd.Timestamp
    next_open: pd.Timestamp
    hours: tuple[pd.Timestamp, ...]

    def as_dict(self) -> dict[str, Any]:
        return {"start": self.start, "close": self.close, "next_open": self.next_open, "hours": self.hours}


def build_decision_periods(
    decision_ts: pd.Timestamp,
    lots: Sequence[LotBucket],
    *,
    opening_hour: int = 8,
    closing_hour: int = 22,
    max_horizon_days: int = 14,
) -> tuple[list[DecisionPeriod], str | None]:
    """Build daily price intervals through expiry, respecting opening hours.

    The Phase 2 lots expire at 05:00, outside the configured 08:00–22:00 selling
    window. If an expiry falls during an open selling interval, this hourly model
    cannot identify demand within the partial hour, so the adapter requires review.
    """
    stamp = pd.Timestamp(decision_ts)
    if stamp.tzinfo is None or stamp.minute or stamp.second or stamp.microsecond:
        return [], "decision timestamp must be timezone-aware and aligned to a whole hour"
    if not 0 <= opening_hour < closing_hour <= 24:
        return [], "configured retail opening and closing hours are invalid"
    if not lots:
        return [], "inventory lots are required to establish eligibility and expiry"
    latest_expiry = max(pd.Timestamp(lot.expiry_at) for lot in lots)
    current = stamp
    periods: list[DecisionPeriod] = []
    for _ in range(int(max_horizon_days)):
        day_open = current.normalize() + pd.Timedelta(hours=opening_hour)
        if current < day_open:
            start = day_open
        elif current >= current.normalize() + pd.Timedelta(hours=closing_hour):
            start = day_open + pd.Timedelta(days=1)
        else:
            start = current
        if start >= latest_expiry:
            break
        close = start.normalize() + pd.Timedelta(hours=closing_hour)
        next_open = start.normalize() + pd.Timedelta(days=1, hours=opening_hour)
        if any(start < pd.Timestamp(lot.expiry_at) < close for lot in lots):
            return periods, "a lot expires during an open selling interval; hourly demand cannot be safely apportioned around that boundary"
        hours = tuple(pd.date_range(start=start, end=close - pd.Timedelta(hours=1), freq="1h"))
        if hours:
            periods.append(DecisionPeriod(start=start, close=close, next_open=next_open, hours=hours))
        current = next_open
        if current >= latest_expiry:
            break
    if not periods:
        return [], "no open selling period remains before the latest eligible lot expires"
    return periods, None


class ForecastAdapter:
    """Forecast period demand for a single shared SKU across lot states/actions."""

    def __init__(
        self,
        forecast_features: Mapping[str, Any],
        lots: Sequence[LotBucket],
        periods: Sequence[DecisionPeriod],
        *,
        project_root: str | Path,
        list_price_inr: float,
        markdown_actions: Sequence[float],
        demand_multiplier: float = 1.0,
    ) -> None:
        self.features = dict(forecast_features)
        self.lots = tuple(lots)
        self.periods = tuple(periods)
        self.project_root = Path(project_root).resolve()
        self.list_price_inr = float(list_price_inr)
        self.actions = np.asarray(markdown_actions, dtype=np.float64)
        self.demand_multiplier = float(demand_multiplier)
        if not np.isfinite(self.demand_multiplier) or self.demand_multiplier < 0:
            raise ValueError("demand_multiplier must be finite and non-negative")
        self._cache: dict[tuple[int, tuple[int, ...], int], dict[str, Any]] = {}

    def _one(self, period_index: int, state: tuple[int, ...], action_index: int) -> dict[str, Any]:
        key = (period_index, tuple(state), action_index)
        if key in self._cache:
            return self._cache[key]
        period = self.periods[period_index]
        action = float(self.actions[action_index])
        projected_lots = [float(units) for units in state]
        warnings: list[str] = []
        hourly: list[dict[str, Any]] = []
        projected_sales_by_hour: dict[tuple[str, int], float] = {}
        lag_sales_1h = float(self.features["lag_sales_1h"])
        expected_total = 0.0
        for hour_ts in period.hours:
            eligible_at_start = [
                i for i, units in enumerate(state)
                if units > 0 and self.lots[i].expiry_at > hour_ts
            ]
            if not eligible_at_start:
                # Demand can still exist after this simulated stock state sells
                # out; the model's zero-stock feature makes that explicit.
                eligible_for_life = [i for i, units in enumerate(state) if units > 0]
            else:
                eligible_for_life = eligible_at_start
            if eligible_for_life:
                remaining_life = min(
                    (self.lots[i].expiry_at - hour_ts).total_seconds() / 3600.0
                    for i in eligible_for_life
                )
            else:
                remaining_life = max(0.0, float(self.features.get("remaining_hours_min", 0.0)) - (hour_ts - period.start).total_seconds() / 3600.0)
            stock_feature = max(0.0, float(sum(projected_lots[i] for i in eligible_at_start)))
            row = dict(self.features)
            row.update({
                "hour": int(hour_ts.hour),
                "day_of_week": int(hour_ts.dayofweek),
                "remaining_hours_min": float(max(0.0, remaining_life)),
                "remaining_hours_model": float(max(0.0, remaining_life)),
                "stock_qty": stock_feature,
                "markdown_fraction": action,
                "list_price_inr": self.list_price_inr,
                "selling_price_inr": self.list_price_inr * (1.0 - action),
                "lag_sales_1h": lag_sales_1h,
            })
            previous_day_key = ((hour_ts - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), int(hour_ts.hour))
            if previous_day_key in projected_sales_by_hour:
                row["lag_sales_24h"] = projected_sales_by_hour[previous_day_key]
            prediction = predict_demand(row, project_root=self.project_root)
            raw_mean = float(prediction["predicted_hourly_demand"])
            mean = raw_mean * self.demand_multiplier
            expected_total += mean
            support = bool(prediction.get("supported", False))
            if not support and prediction.get("support_warning"):
                warnings.append(str(prediction["support_warning"]))
            saleable_projected = min(mean, stock_feature)
            remaining_sales = saleable_projected
            for index in sorted(eligible_at_start, key=lambda i: (self.lots[i].expiry_at, self.lots[i].received_at, self.lots[i].lot_id)):
                taken = min(projected_lots[index], remaining_sales)
                projected_lots[index] -= taken
                remaining_sales -= taken
                if remaining_sales <= 1e-12:
                    break
            lag_sales_1h = saleable_projected
            projected_sales_by_hour[(hour_ts.strftime("%Y-%m-%d"), int(hour_ts.hour))] = saleable_projected
            hourly.append({
                "hour_ts": hour_ts.isoformat(),
                "predicted_demand_units": mean,
                "raw_model_demand_units": raw_mean,
                "projected_stock_feature_units": stock_feature,
                "projected_fulfilled_sales_for_context_units": saleable_projected,
                "supported": support,
                "training_support_rows": int(prediction.get("training_support_rows", 0)),
                "support_warning": prediction.get("support_warning"),
            })
        supported = bool(hourly) and all(row["supported"] for row in hourly)
        result = {
            "expected_demand": float(expected_total),
            "supported": supported,
            "training_support_rows_min": min((row["training_support_rows"] for row in hourly), default=0),
            "support_warnings": sorted(set(warnings)),
            "hourly_predictions": hourly,
            "period_start": period.start.isoformat(),
            "action_fraction": action,
            "demand_multiplier": self.demand_multiplier,
            "forecast_context": "decision-time lag_sales_24h/rolling mean/weather/footfall frozen; clock, remaining shelf life, stock, and within-interval lag_sales_1h recursively projected",
        }
        self._cache[key] = result
        return result

    def provider(self, period_index: int, lot_state: tuple[int, ...], action_index: int) -> dict[str, Any]:
        return self._one(period_index, lot_state, action_index)


def validate_forecast_features(features: Mapping[str, Any]) -> list[str]:
    missing = [name for name in REQUIRED_FORECAST_FEATURES if name not in features or features[name] is None or pd.isna(features[name])]
    if missing:
        return ["Missing critical Phase 4 forecast inputs: " + ", ".join(missing)]
    numeric = [
        "lag_sales_1h", "lag_sales_24h", "rolling_mean_sales_7d", "stock_qty", "quarantined_qty",
        "lag_footfall_1h", "lag_footfall_24h", "lagged_ambient_temp_c", "lagged_rain_mm",
    ]
    invalid = []
    for name in numeric:
        try:
            if not np.isfinite(float(features[name])) or float(features[name]) < 0:
                invalid.append(name)
        except (TypeError, ValueError):
            invalid.append(name)
    if invalid:
        return ["Invalid critical numeric forecast inputs: " + ", ".join(invalid)]
    return []


def load_phase4_bread_context(project_root: str | Path) -> dict[str, Any]:
    """Load the documented white-bread Unit II example and matching Unit I lots."""
    root = Path(project_root).resolve()
    hourly_path = root / "data/processed/unit2/training_data/synthetic_hourly_open.parquet"
    lot_path = root / "data/processed/unit1/joined_features.parquet"
    product_path = root / "data/raw/synthetic/products.csv"
    if not all(path.is_file() for path in (hourly_path, lot_path, product_path)):
        raise FileNotFoundError("Phase 4 model inputs, Unit I lots, and the synthetic product master are required")
    hourly = pd.read_parquet(hourly_path)
    timestamp = pd.Timestamp("2026-03-05 08:00:00+05:30")
    match = hourly.loc[
        hourly.store_id.eq("S001") & hourly.sku_id.eq("BAK001") & pd.to_datetime(hourly.decision_ts).eq(timestamp)
    ]
    if match.empty:
        raise ValueError("The frozen Phase 4 White bread/S001 demonstration row is missing")
    sample = match.iloc[0]
    lot_frame = pd.read_parquet(lot_path)
    lot_frame = lot_frame.loc[
        lot_frame.store_id.eq(str(sample.store_id))
        & lot_frame.sku_id.eq(str(sample.sku_id))
        & pd.to_datetime(lot_frame.decision_ts).eq(timestamp)
    ].copy()
    products = pd.read_csv(product_path)
    product_match = products.loc[products.sku_id.eq(str(sample.sku_id))]
    if len(product_match) != 1 or lot_frame.empty:
        raise ValueError("Matching product and lot snapshots must be unique and present")
    product = product_match.iloc[0]
    lots: list[dict[str, Any]] = []
    for row in lot_frame.sort_values(["expiry_at", "received_at", "lot_id"], kind="stable").itertuples(index=False):
        expiry = pd.Timestamp(row.expiry_at)
        physical = int(row.physical_qty)
        quarantined = int(row.quarantined_qty)
        eligible = 0 if bool(row.expired_flag) or expiry <= timestamp else int(row.stock_qty)
        lots.append({
            "lot_id": str(row.lot_id),
            "received_at": pd.Timestamp(row.received_at),
            "expiry_at": expiry,
            "saleable_units": eligible,
            "physical_units": physical,
            "quarantined_units": quarantined,
            "unit_cost_inr": float(row.unit_cost_inr),
            "disposal_cost_per_unit_inr": float(row.disposal_cost_inr),
            "eligibility_known": True,
            "origin": "observed_synthetic_scenario_snapshot",
        })
    columns = [
        "markdown_fraction", "remaining_hours_min", "hour", "day_of_week", "lag_sales_1h",
        "lag_sales_24h", "rolling_mean_sales_7d", "stock_qty", "quarantined_qty",
        "lag_footfall_1h", "lag_footfall_24h", "lagged_ambient_temp_c", "lagged_rain_mm",
        "category", "store_id", "sku_id",
    ]
    features = {name: sample[name].item() if hasattr(sample[name], "item") else sample[name] for name in columns}
    return {
        "store_id": str(sample.store_id),
        "sku_id": str(sample.sku_id),
        "product_name": str(sample.product_name),
        "decision_ts": timestamp,
        "list_price_inr": float(product.list_price_inr),
        "unit_cost_inr": float(product.unit_cost_inr),
        "disposal_cost_per_unit_inr": float(product.disposal_cost_inr),
        "current_markdown_fraction": float(sample.markdown_fraction),
        "forecast_features": features,
        "lots": lots,
        "source_description": "Observed Phase 2 synthetic context from the saved Phase 4 validation example; no dataset generation or model fitting was run.",
    }

