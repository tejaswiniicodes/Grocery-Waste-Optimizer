"""Price and context validation shared by the Unit III optimizer."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


ALLOWED_MARKDOWNS = np.array([0.00, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50], dtype=np.float64)
REQUIRED_FORECAST_FEATURES = (
    "category", "store_id", "sku_id", "lag_sales_1h", "lag_sales_24h",
    "rolling_mean_sales_7d", "stock_qty", "quarantined_qty",
    "lag_footfall_1h", "lag_footfall_24h", "lagged_ambient_temp_c", "lagged_rain_mm",
)


def calculate_selling_prices(list_price_inr: float, markdown_actions: Sequence[float] = ALLOWED_MARKDOWNS) -> np.ndarray:
    """Return prices using INR list price × (1 − markdown fraction)."""
    price = float(list_price_inr)
    actions = np.asarray(markdown_actions, dtype=np.float64)
    if not np.isfinite(price) or price <= 0:
        raise ValueError("list_price_inr must be finite and positive")
    if actions.ndim != 1 or not np.isfinite(actions).all():
        raise ValueError("markdown_actions must be a finite one-dimensional array")
    allowed = np.isclose(actions[:, None], ALLOWED_MARKDOWNS[None, :], atol=1e-9, rtol=0).any(axis=1)
    if not allowed.all():
        invalid = actions[~allowed].tolist()
        raise ValueError(f"markdown actions are not configured: {invalid}")
    if np.unique(actions).size != actions.size:
        raise ValueError("markdown_actions cannot contain duplicates")
    return np.multiply(price, np.subtract(1.0, actions))


def finite_nonnegative(value: Any, name: str, *, allow_zero: bool = True) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not np.isfinite(numeric) or numeric < 0 or (not allow_zero and numeric == 0):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return numeric


def finite_positive(value: Any, name: str) -> float:
    return finite_nonnegative(value, name, allow_zero=False)


def parse_aware_timestamp(value: Any, name: str) -> pd.Timestamp:
    if value is None or value == "":
        raise ValueError(f"{name} is required")
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError(f"{name} must include a timezone")
    if pd.isna(stamp):
        raise ValueError(f"{name} must be a valid timestamp")
    return stamp


def json_safe(value: Any) -> Any:
    """Recursively convert numerical and timestamp values to JSON-safe types."""
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value

