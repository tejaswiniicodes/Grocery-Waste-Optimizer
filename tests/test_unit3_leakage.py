from __future__ import annotations

import pandas as pd

from grocery_optimizer.optimization.forecast_adapter import DecisionPeriod, ForecastAdapter
from grocery_optimizer.optimization.multi_lot import LotBucket
import grocery_optimizer.optimization.forecast_adapter as forecast_module


def test_future_adapter_advances_only_clock_stock_and_within_day_lag(monkeypatch, tmp_path):
    start = pd.Timestamp("2026-03-05 08:00", tz="Asia/Kolkata")
    close = start + pd.Timedelta(hours=14)
    lot = LotBucket("L1", start + pd.Timedelta(days=1) - pd.Timedelta(hours=3), start - pd.Timedelta(days=1), 2, 2, 0, 10, 0.5)
    period = DecisionPeriod(start, close, start + pd.Timedelta(days=1), tuple(pd.date_range(start, close - pd.Timedelta(hours=1), freq="1h")))
    rows = []

    def fake_predict(features, *, project_root=None):
        rows.append(dict(features))
        return {"predicted_hourly_demand": 0.5, "supported": True, "training_support_rows": 10, "support_warning": None}

    monkeypatch.setattr(forecast_module, "predict_demand", fake_predict)
    features = {
        "category": "Bakery", "store_id": "S001", "sku_id": "BAK001",
        "lag_sales_1h": 7.0, "lag_sales_24h": 9.0, "rolling_mean_sales_7d": 0.5,
        "stock_qty": 2, "quarantined_qty": 0, "lag_footfall_1h": 10, "lag_footfall_24h": 20,
        "lagged_ambient_temp_c": 22.0, "lagged_rain_mm": 0.0,
    }
    adapter = ForecastAdapter(features, [lot], [period], project_root=tmp_path, list_price_inr=42.0, markdown_actions=[0.0])
    forecast = adapter.provider(0, (2,), 0)
    assert forecast["supported"] is True
    assert forecast["expected_demand"] == 7.0
    assert rows[0]["stock_qty"] == 2.0
    assert rows[1]["stock_qty"] == 1.5
    assert rows[1]["lag_sales_1h"] == 0.5
    assert all(row["lag_sales_24h"] == 9.0 for row in rows)
    assert all(row["lagged_ambient_temp_c"] == 22.0 and row["lag_footfall_24h"] == 20 for row in rows)
    assert all(not any("target" in key or "actual" in key or "realized" in key for key in row) for row in rows)
