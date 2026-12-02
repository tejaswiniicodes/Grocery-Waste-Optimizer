from __future__ import annotations

import pandas as pd
import pytest

from grocery_optimizer.optimization.multi_lot import LotBucket, StateSpaceLimitError, poisson_demand_outcomes, solve_multi_lot_dp
from grocery_optimizer.optimization.pricing import ALLOWED_MARKDOWNS


def test_poisson_fulfillment_is_not_min_of_mean_and_stock():
    outcomes = poisson_demand_outcomes(2.0, 1)
    expected = sum(probability * min(1, demand) for demand, probability in outcomes)
    assert 0 < expected < 1.0
    assert abs(expected - (1.0 - __import__("math").exp(-2.0))) < 1e-12


def test_shared_sku_demand_is_allocated_once_in_fefo_order():
    start = pd.Timestamp("2026-03-05 08:00", tz="Asia/Kolkata")
    lots = [
        LotBucket("L_OLD", start + pd.Timedelta(days=1) - pd.Timedelta(hours=3), start - pd.Timedelta(days=1), 1, 1, 0, 5, 0.5),
        LotBucket("L_NEW", start + pd.Timedelta(days=2) - pd.Timedelta(hours=3), start, 2, 2, 0, 5, 0.5),
    ]
    periods = [
        {"start": start, "close": start + pd.Timedelta(hours=14), "next_open": start + pd.Timedelta(days=1)},
        {"start": start + pd.Timedelta(days=1), "close": start + pd.Timedelta(days=1, hours=14), "next_open": start + pd.Timedelta(days=2)},
    ]
    def forecast(period, state, action):
        return {"expected_demand": 3.0, "supported": True}

    result = solve_multi_lot_dp(
        lots, periods, list_price_inr=10, markdown_actions=ALLOWED_MARKDOWNS,
        forecast_provider=forecast, spoilage_probability_per_period=0,
    )
    first = result["schedule"][0]
    assert result["status"] == "optimized"
    assert first["expected_demand_units"] == 3.0
    assert first["expected_fulfilled_sales_units"] <= first["expected_demand_units"]
    assert abs(first["expected_fefo_sales_by_lot"]["L_OLD"] - (1.0 - __import__("math").exp(-3.0))) < 1e-12
    assert first["expected_fefo_sales_by_lot"]["L_NEW"] > 0
    total = result["expected_fulfilled_sales_units"] + result["expected_waste_units"] + result["terminal_inventory_units"]
    assert abs(total - 3.0) < 1e-9


def test_lot_state_bound_stops_large_state_space():
    start = pd.Timestamp("2026-03-05 08:00", tz="Asia/Kolkata")
    lots = [LotBucket(f"L{i}", start + pd.Timedelta(days=2), start, 10, 10, 0, 5, 0.5) for i in range(3)]
    periods = [{"start": start, "close": start + pd.Timedelta(hours=14), "next_open": start + pd.Timedelta(days=1)}]
    with pytest.raises(StateSpaceLimitError, match="exceed the configured bound"):
        solve_multi_lot_dp(
            lots, periods, list_price_inr=10, markdown_actions=ALLOWED_MARKDOWNS,
            forecast_provider=lambda *_: {"expected_demand": 1, "supported": True}, max_state_count=100,
        )
