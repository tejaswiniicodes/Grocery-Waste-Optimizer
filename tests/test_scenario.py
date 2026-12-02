from __future__ import annotations

import pandas as pd

from grocery_optimizer.scenario.simulator import simulate_scenario


def test_catalog_distribution_and_synthetic_labels(scenario_result):
    products = scenario_result.tables["products.csv"]
    assert len(products) == 30
    assert products["category"].value_counts().to_dict() == {"Dairy": 8, "Fruits": 8, "Vegetables": 8, "Bakery": 6}
    assert products["sku_id"].is_unique
    assert (products["list_price_inr"] > products["unit_cost_inr"]).all()
    assert set(products["origin"]) == {"synthetic"}


def test_same_seed_reproduces_core_outputs(scenario_config, scenario_result):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    profile = {hour: 1 / 14 for hour in range(8, 22)}
    duplicate = simulate_scenario(
        scenario_config, root, days=3, seed=42,
        calibration={"hourly_profile": profile, "hourly_profile_record": {"status": "assumed_test_profile"}},
    )
    for name in ["lots.csv", "markdown_history.csv", "demand_truth.parquet", "pos.csv", "lot_events.parquet"]:
        pd.testing.assert_frame_equal(scenario_result.tables[name], duplicate.tables[name])
    pd.testing.assert_frame_equal(scenario_result.sensor_events, duplicate.sensor_events)
