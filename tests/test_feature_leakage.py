from __future__ import annotations

import pandas as pd


def test_inference_exports_have_no_labels_or_future_windows(scenario_result):
    lot_features = scenario_result.tables["features.parquet"]
    lot_inference = scenario_result.tables["features_inference.parquet"]
    demand_features = scenario_result.tables["demand_features.parquet"]
    demand_inference = scenario_result.tables["demand_inference_features.parquet"]
    assert not any("target" in column.casefold() or "future" in column.casefold() for column in lot_inference.columns)
    assert not any("target" in column.casefold() or "future" in column.casefold() for column in demand_inference.columns)
    assert {"demand_target", "spoilage_target", "expired_target"}.issubset(lot_features.columns)
    assert "demand_target" in demand_features
    assert "demand_target" not in demand_inference
    for row in lot_features.itertuples(index=False):
        boundary = next(item for item in scenario_result.split_report["boundaries"] if item["split"] == row.split)
        assert row.decision_ts + pd.Timedelta(hours=24) <= pd.Timestamp(boundary["end_ts_exclusive"])
    assert set(lot_features["origin"]) == {"synthetic"}
