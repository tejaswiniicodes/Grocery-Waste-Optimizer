from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from conftest import PROJECT_ROOT
from grocery_optimizer.modelling.data_preparation import ALLOWED_MARKDOWNS
from grocery_optimizer.modelling.forecasting import predict_candidate_demands, predict_demand


class ConstantForecast:
    def predict(self, frame):
        return [-1.0 for _ in range(len(frame))]


def test_training_allowlists_exclude_targets_and_simulator_truth():
    audit = json.loads((PROJECT_ROOT / "reports/unit2/leakage_audit.json").read_text(encoding="utf-8"))
    synthetic = audit["features"]["synthetic_hourly"]
    real = audit["features"]["real_freshretailnet"]
    excluded = {"demand_target", "sales_target", "lost_demand_target", "stockout_target", "base_daily_demand", "price_elasticity", "customer_count", "closing_stock"}
    assert not excluded.intersection(synthetic)
    assert not excluded.intersection(real)
    assert audit["no_fit_transform_on_validation_test"] is True
    assert audit["real_stockout_observations_excluded_from_primary_target"] is True


def test_candidate_markdown_prices_and_support_flags_are_json_serializable(tmp_path):
    import joblib

    artifact = tmp_path / "model.joblib"
    joblib.dump(ConstantForecast(), artifact)
    model_dir = tmp_path / "outputs/models/unit2/synthetic_demand"
    model_dir.mkdir(parents=True)
    bundle = {
        "model_id": "fixture", "model_version": "test-v1", "model_kind": "sklearn",
        "artifact": str(artifact), "feature_columns": ["markdown_fraction"],
        "observed_markdown_range": [0.0, 0.2],
        "supported_categories": ["Dairy"], "supported_stores": ["S1"], "supported_skus": ["SKU1"],
        "numeric_ranges": {"hour": [8, 21], "remaining_hours_min": [1, 200]},
        "support_counts": {"Dairy|over_72h|0.10": 25},
    }
    (model_dir / "best_model.json").write_text(json.dumps(bundle), encoding="utf-8")
    features = {
        "category": "Dairy", "store_id": "S1", "sku_id": "SKU1",
        "list_price_inr": 100.0, "markdown_fraction": 0.1, "hour": 8,
        "remaining_hours_min": 100,
    }
    single = predict_demand(features, project_root=tmp_path)
    assert single["predicted_hourly_demand"] == 0.0
    result = predict_candidate_demands(features, [0.1, 0.5], project_root=tmp_path)
    ten_percent, fifty_percent = result["candidates"]
    assert ten_percent["candidate_selling_price_inr"] == 90.0
    assert ten_percent["training_support_rows"] == 25
    assert ten_percent["supported"] is True
    assert fifty_percent["candidate_selling_price_inr"] == 50.0
    assert fifty_percent["outside_overall_training_markdown_range"] is True
    assert fifty_percent["supported"] is False
    assert len(ten_percent["hourly_predictions"]) == 14
    assert set(ALLOWED_MARKDOWNS) == {0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5}
    json.dumps(result)


def test_candidate_interface_rejects_unpermitted_action(tmp_path):
    import joblib

    artifact = tmp_path / "model.joblib"
    joblib.dump(ConstantForecast(), artifact)
    folder = tmp_path / "outputs/models/unit2/synthetic_demand"
    folder.mkdir(parents=True)
    (folder / "best_model.json").write_text(json.dumps({
        "model_id": "fixture", "model_version": "test-v1", "model_kind": "sklearn",
        "artifact": str(artifact), "feature_columns": ["markdown_fraction"],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported markdown"):
        predict_candidate_demands({"hour": 8}, [0.15], project_root=tmp_path)
