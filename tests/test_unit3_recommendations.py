from __future__ import annotations

import copy
import json

import pandas as pd
from conftest import PROJECT_ROOT

from grocery_optimizer.optimization.recommendations import optimize_markdown
import grocery_optimizer.optimization.forecast_adapter as forecast_module


def _context():
    now = pd.Timestamp("2026-03-05 08:00", tz="Asia/Kolkata")
    return {
        "store_id": "S001", "sku_id": "BAK001", "product_name": "White bread loaf",
        "decision_ts": now, "list_price_inr": 42.0, "unit_cost_inr": 26.04,
        "disposal_cost_per_unit_inr": 1.04, "current_markdown_fraction": 0.2,
        "forecast_features": {
            "category": "Bakery", "store_id": "S001", "sku_id": "BAK001",
            "lag_sales_1h": 1, "lag_sales_24h": 2, "rolling_mean_sales_7d": 0.4,
            "stock_qty": 2, "quarantined_qty": 0, "lag_footfall_1h": 3, "lag_footfall_24h": 30,
            "lagged_ambient_temp_c": 22, "lagged_rain_mm": 0, "hour": 8, "day_of_week": 3,
        },
        "lots": [{
            "lot_id": "L1", "received_at": now - pd.Timedelta(days=1),
            "expiry_at": now + pd.Timedelta(days=1) - pd.Timedelta(hours=3),
            "saleable_units": 2, "physical_units": 2, "quarantined_units": 0,
            "unit_cost_inr": 26.04, "disposal_cost_per_unit_inr": 1.04, "eligibility_known": True,
        }],
    }


def test_expired_quarantined_zero_and_missing_eligibility_do_not_receive_sale_recommendations(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/optimization.yaml").write_text("allowed_markdowns: [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5]\n", encoding="utf-8")
    base = _context()
    expired = copy.deepcopy(base)
    expired["lots"][0]["expiry_at"] = expired["decision_ts"] - pd.Timedelta(hours=1)
    expired["forecast_features"]["stock_qty"] = 0
    assert optimize_markdown(expired, project_root=tmp_path)["recommendation_status"] == "no_sale_expired_inventory"
    quarantined = copy.deepcopy(base)
    quarantined["lots"][0].update({"saleable_units": 0, "physical_units": 2, "quarantined_units": 2})
    quarantined["forecast_features"].update({"stock_qty": 0, "quarantined_qty": 2})
    assert optimize_markdown(quarantined, project_root=tmp_path)["recommendation_status"] == "no_sale_quarantined_inventory"
    zero = copy.deepcopy(base)
    zero["lots"][0].update({"saleable_units": 0, "physical_units": 0})
    zero["forecast_features"]["stock_qty"] = 0
    assert optimize_markdown(zero, project_root=tmp_path)["recommendation_status"] == "no_sale_zero_inventory"
    missing = copy.deepcopy(base)
    missing["lots"][0]["eligibility_known"] = False
    assert optimize_markdown(missing, project_root=tmp_path)["recommendation_status"] == "review_required"


def test_unsupported_forecast_actions_return_manual_review_without_fallback(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/optimization.yaml").write_text("allowed_markdowns: [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5]\n", encoding="utf-8")

    def unsupported(*args, **kwargs):
        return {"predicted_hourly_demand": 3.0, "supported": False, "training_support_rows": 0, "support_warning": "SKU context unsupported"}

    monkeypatch.setattr(forecast_module, "predict_demand", unsupported)
    result = optimize_markdown(_context(), project_root=tmp_path)
    assert result["recommendation_status"] == "review_required_unsupported_forecast"
    assert result["recommended_markdown_fraction"] is None
    assert result["human_review_required"] is True
    assert result["forecast_support_warnings"]


def test_saved_actual_recommendation_is_serializable_and_human_reviewed():
    path = PROJECT_ROOT / "reports/unit3/optimization_summary.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["recommendation_status"] == "recommendation_available_for_human_review"
    assert result["human_review_required"] is True
    assert result["store_id"] == "S001" and result["sku_id"] == "BAK001"
    assert result["available_eligible_inventory_units"] == 10
    json.dumps(result, allow_nan=False)

