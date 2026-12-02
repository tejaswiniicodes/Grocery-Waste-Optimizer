from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from conftest import PROJECT_ROOT
from grocery_optimizer.modelling.data_preparation import _assert_unique


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_duplicate_key_validation_rejects_multiplying_join():
    frame = pd.DataFrame({"store_id": ["S1", "S1"], "sku_id": ["A", "A"], "decision_ts": ["t", "t"]})
    try:
        _assert_unique(frame, ["store_id", "sku_id", "decision_ts"], "fixture")
    except ValueError as exc:
        assert "duplicate key rows" in str(exc)
    else:
        raise AssertionError("duplicate keys must be rejected")


def test_hourly_join_grain_open_hours_and_split_counts():
    path = PROJECT_ROOT / "data/processed/unit2/training_data/synthetic_hourly.parquet"
    frame = pd.read_parquet(path)
    assert not frame.duplicated(["store_id", "sku_id", "decision_ts"]).any()
    assert frame.groupby("split").size().to_dict() == {"test": 30240, "train": 136080, "validation": 28080}
    open_frame = frame.loc[frame.is_open_selling_hour]
    assert open_frame.groupby("split").size().to_dict() == {"test": 17640, "train": 79380, "validation": 16380}
    assert open_frame.hour.between(8, 21).all()
    assert pd.api.types.is_integer_dtype(frame.demand_target)
    assert frame.demand_target.ge(0).all()


def test_lot_allocated_target_is_one_row_per_lot_decision_and_boundary_rows_stay_unlabeled():
    base = PROJECT_ROOT / "data/processed/unit2/training_data"
    lot = pd.read_parquet(base / "lot_allocated_sales.parquet")
    inference = pd.read_parquet(base / "lot_unlabeled_inference.parquet")
    assert not lot.duplicated(["store_id", "lot_id", "decision_ts"]).any()
    assert len(lot) == 14380
    assert len(inference) == 495
    assert "allocated_sales_target" in lot
    assert "allocated_sales_target" not in inference
    assert lot.allocated_sales_target.ge(0).all()
    assert lot.target_window_hours.eq(24).all()


def test_real_primary_rows_are_fully_available_and_keep_normalized_target():
    frame = pd.read_parquet(PROJECT_ROOT / "data/processed/unit2/training_data/real_freshretailnet_train.parquet")
    assert frame.is_fully_available.eq(frame.hours_stock_status.eq(0)).all()
    assert frame.stockout_censored.eq(frame.hours_stock_status.eq(1)).all()
    assert (frame.markdown_fraction - (1 - frame.discount)).abs().max() < 1e-12
    assert frame.normalized_hourly_sale.dtype.kind == "f"
    assert frame.groupby("split").size().to_dict() == {"test": 26880, "train": 120960, "validation": 24960}


def test_source_checksums_survived_preparation():
    report = json.loads((PROJECT_ROOT / "reports/unit2/source_checksums_before_after.json").read_text(encoding="utf-8"))
    assert report["all_match"] is True
    for relative, expected in report["before"].items():
        assert _sha256(PROJECT_ROOT / relative) == expected
