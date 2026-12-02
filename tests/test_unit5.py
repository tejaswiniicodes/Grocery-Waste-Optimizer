from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from grocery_audit import (
    audit_expiry_and_quarantine,
    detect_invalid_quantities,
    reconcile_sales,
    run_data_integrity_checks,
    validate_inventory_conservation,
)
from grocery_optimizer.deep_learning.dataset import (
    CATEGORICAL_FEATURES, NUMERIC_FEATURES,
    DatasetPartitions, build_joint_daily_dataset,
)


def _torch_or_skip():
    if getattr(sys, "_torch_import_started", False):
        pytest.skip("A prior PyTorch import was blocked by Windows Application Control")
    try:
        import torch
    except (OSError, ImportError) as exc:
        if "Application Control policy has blocked" in str(exc) or getattr(sys, "_torch_import_started", False):
            pytest.skip(f"Windows Application Control blocked the official torch CPU DLL: {exc}")
        raise
    return torch


def _write_joint_fixture(root: Path) -> None:
    unit1 = root / "data" / "processed" / "unit1"
    unit1.mkdir(parents=True, exist_ok=True)
    specs = [
        ("2026-01-01", "train", 0),
        ("2026-01-10", "validation", 0),
        ("2026-01-20", "test", 1),
    ]
    demand_features = []
    demand_labels = []
    joined_features = []
    lot_labels = []
    for date, split, event in specs:
        decision = pd.Timestamp(f"{date} 08:00:00", tz="Asia/Kolkata")
        feature = {name: 1.0 for name in NUMERIC_FEATURES}
        feature.update({name: "S001" for name in CATEGORICAL_FEATURES})
        feature.update({"store_id": "S001", "sku_id": "DAI001", "category": "Dairy", "decision_ts": decision,
                        "split": split, "origin": "synthetic", "stock_qty": 5, "quarantined_qty": 1})
        demand_features.append(feature)
        for hour in range(24):
            demand_labels.append({
                "store_id": "S001", "sku_id": "DAI001", "decision_ts": decision + pd.Timedelta(hours=hour),
                "demand_target": int(8 <= hour < 22), "split": split, "target_window_hours": 1,
                "origin": "synthetic",
            })
        for lot_index in range(2):
            lot_id = f"{split}_{lot_index}"
            joined_features.append({
                "store_id": "S001", "sku_id": "DAI001", "lot_id": lot_id, "decision_ts": decision,
                "stock_qty": 3 if lot_index == 0 else 2, "quarantined_qty": 1 if lot_index == 0 else 0,
                "remaining_hours": 36 + lot_index, "temp_exposure_degree_hours": 2 + lot_index,
                "origin": "synthetic",
            })
            lot_labels.append({
                "store_id": "S001", "sku_id": "DAI001", "lot_id": lot_id, "decision_ts": decision,
                "spoilage_target": event if lot_index == 0 else 0,
                "expired_target": 1 if lot_index == 1 else 0,
                "quarantine_disposal_target": 2 if lot_index == 1 else 0,
                "target_window_hours": 24, "split": split, "origin": "synthetic",
            })
    pd.DataFrame(demand_features).to_parquet(unit1 / "demand_features.parquet", index=False)
    pd.DataFrame(demand_labels).to_parquet(unit1 / "demand_labels.parquet", index=False)
    pd.DataFrame(joined_features).to_parquet(unit1 / "joined_features.parquet", index=False)
    pd.DataFrame(lot_labels).to_parquet(unit1 / "lot_labels.parquet", index=False)


def test_joint_dataset_is_one_row_per_store_sku_day_and_keeps_targets_separate(tmp_path):
    _write_joint_fixture(tmp_path)
    from grocery_optimizer.deep_learning.dataset import build_joint_daily_dataset

    data = build_joint_daily_dataset(tmp_path)
    assert len(data.frame) == 3
    assert not data.frame.duplicated(["store_id", "sku_id", "decision_date"]).any()
    assert data.frame.demand_target.tolist() == [14, 14, 14]
    assert data.frame.spoilage_target.tolist() == [0, 0, 1]
    assert data.frame.spoilage_units_target.tolist() == [0, 0, 1]
    assert data.frame.spoilage_rate_target.tolist() == [0.0, 0.0, 0.2]
    assert data.frame.spoilage_exposure_units.tolist() == [5, 5, 5]
    assert data.frame.opening_stock_qty.tolist() == [5, 5, 5]
    assert data.frame.opening_quarantine_qty.tolist() == [1, 1, 1]
    assert data.frame.expired_units_excluded.tolist() == [1, 1, 1]
    assert data.frame.quarantine_disposal_units_excluded.tolist() == [2, 2, 2]
    assert data.audit["lot_grain_aggregated_before_demand_join"] is True
    assert data.audit["demand_target_window_hours"] == data.audit["spoilage_target_window_hours"] == 24
    assert not ({"demand_target", "spoilage_target", "expired_units_excluded"} & set(data.feature_columns))


def test_invalid_quantities_and_sales_reconciliation():
    source = pd.DataFrame({"store_id": ["S1", "S1", "S1"], "sku_id": ["A", "A", "B"], "qty_sold": [2, 3, 4]})
    reference = pd.DataFrame({"store_id": ["S1", "S1"], "sku_id": ["A", "B"], "expected_quantity": [5, 4]})
    reconciled = reconcile_sales(source, reference)
    assert reconciled.reconciled.all()
    invalid = detect_invalid_quantities(pd.DataFrame({"qty": [1, 0, -1, 2.5, np.nan]}), ["qty"])
    assert len(invalid) == 4


def test_inventory_conservation_adapter_reuses_unit1_ledger():
    from grocery_optimizer.unit1.ledger import BatchLedger
    from grocery_optimizer.unit1.models import InventoryLot, Product

    at = datetime(2026, 1, 1, 8, tzinfo=ZoneInfo("Asia/Kolkata"))
    product = Product("A", "A", "Dairy", "each", 10, 5, 3, 5, "chiller")
    ledger = BatchLedger()
    lot = InventoryLot("L1", "S1", product, at, at + timedelta(days=2))
    ledger.register_lot(lot)
    lot.receive(2, at)
    lot.sell(1, at + timedelta(hours=1))
    events = pd.DataFrame([
        {"lot_id": "L1", "event_type": "RECEIPT", "qty": 2},
        {"lot_id": "L1", "event_type": "SALE", "qty": 1},
    ])
    result = validate_inventory_conservation(events, ledger, pd.DataFrame([{"lot_id": "L1", "store_id": "S1", "sku_id": "A"}]))
    assert result.conservation_ok.all()


def test_expiry_quarantine_and_integrity_audits():
    at = "2026-01-01T08:00:00+05:30"
    expiry = "2026-01-03T08:00:00+05:30"
    lots = pd.DataFrame([{"lot_id": "L1", "received_at": at, "expiry_at": expiry}])
    waste = pd.DataFrame([
        {"event_id": "W1", "lot_id": "L1", "event_ts": expiry, "waste_type": "expired", "waste_qty": 1, "quarantine_disposal": False, "origin": "synthetic"},
        {"event_id": "W2", "lot_id": "L1", "event_ts": expiry, "waste_type": "temperature_related", "waste_qty": 2, "quarantine_disposal": True, "origin": "synthetic"},
    ])
    result = audit_expiry_and_quarantine(lots, waste)
    assert result["audit_passed"]
    assert result["quarantine_disposal_units"] == 2
    assert result["expiry_before_expiry_at"] == 0
    integrity = run_data_integrity_checks({
        "pos": pd.DataFrame([{"event_id": "P1", "event_ts": at, "store_id": "S1", "sku_id": "A", "qty_sold": 1, "origin": "synthetic"}]),
        "sensors": pd.DataFrame([{"event_id": "S1", "event_ts": at, "store_id": "S1", "storage_zone": "z", "temp_c": 3, "origin": "synthetic"}]),
        "products": pd.DataFrame([{"sku_id": "A", "category": "Dairy", "storage_zone": "z", "temp_limit_c": 5, "origin": "synthetic"}]),
        "lots": lots.assign(store_id="S1", sku_id="A", initial_qty=1, origin="synthetic"),
        "waste_events": waste,
    })
    assert integrity["all_passed"]


def test_multitask_network_output_shapes_and_ranges():
    torch = _torch_or_skip()
    from grocery_optimizer.deep_learning.model import DemandSpoilageNetwork

    model = DemandSpoilageNetwork(7)
    demand, spoilage_logits = model(torch.zeros((4, 7), dtype=torch.float32))
    probability = torch.sigmoid(spoilage_logits)
    assert demand.shape == spoilage_logits.shape == (4, 1)
    assert torch.all(demand >= 0)
    assert torch.all((probability >= 0) & (probability <= 1))


def test_training_history_saved_state_reload_and_metrics(tmp_path):
    torch = _torch_or_skip()

    from grocery_optimizer.deep_learning.dataset import DatasetPartitions
    from grocery_optimizer.deep_learning.evaluation import evaluate_saved_model
    from grocery_optimizer.deep_learning.model import DemandSpoilageNetwork
    from grocery_optimizer.deep_learning.training import train_multitask

    rows = []
    base_date = {"train": "2026-01-01", "validation": "2026-02-01", "test": "2026-03-01"}
    for split, n in (("train", 20), ("validation", 8), ("test", 8)):
        for index in range(n):
            rows.append({
                "x": float(index), "category": "A" if index % 2 else "B",
                "store_id": "S1", "sku_id": f"SKU{index % 2}",
                "decision_ts": pd.Timestamp(base_date[split], tz="Asia/Kolkata") + pd.Timedelta(days=index),
                "split": split, "demand_target": float(index % 5), "spoilage_target": int(index % 4 == 0),
                "spoilage_units_target": int(index % 4 == 0), "spoilage_exposure_units": 10,
                "spoilage_rate_target": float(int(index % 4 == 0) / 10),
            })
    frame = pd.DataFrame(rows)
    partitions = DatasetPartitions(
        frame=frame, feature_columns=["x", "category"], numeric_features=["x"],
        categorical_features=["category"], audit={"target_definitions": {"demand_target": "d", "spoilage_target": "s"}},
    )
    assert partitions.split("train").decision_ts.max() < partitions.split("validation").decision_ts.min()
    assert partitions.split("validation").decision_ts.max() < partitions.split("test").decision_ts.min()
    (tmp_path / "data" / "processed" / "unit5").mkdir(parents=True)
    result = train_multitask(partitions, tmp_path, epochs=5, batch_size=8, seed=7)
    assert result["epochs_completed"] >= 1
    history = pd.read_csv(tmp_path / "reports" / "unit5" / "training_history.csv")
    assert np.isfinite(history[["train_loss", "validation_loss"]].to_numpy()).all()
    state = torch.load(tmp_path / "outputs" / "models" / "unit5" / "demand_spoilage_model.pt", map_location="cpu", weights_only=True)
    model = DemandSpoilageNetwork(1 + 2)  # one numeric plus training-fitted categories
    model.load_state_dict(state)
    metrics = evaluate_saved_model(tmp_path, partitions)
    assert metrics["rows"] == {"train": 20, "validation": 8, "test": 8}
    assert 0 <= metrics["spoilage"]["event_level_model_test"]["recall"] <= 1


def test_real_spark_rdd_and_dataframe_aggregation_agree():
    from grocery_optimizer.distributed.spark_etl import _configure_spark_launch, _restore_spark_launch, _set_java_home
    from grocery_optimizer.distributed.rdd_demo import run_rdd_demo
    from pyspark.sql import SparkSession

    state = _configure_spark_launch(_set_java_home(), Path.cwd())
    spark = None
    try:
        spark = (SparkSession.builder.master("local[1]").appName("Project24-Unit5-Test")
                 .config("spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "1")
                 .config("spark.driver.host", "127.0.0.1").getOrCreate())
        spark.sparkContext.setLogLevel("ERROR")
        rows = [("S1", "A", 2), ("S1", "A", 3), ("S2", "B", 4), ("S2", "B", 0)]
        frame = spark.createDataFrame(rows, ["store_id", "sku_id", "qty_sold"])
        result = run_rdd_demo(frame)
        assert result["rdd_dataframe_agree"]
        assert result["result_keys"] == 2
        assert result["total_quantity"] == 9
    finally:
        try:
            if spark is not None:
                spark.stop()
        finally:
            _restore_spark_launch(state)
