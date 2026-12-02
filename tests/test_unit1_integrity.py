from pathlib import Path

import pandas as pd

from grocery_optimizer.unit1.pipeline import Unit1Runner


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_phase1_and_phase2_manifest_checksums_remain_intact():
    result = Unit1Runner(PROJECT_ROOT).verify_manifests()
    assert result["phase1"]["issues"] == []
    assert result["phase2"]["issues"] == []


def test_train_only_loader_never_opens_eval_sample():
    runner = Unit1Runner(PROJECT_ROOT)
    data = runner.load_inputs()
    assert "freshretail_train" in data
    assert "freshretail_eval" not in data
    assert not (PROJECT_ROOT / "data/processed/unit1/freshretailnet_eval_sample.parquet").exists()


def test_unit1_inference_outputs_are_target_free_when_present():
    out = PROJECT_ROOT / "data/processed/unit1"
    demand_path, joined_path = out / "demand_features.parquet", out / "joined_features.parquet"
    if not demand_path.exists() or not joined_path.exists():
        return  # The CLI feature stage is an explicit prerequisite for artifact inspection.
    demand, joined = pd.read_parquet(demand_path), pd.read_parquet(joined_path)
    targets = {"demand_target", "sales_target", "lost_demand_target", "stockout_target", "spoilage_target", "expired_target", "quarantine_disposal_target", "target_window_hours"}
    assert not (targets & set(demand.columns))
    assert not (targets & set(joined.columns))
    assert len(pd.read_parquet(out / "demand_labels.parquet")) > 0
    assert len(pd.read_parquet(out / "lot_labels.parquet")) > 0
