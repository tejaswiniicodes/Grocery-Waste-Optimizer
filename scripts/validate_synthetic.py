"""Re-run Phase 2 data checks against generated on-disk artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grocery_optimizer.scenario.artifacts import RAW_CSV, validate_result


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a generated Project 24 synthetic dataset.")
    parser.add_argument("--data-root", help="Run root; defaults to the project root.")
    parser.add_argument("--config", default="configs/scenario.yaml")
    args = parser.parse_args()
    run_root = Path(args.data_root) if args.data_root else PROJECT_ROOT
    if not run_root.is_absolute():
        run_root = PROJECT_ROOT / run_root
    raw = run_root / "data/raw/synthetic"
    processed = run_root / "data/processed"
    reports = run_root / "reports"
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    summary = json.loads((reports / "simulation_summary.json").read_text(encoding="utf-8"))
    split_report = json.loads((reports / "data_split_report.json").read_text(encoding="utf-8"))
    tables = {name: pd.read_csv(raw / name) for name in RAW_CSV}
    for name in ["demand_truth.parquet"]:
        tables[name] = pd.read_parquet(raw / name)
    for name in [
        "lot_events.parquet", "features.parquet", "features_inference.parquet",
        "demand_features.parquet", "demand_inference_features.parquet",
    ]:
        tables[name] = pd.read_parquet(processed / name)
    sensors = pd.read_json(raw / "sensors.jsonl", lines=True, convert_dates=False)
    result = SimpleNamespace(
        tables=tables,
        sensor_events=sensors,
        config={**config, "random_seed": summary["simulation"]["seed"], "simulation_days": summary["simulation"]["days"]},
        split_report=split_report,
        final_inventory=summary["final_inventory"],
    )
    validation = validate_result(result)
    reports.mkdir(parents=True, exist_ok=True)
    validation.to_csv(reports / "synthetic_validation_report.csv", index=False, encoding="utf-8")
    print(validation[["check", "status", "issue_count", "details"]].to_string(index=False))
    print(f"\nValidation report: {reports / 'synthetic_validation_report.csv'}")
    return 1 if (validation["status"] == "fail").any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
