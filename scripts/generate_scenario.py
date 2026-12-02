"""Generate a reproducible Phase 2 synthetic grocery scenario."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grocery_optimizer.scenario.artifacts import FIGURES, PROCESSED_PARQUET, RAW_CSV, RAW_PARQUET, REPORT_FILES, write_artifacts
from grocery_optimizer.scenario.simulator import simulate_scenario


def _output_targets(output_root: Path) -> list[Path]:
    return (
        [output_root / "data/raw/synthetic" / name for name in RAW_CSV + RAW_PARQUET + ["sensors.jsonl"]]
        + [output_root / "data/processed" / name for name in PROCESSED_PARQUET]
        + [output_root / "reports" / name for name in REPORT_FILES]
        + [output_root / "outputs/figures/phase2" / name for name in FIGURES]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and validate Project 24 synthetic grocery data.")
    parser.add_argument("--config", default="configs/scenario.yaml", help="Scenario YAML path, relative to project root by default.")
    parser.add_argument("--seed", type=int, help="Override the configured random seed.")
    parser.add_argument("--days", type=int, help="Override simulation duration; short runs are kept under data/interim/.")
    parser.add_argument("--output-dir", help="Output root for this run. Defaults to the project root for 90 days.")
    parser.add_argument("--force", action="store_true", help="Replace only known Phase 2 output files at the selected output root.")
    parser.add_argument("--skip-plots", action="store_true", help="Skip SVG validation figures.")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    if not config_path.is_file():
        parser.error(f"Configuration not found: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    days = int(args.days if args.days is not None else config["simulation_days"])
    seed = int(args.seed if args.seed is not None else config["random_seed"])
    config["random_seed"] = seed
    config["simulation_days"] = days
    if args.output_dir:
        output_root = Path(args.output_dir)
        if not output_root.is_absolute():
            output_root = PROJECT_ROOT / output_root
    elif days < int(yaml.safe_load(config_path.read_text(encoding="utf-8"))["simulation_days"]):
        output_root = PROJECT_ROOT / "data" / "interim" / f"phase2_smoke_{days}d_seed{seed}"
    else:
        output_root = PROJECT_ROOT

    targets = _output_targets(output_root)
    existing = [path for path in targets if path.exists()]
    if existing and not args.force:
        listed = "\n".join(f"  - {path}" for path in existing[:12])
        raise SystemExit(
            "Refusing to overwrite existing Phase 2 outputs. Use --force to replace the listed generated files only, "
            "or choose --output-dir.\n" + listed
        )
    if args.force:
        for path in existing:
            path.unlink()

    print(f"Generating {days} days with seed {seed} into {output_root}", flush=True)
    result = simulate_scenario(config, PROJECT_ROOT, days=days, seed=seed)
    manifest, validation, summary = write_artifacts(result, output_root, PROJECT_ROOT, make_plots=not args.skip_plots)
    print(f"Wrote {len(manifest)} data artifacts ({int(manifest['file_size_bytes'].sum()):,} bytes).", flush=True)
    print(f"Validation: {(validation['status'] == 'pass').sum()} pass, {(validation['status'] == 'warning').sum()} warning, {(validation['status'] == 'fail').sum()} fail.", flush=True)
    print(f"Summary: {output_root / 'reports' / 'simulation_summary.json'}", flush=True)
    print(f"Inventory conservation difference: {summary['inventory']['conservation']['difference_units']} units.", flush=True)
    return 1 if (validation["status"] == "fail").any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
