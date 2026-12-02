"""CLI orchestration for Unit IV simulation, storage, comparisons and evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from grocery_optimizer.modelling.runner import _verify_phase_manifests
from grocery_optimizer.simulation.benchmarks import run_simulation_benchmark
from grocery_optimizer.simulation.engine import run_paired_experiment
from grocery_optimizer.simulation.evaluation import compare_policies, save_comparison
from grocery_optimizer.simulation.numba_simulator import fefo_allocation_numba, fefo_allocation_python, spoilage_counts_numba, spoilage_counts_python
from grocery_optimizer.simulation.visualization import create_unit4_figures
from grocery_optimizer.storage.benchmarks import benchmark_storage
from grocery_optimizer.storage.hdf5_store import write_hdf5
from grocery_optimizer.storage.memmap_store import write_and_validate_memmap
from grocery_optimizer.storage.structured_arrays import lots_to_structured, structured_array_evidence


TABLE_NAMES = ("summaries", "daily", "decisions", "demand", "lots", "events", "waste", "weather", "footfall", "sensors", "hourly", "products", "stores")


def _mode_name(development: bool) -> str:
    return "development" if development else "final"


def _paths(root: Path, development: bool) -> dict[str, Path]:
    mode = _mode_name(development)
    base = root / "outputs/unit4" / mode
    reports = root / "reports/unit4" / mode
    storage = root / "outputs/storage/unit4" / ("development" if development else "")
    figures = root / "outputs/figures/unit4" / ("development" if development else "")
    return {"base": base, "reports": reports, "storage": storage, "figures": figures}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=True), encoding="utf-8")


def _save_bundle(bundle: dict[str, Any], root: Path, development: bool) -> dict[str, str]:
    paths = _paths(root, development)
    table_dir = paths["base"] / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    for name in TABLE_NAMES:
        frame = bundle.get(name)
        if not isinstance(frame, pd.DataFrame):
            continue
        path = table_dir / f"{name}.parquet"
        frame.to_parquet(path, index=False, engine="pyarrow")
        files[name] = str(path)
    meta = {
        "schema_version": bundle["config"]["storage"]["schema_version"],
        "development": bool(development), "start_date": bundle["start_date"], "days": bundle["days"],
        "scenario_names": bundle["scenario_names"], "seeds": bundle["seeds"],
        "tables": {name: f"tables/{name}.parquet" for name in files},
        "scope": {"store_ids": bundle["config"]["simulation"]["store_ids"], "sku_ids": bundle["config"]["simulation"]["sku_ids"]},
        "provenance": "Synthetic-only paired Unit IV simulation outputs; Phase 2 data and frozen model were read-only.",
    }
    _write_json(paths["base"] / "experiment_metadata.json", meta)
    bundle["table_paths"] = files
    return files


def _load_bundle(root: Path, development: bool) -> dict[str, Any]:
    from datetime import date
    import yaml

    from grocery_optimizer.simulation.engine import _make_world, load_phase6_config

    paths = _paths(root, development)
    metadata_path = paths["base"] / "experiment_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"No Unit IV run bundle at {metadata_path}. Run --stage simulate first.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    bundle: dict[str, Any] = {
        "config": load_phase6_config(root), "development": development,
        "start_date": metadata["start_date"], "days": int(metadata["days"]),
        "scenario_names": metadata["scenario_names"], "seeds": metadata["seeds"],
    }
    for name in TABLE_NAMES:
        relative = metadata["tables"].get(name)
        bundle[name] = pd.read_parquet(paths["base"] / relative) if relative else pd.DataFrame()
    # Recreate keyed exogenous inputs if reading a bundle written before
    # scenario/seed labels were added to those top-level sensor tables.
    if not bundle["sensors"].empty and not {"scenario", "seed"}.issubset(bundle["sensors"].columns):
        phase_path = root / "configs/scenario.yaml"
        with phase_path.open("r", encoding="utf-8") as stream:
            phase_config = yaml.safe_load(stream)
        start = date.fromisoformat(bundle["start_date"])
        weather_frames, footfall_frames, sensor_frames = [], [], []
        for scenario in bundle["scenario_names"]:
            for seed in bundle["seeds"]:
                world = _make_world(
                    root, phase_config, scenario, bundle["config"]["scenarios"][scenario],
                    int(seed), start, int(bundle["days"]),
                    list(map(str, bundle["config"]["simulation"]["store_ids"])),
                    list(map(str, bundle["config"]["simulation"]["sku_ids"])),
                )
                for source, target, collection in ((world["weather"], "weather", weather_frames),
                                                   (world["footfall"], "footfall", footfall_frames),
                                                   (world["sensors"], "sensors", sensor_frames)):
                    labeled = source.copy()
                    labeled["scenario"] = scenario
                    labeled["seed"] = int(seed)
                    collection.append(labeled)
        bundle["weather"] = pd.concat(weather_frames, ignore_index=True) if weather_frames else pd.DataFrame()
        bundle["footfall"] = pd.concat(footfall_frames, ignore_index=True) if footfall_frames else pd.DataFrame()
        bundle["sensors"] = pd.concat(sensor_frames, ignore_index=True) if sensor_frames else pd.DataFrame()
    return bundle


def _model_hashes(root: Path) -> dict[str, str]:
    base = root / "outputs/models/unit2"
    results: dict[str, str] = {}
    if base.is_dir():
        for path in sorted(base.rglob("*")):
            if path.is_file():
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                results[path.relative_to(root).as_posix()] = digest
    return results


def verify_prior_integrity(root: Path) -> dict[str, Any]:
    previous_path = root / "reports/unit3/integrity_verification.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.is_file() else {}
    expected_models = previous.get("unit2_model_artifact_sha256", {})
    observed_models = _model_hashes(root)
    model_match = bool(expected_models) and expected_models == observed_models
    manifest = _verify_phase_manifests(root)
    source_baseline_ok = bool(previous.get("unit1_phase2_source_checksums_match", False))
    report = {
        "phase": "Phase 6 Unit IV",
        "checked_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "phase1_phase2_manifest_verification": manifest,
        "unit1_phase2_source_checksums_match_before_phase6": source_baseline_ok,
        "unit2_model_artifact_count": len(observed_models),
        "unit2_model_artifacts_unchanged_from_unit3": model_match,
        "unit2_model_artifact_sha256": observed_models,
        "previous_unit3_integrity_status": previous.get("all_verified"),
        "all_verified": bool(manifest.get("all_verified") and source_baseline_ok and model_match),
        "failures": list(manifest.get("failures", [])) + ([] if source_baseline_ok else ["prior Unit III source checksum check was not true"]) + ([] if model_match else ["Unit II model artifact hashes differ from the preserved Unit III integrity baseline"]),
    }
    return report


def _demo(output_dir: Path) -> dict[str, Any]:
    physical = np.asarray([5, 4, 6], dtype=np.int64)
    quarantined = np.asarray([0, 1, 0], dtype=np.int64)
    received = np.asarray([10, 10, 10], dtype=np.int64)
    expiry = np.asarray([20, 30, 40], dtype=np.int64)
    args = (physical, quarantined, received, expiry, 15, 8)
    python_sale = fefo_allocation_python(*args)
    numba_sale = fefo_allocation_numba(*args)
    temp_draws = np.asarray([0.1, 0.4, 0.8, 0.9], dtype=np.float64)
    other_draws = np.asarray([0.5, 0.05, 0.02, 0.9], dtype=np.float64)
    python_spoil = spoilage_counts_python(temp_draws, other_draws, 0.2, 0.1)
    numba_spoil = spoilage_counts_numba(temp_draws, other_draws, 0.2, 0.1)
    result = {
        "fefo_python": [python_sale[0].tolist(), python_sale[1], python_sale[2]],
        "fefo_numba": [numba_sale[0].tolist(), numba_sale[1], numba_sale[2]],
        "fefo_equal": bool(np.array_equal(python_sale[0], numba_sale[0]) and python_sale[1:] == numba_sale[1:]),
        "spoilage_python": list(python_spoil), "spoilage_numba": list(numba_spoil),
        "spoilage_equal": python_spoil == numba_spoil,
    }
    _write_json(output_dir / "unit4_numeric_demo.json", result)
    if not result["fefo_equal"] or not result["spoilage_equal"]:
        raise AssertionError("reference and Numba transition demos differ")
    return result


def _storage_stage(bundle: dict[str, Any], root: Path, development: bool) -> dict[str, Any]:
    paths = _paths(root, development)
    paths["reports"].mkdir(parents=True, exist_ok=True)
    paths["storage"].mkdir(parents=True, exist_ok=True)
    _save_bundle(bundle, root, development)
    lot_records = lots_to_structured(bundle["lots"])
    structured = structured_array_evidence(lot_records)
    _write_json(paths["reports"] / "structured_array_evidence.json", structured)
    memmap = write_and_validate_memmap(
        lot_records, paths["storage"] / "memmap",
        schema_version=str(bundle["config"]["storage"]["schema_version"]),
    )
    try:
        mode = "development" if development else "final"
        h5_path = paths["storage"] / "grocery_simulation.h5"
        hdf5 = write_hdf5(bundle, h5_path, bundle["config"])
    except Exception as exc:
        hdf5 = {"status": "blocked", "reason": f"{type(exc).__name__}: {exc}", "attempted": True}
    storage_report = benchmark_storage(
        bundle["daily"], paths["storage"] / "benchmarks",
        repeats=int(bundle["config"]["simulation"]["benchmark_repeats"]),
    )
    result = {
        "structured_array": structured,
        "memmap": memmap,
        "hdf5": hdf5,
        "benchmarks": storage_report,
        "storage_complete": hdf5.get("status") == "written_and_verified" and all(r.get("integrity_ok") for r in storage_report["results"] if r.get("status") == "ok"),
    }
    _write_json(paths["reports"] / "storage_validation.json", result)
    return result


def _save_simulation(bundle: dict[str, Any], root: Path, development: bool) -> dict[str, Any]:
    paths = _paths(root, development)
    paths["reports"].mkdir(parents=True, exist_ok=True)
    table_paths = _save_bundle(bundle, root, development)
    bundle["summaries"].to_csv(paths["reports"] / "run_summaries.csv", index=False)
    integrity = verify_prior_integrity(root)
    _write_json(paths["reports"] / "integrity_verification.json", integrity)
    result = {
        "status": "completed", "runs": len(bundle["summaries"]),
        "successful_policy_simulations": int(len(bundle["summaries"])),
        "paired_conditions": int(len(bundle["scenario_names"]) * len(bundle["seeds"])),
        "days": bundle["days"], "scenario_names": bundle["scenario_names"], "seeds": bundle["seeds"],
        "table_paths": table_paths, "integrity": integrity,
    }
    _write_json(paths["reports"] / "simulation_stage.json", result)
    return result


def _compare_stage(bundle: dict[str, Any], root: Path, development: bool) -> dict[str, Any]:
    paths = _paths(root, development)
    comparison = compare_policies(bundle)
    saved = save_comparison(comparison, paths["reports"] / "comparison")
    return {"paired_rows": len(comparison["paired_by_seed"]), "files": saved, "comparison": comparison}


def _benchmark_stage(bundle: dict[str, Any], root: Path, development: bool) -> dict[str, Any]:
    paths = _paths(root, development)
    result = run_simulation_benchmark(bundle["config"], paths["reports"] / "simulation_kernel_benchmark.json")
    return result


def _visual_stage(bundle: dict[str, Any], comparison: dict[str, pd.DataFrame], storage: dict[str, Any] | None, benchmark: dict[str, Any] | None, root: Path, development: bool) -> list[str]:
    paths = _paths(root, development)
    figures = create_unit4_figures(bundle, comparison, (storage or {}).get("benchmarks"), benchmark, paths["figures"])
    _write_json(paths["reports"] / "figure_manifest.json", {"count": len(figures), "figures": figures, "scope": "synthetic simulation and controlled numeric benchmark"})
    return figures


def run_stage(
    project_root: Path,
    stage: str,
    *,
    development: bool = False,
    scenarios: list[str] | None = None,
    seeds: list[int] | None = None,
    days: int | None = None,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    paths = _paths(root, development)
    paths["reports"].mkdir(parents=True, exist_ok=True)
    if stage not in {"storage", "simulate", "compare", "benchmark", "demo", "all"}:
        raise ValueError(f"unknown Unit IV stage: {stage}")

    if stage in {"simulate", "all"}:
        integrity_before = verify_prior_integrity(root)
        if not integrity_before["all_verified"]:
            raise RuntimeError(f"Prior dataset/model integrity check failed before simulation: {integrity_before['failures']}")
        bundle = run_paired_experiment(root, development=development, scenarios=scenarios, seeds=seeds, days=days)
        simulation_result = _save_simulation(bundle, root, development)
        simulation_result["integrity_before"] = integrity_before
        if stage == "simulate":
            return simulation_result
    else:
        try:
            bundle = _load_bundle(root, development)
        except FileNotFoundError:
            if stage not in {"storage", "demo"}:
                raise
            # The storage-first and demo-first CLI commands create only a one-day
            # development fixture, separate from the final evaluation outputs.
            bundle = run_paired_experiment(root, development=True, scenarios=["normal"], seeds=[42], days=1)
            _save_simulation(bundle, root, True)
            development = True
            paths = _paths(root, True)

    if stage == "compare":
        comparison_result = _compare_stage(bundle, root, development)
        return {"paired_rows": comparison_result["paired_rows"], "files": comparison_result["files"]}
    if stage == "storage":
        return _storage_stage(bundle, root, development)
    if stage == "demo":
        result = _demo(paths["reports"])
        lot_records = lots_to_structured(bundle["lots"])
        result["structured_array"] = structured_array_evidence(lot_records)
        result["memmap"] = write_and_validate_memmap(
            lot_records, paths["storage"] / "memmap",
            schema_version=str(bundle["config"]["storage"]["schema_version"]),
        )
        _write_json(paths["reports"] / "unit4_numeric_demo.json", result)
        return result
    if stage == "benchmark":
        storage = None
        storage_report_path = paths["reports"] / "storage_validation.json"
        if storage_report_path.is_file():
            storage = json.loads(storage_report_path.read_text(encoding="utf-8"))
        return _benchmark_stage(bundle, root, development)

    comparison = compare_policies(bundle)
    saved_comparison = save_comparison(comparison, paths["reports"] / "comparison")
    storage = _storage_stage(bundle, root, development)
    simulation_benchmark = _benchmark_stage(bundle, root, development)
    figures = _visual_stage(bundle, comparison, storage, simulation_benchmark, root, development)
    integrity_after = verify_prior_integrity(root)
    _write_json(paths["reports"] / "integrity_verification.json", integrity_after)
    run_summary = {
        "status": "complete_with_storage_blocker" if storage["hdf5"].get("status") == "blocked" else "complete",
        "simulation_runs": int(len(bundle["summaries"])),
        "scenario_count": len(bundle["scenario_names"]), "seed_count": len(bundle["seeds"]),
        "days": bundle["days"], "date_start": bundle["start_date"],
        "store_ids": bundle["config"]["simulation"]["store_ids"], "sku_ids": bundle["config"]["simulation"]["sku_ids"],
        "paired_comparison_rows": len(comparison["paired_by_seed"]),
        "figure_count": len(figures), "comparison_files": saved_comparison,
        "storage_status": storage["hdf5"],
        "simulation_benchmark_agreement": simulation_benchmark["numerical_agreement"],
        "integrity_after": integrity_after,
    }
    _write_json(paths["reports"] / "unit4_execution_summary.json", run_summary)
    return {**run_summary, "summaries": bundle["summaries"], "comparison": comparison["paired_by_seed"], "storage": storage, "benchmark": simulation_benchmark, "figures": figures}
