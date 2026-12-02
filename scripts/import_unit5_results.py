"""Validate and import a genuine Unit V Google Colab results ZIP."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
from typing import Any
import zipfile


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SPLITS = {"train": 5580, "validation": 1080, "test": 1170}
REQUIRED_FILES = {
    "outputs/models/unit5/demand_spoilage_model.pt",
    "outputs/models/unit5/feature_preprocessor.joblib",
    "outputs/models/unit5/feature_names.json",
    "outputs/models/unit5/model_config.json",
    "reports/unit5/neural_metrics.json",
    "reports/unit5/training_history.csv",
    "reports/unit5/colab_environment.json",
    "reports/unit5/colab_training_result.json",
    "reports/unit5/colab_verification.json",
    "reports/unit5/colab_execution.log",
    "data/processed/unit5/test_predictions.parquet",
    "outputs/figures/unit5/training_validation_loss.png",
    "outputs/figures/unit5/actual_vs_predicted_demand.png",
    "outputs/figures/unit5/spoilage_confusion_matrix.png",
}


def _sha256_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_from_zip(archive: zipfile.ZipFile, name: str) -> dict[str, Any]:
    try:
        value = json.loads(archive.read(name).decode("utf-8"))
    except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Missing or invalid JSON file in results ZIP: {name}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {name}")
    return value


def _safe_member_name(name: str) -> str:
    if "\\" in name:
        raise ValueError(f"Backslash path is not permitted in results ZIP: {name!r}")
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or ".." in path.parts or "." in path.parts:
        raise ValueError(f"Unsafe path in results ZIP: {name!r}")
    return path.as_posix()


def validate_results(zip_path: Path, project_root: Path) -> tuple[dict[str, Any], dict[str, bytes], dict[str, Any]]:
    """Verify checksums, dataset identity, split sizes, metrics, and expected outputs."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"Results ZIP does not exist: {zip_path}")
    dataset_path = project_root / "data" / "processed" / "unit5" / "joint_daily_dataset.parquet"
    audit_path = project_root / "data" / "processed" / "unit5" / "joint_dataset_audit.json"
    if not dataset_path.is_file() or not audit_path.is_file():
        raise FileNotFoundError("The existing Unit V joint dataset and audit must be present in the project")
    local_dataset_hash = _sha256_file(dataset_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("rows") != 7830 or audit.get("partition_rows") != EXPECTED_SPLITS:
        raise ValueError("The existing local dataset audit has unexpected row or split counts")

    with zipfile.ZipFile(zip_path, "r") as archive:
        infos = archive.infolist()
        names = [_safe_member_name(info.filename) for info in infos if not info.is_dir()]
        if len(names) != len(set(names)):
            raise ValueError("Results ZIP contains duplicate member paths")
        if any(stat.S_ISLNK(info.external_attr >> 16) for info in infos):
            raise ValueError("Symbolic links are not permitted in the results ZIP")
        if "run_manifest.json" not in names:
            raise ValueError("Results ZIP is missing its root run_manifest.json")
        manifest = _json_from_zip(archive, "run_manifest.json")
        if manifest.get("schema_version") != 1 or manifest.get("status") != "complete":
            raise ValueError("Results manifest is not a completed supported Unit V run")
        if manifest.get("runtime") != "Google Colab CPU":
            raise ValueError("Results were not marked as a Google Colab CPU run")
        if manifest.get("dataset_sha256") != local_dataset_hash:
            raise ValueError("The Colab dataset checksum differs from the existing local joint dataset")
        if manifest.get("dataset_sha256") != audit.get("sha256", manifest.get("dataset_sha256")):
            raise ValueError("The Colab dataset checksum differs from the saved dataset audit")
        if manifest.get("dataset_rows") != 7830 or manifest.get("partition_rows") != EXPECTED_SPLITS:
            raise ValueError("Results manifest has unexpected dataset size or chronological splits")
        file_map = manifest.get("files")
        if not isinstance(file_map, dict):
            raise ValueError("Results manifest has no file checksum map")
        member_files = set(names) - {"run_manifest.json"}
        if member_files != set(file_map):
            raise ValueError("Results ZIP members do not match the manifest checksum map")
        missing = REQUIRED_FILES - member_files
        if missing:
            raise ValueError(f"Results ZIP is missing required artifacts: {sorted(missing)}")
        for name in member_files:
            if not (name.startswith("outputs/models/unit5/")
                    or name.startswith("reports/unit5/")
                    or name.startswith("outputs/figures/unit5/")
                    or name == "data/processed/unit5/test_predictions.parquet"):
                raise ValueError(f"Results ZIP includes a path outside Unit V output locations: {name}")
            details = file_map[name]
            data = archive.read(name)
            if len(data) != details.get("bytes") or _sha256_bytes(data) != details.get("sha256"):
                raise ValueError(f"Results artifact checksum/size mismatch: {name}")

        metrics = _json_from_zip(archive, "reports/unit5/neural_metrics.json")
        config = _json_from_zip(archive, "outputs/models/unit5/model_config.json")
        environment = _json_from_zip(archive, "reports/unit5/colab_environment.json")
        verification = _json_from_zip(archive, "reports/unit5/colab_verification.json")
        training = _json_from_zip(archive, "reports/unit5/colab_training_result.json")
        prediction_bytes = archive.read("data/processed/unit5/test_predictions.parquet")
        history_bytes = archive.read("reports/unit5/training_history.csv")
        result_bytes = {name: archive.read(name) for name in member_files}
        result_bytes["reports/unit5/colab_run_manifest.json"] = archive.read("run_manifest.json")

    if metrics.get("status") != "complete" or metrics.get("rows") != EXPECTED_SPLITS:
        raise ValueError("Neural metrics are not complete for the expected train/validation/test splits")
    demand_metrics = metrics.get("demand", {}).get("model_test", {})
    event_metrics = metrics.get("spoilage", {}).get("event_level_model_test", {})
    unit_metrics = metrics.get("spoilage", {}).get("per_unit_model_test", {})
    if any(demand_metrics.get(key) is None for key in ("mae", "rmse")):
        raise ValueError("Held-out demand MAE/RMSE are missing")
    if any(event_metrics.get(key) is None for key in ("precision", "recall", "f1", "average_precision")):
        raise ValueError("Held-out spoilage event metrics are incomplete")
    if (event_metrics.get("average_precision") is not None
            and "outputs/figures/unit5/spoilage_precision_recall.png" not in member_files):
        raise ValueError("A valid held-out average-precision score requires its precision-recall figure")
    if any(unit_metrics.get(key) is None for key in ("precision", "recall", "f1")):
        raise ValueError("Held-out per-unit spoilage metrics are incomplete")
    if "validation" not in metrics.get("spoilage", {}).get("threshold_selection", "").lower():
        raise ValueError("The evaluator did not record validation-based threshold selection")
    if config.get("hidden_sizes") != [64, 32] or config.get("preprocessing_fit_partition") != "train only":
        raise ValueError("Saved model configuration does not match the existing architecture/preprocessing contract")
    if config.get("target_definitions") != audit.get("target_definitions"):
        raise ValueError("Saved model target definitions differ from the local dataset audit")
    if environment.get("runtime") != "Google Colab CPU" or environment.get("device") != "cpu":
        raise ValueError("Environment evidence does not confirm CPU-only Colab execution")
    if verification.get("status") != "complete" or verification.get("model_reload") != "passed":
        raise ValueError("Model reload/inference verification did not pass")
    if verification.get("focused_neural_tests", {}).get("status") != "passed":
        raise ValueError("Focused neural model tests did not pass in Colab")
    if training.get("rows") != EXPECTED_SPLITS or training.get("epochs_completed", 99) > 8:
        raise ValueError("Training result has unexpected split rows or exceeds eight epochs")
    if not result_bytes["outputs/models/unit5/demand_spoilage_model.pt"]:
        raise ValueError("Saved model state dictionary is empty")

    try:
        import pandas as pd
        predictions = pd.read_parquet(io.BytesIO(prediction_bytes))
        history = pd.read_csv(io.BytesIO(history_bytes))
    except Exception as exc:
        raise ValueError(f"Could not read predictions or training history: {exc}") from exc
    if len(predictions) != EXPECTED_SPLITS["test"] or not predictions["split"].eq("test").all():
        raise ValueError("Prediction file does not contain exactly the held-out test rows")
    loss_columns = ["train_loss", "validation_loss"]
    if not set(loss_columns).issubset(history.columns) or not 1 <= len(history) <= 8:
        raise ValueError("Training history is missing or exceeds the configured epoch limit")
    if not pd.notna(history[loss_columns]).all().all():
        raise ValueError("Training history contains non-finite loss values")

    return manifest, result_bytes, {
        "demand_test": demand_metrics,
        "spoilage_event_test": event_metrics,
        "spoilage_per_unit_test": unit_metrics,
        "test_prediction_rows": int(len(predictions)),
        "epochs_recorded": int(len(history)),
        "dataset_sha256": local_dataset_hash,
    }


def _replace_once(text: str, old: str, new: str) -> str:
    if old in text:
        return text.replace(old, new, 1)
    if new in text:
        return text
    raise ValueError(f"Could not find an expected Unit V documentation passage: {old[:90]!r}")


def _update_documentation(root: Path, metrics: dict[str, Any], manifest: dict[str, Any]) -> None:
    demand = metrics["demand"]["model_test"]
    event = metrics["spoilage"]["event_level_model_test"]
    row_text = "5,580 train / 1,080 validation / 1,170 test"
    results = (
        f"Verified Colab CPU training used {row_text} rows from the checksum-matched existing dataset. "
        f"Held-out test demand MAE={demand['mae']:.4f}, RMSE={demand['rmse']:.4f}; "
        f"spoilage-event precision={event['precision']:.4f}, recall={event['recall']:.4f}, F1={event['f1']:.4f}. "
        "The Windows Application Control block remains the local-runtime limitation; the genuine cloud artifacts and full metrics are in `reports/unit5/neural_metrics.json` and `reports/unit5/colab_verification.json`."
    )

    impl_path = root / "docs" / "UNIT5_IMPLEMENTATION.md"
    impl = impl_path.read_text(encoding="utf-8")
    status_start = "The Spark ETL, RDD/DataFrame comparison, Catalyst plan capture, audit package, and wheel verification executed successfully."
    status_end = "\n\n## Spark ETL, RDD, and Catalyst"
    start = impl.find(status_start)
    end = impl.find(status_end, start)
    if start >= 0 and end >= 0:
        impl = impl[:start] + "Spark, RDD/DataFrame agreement, Catalyst plans, the audit wheel, Colab CPU training, held-out evaluation, model reload, and focused neural tests are verified. " + results + impl[end:]
    elif results not in impl:
        raise ValueError("Could not update the Unit V implementation status section")
    old_model_claim = "The intended model artifacts are `outputs/models/unit5/demand_spoilage_model.pt`, `feature_preprocessor.joblib`, `feature_names.json`, and `model_config.json`; training did not reach persistence because Torch could not import. No metrics or model files are claimed. In particular, the synthetic spoilage score is not a validated food-safety probability."
    new_model_claim = "The model artifacts were persisted and verified by the Colab CPU run: `outputs/models/unit5/demand_spoilage_model.pt`, `feature_preprocessor.joblib`, `feature_names.json`, and `model_config.json`. " + results + " The original Windows import failure is preserved in `reports/unit5/windows_torch_blocker.json`. Synthetic spoilage scores are not validated food-safety probabilities."
    impl = _replace_once(impl, old_model_claim, new_model_claim)
    impl_path.write_text(impl, encoding="utf-8")

    readme_path = root / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    readme = _replace_once(
        readme,
        "The actual Unit V Spark and package evidence is in `reports/unit5/`; Windows Application Control currently blocks the installed PyTorch DLL, so its training metrics are not claimed.",
        "The actual Unit V Spark, package and Colab CPU training evidence is in `reports/unit5/`. The original Windows Application Control block remains documented as a local-runtime limitation; verified cloud metrics and model artifacts are recorded separately.",
    )
    readme = _replace_once(
        readme,
        "On this Windows machine, Application Control blocks `torch_python.dll`; training metrics and saved model weights therefore remain unavailable and are explicitly marked blocked in `reports/unit5/neural_metrics.json`.",
        "The original Windows all-stage run remains blocked at Torch import (`WinError 4551`). A separate Colab CPU run trained and evaluated the unchanged model on the verified existing splits; its genuine metrics and weights are recorded in `reports/unit5/neural_metrics.json` and `outputs/models/unit5/`. The Windows limitation remains in `reports/unit5/windows_torch_blocker.json`.",
    )
    readme_path.write_text(readme, encoding="utf-8")

    mapping_path = root / "docs" / "SYLLABUS_MAPPING.md"
    mapping = mapping_path.read_text(encoding="utf-8")
    mapping = _replace_once(
        mapping,
        "The PyTorch source is implemented, but runtime training is blocked by Windows Application Control in this environment.",
        "The original Windows PyTorch import remains blocked by Application Control; the unchanged Unit V model was trained and evaluated in Colab CPU, with verified metrics and artifacts recorded under `reports/unit5/` and `outputs/models/unit5/`.",
    )
    mapping = _replace_once(
        mapping,
        "but training and predictive metrics are blocked because Windows Application Control prevents loading the installed native DLL.",
        "and training/evaluation completed in Colab CPU with held-out metrics; the original Windows Application Control failure remains documented as a local-runtime limitation.",
    )
    mapping_path.write_text(mapping, encoding="utf-8")

    evidence_path = root / "reports" / "unit5" / "syllabus_evidence.md"
    evidence = evidence_path.read_text(encoding="utf-8")
    evidence = _replace_once(
        evidence,
        "Implemented in source. Runtime shape/probability assertions cannot execute because the native Torch DLL is blocked by Windows Application Control.",
        "Executed in Colab CPU; output-range and saved-state reload assertions passed. Local Windows Torch import remains blocked by Application Control.",
    )
    evidence = _replace_once(
        evidence,
        "Implemented but not executed. Import failed with `WinError 4551`; no model artifacts or training history are claimed.",
        "Executed in Colab CPU with the unchanged 8-epoch maximum and training-only preprocessing/imbalance handling; genuine model weights and history are imported. Original local Windows failure is retained separately.",
    )
    evidence = _replace_once(
        evidence,
        "Evaluation code is implemented but unavailable until a model can train. Neural metrics and figures are not fabricated.",
        "Executed in Colab CPU; validation-selected thresholds, held-out test metrics, test predictions, and essential figures are imported from the verified run.",
    )
    evidence = _replace_once(
        evidence,
        "Full 92-test suite: 90 passed, 2 Torch runtime tests skipped due to the documented App Control block, 0 failed. Spark RDD test passed; compileall and pip check passed.",
        "Full local 92-test suite: 90 passed, 2 Torch runtime tests skipped due to the documented Windows App Control block, 0 failed. Two focused neural tests then passed in Colab; Spark integration, compileall, and pip check passed locally.",
    )
    evidence_path.write_text(evidence, encoding="utf-8")


def import_results(zip_path: Path, project_root: Path, validate_only: bool = False) -> dict[str, Any]:
    manifest, files, check_summary = validate_results(zip_path, project_root)
    if validate_only:
        return {"status": "validated_only", "files": len(files) - 1, **check_summary}

    report_dir = project_root / "reports" / "unit5"
    previous_metrics = report_dir / "neural_metrics.json"
    blocker_copy = report_dir / "windows_torch_blocker.json"
    if previous_metrics.is_file() and not blocker_copy.exists():
        try:
            previous = json.loads(previous_metrics.read_text(encoding="utf-8"))
            if previous.get("status") == "blocked":
                shutil.copy2(previous_metrics, blocker_copy)
        except json.JSONDecodeError:
            pass

    copied: list[str] = []
    for relative, data in files.items():
        target = project_root / Path(*PurePosixPath(relative).parts)
        if not target.resolve().is_relative_to(project_root.resolve()):
            raise ValueError(f"Refusing to write outside the project: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix=target.name + ".", suffix=".importing", dir=target.parent, delete=False) as stream:
            temp_path = Path(stream.name)
            stream.write(data)
        temp_path.replace(target)
        copied.append(relative)

    metrics = json.loads((project_root / "reports/unit5/neural_metrics.json").read_text(encoding="utf-8"))
    _update_documentation(project_root, metrics, manifest)

    summary_path = report_dir / "unit5_execution_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {"status": "partial", "completed_stages": [], "failures": {}}
    summary["original_windows_train_failure"] = summary.get("failures", {}).get("train")
    summary["colab_training"] = {
        "status": "complete", "runtime": manifest["runtime"],
        "metrics": "reports/unit5/neural_metrics.json",
        "verification": "reports/unit5/colab_verification.json",
        "dataset_sha256": manifest["dataset_sha256"],
    }
    summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")

    import_report = {
        "status": "imported_and_verified", "imported_at": datetime.now(timezone.utc).isoformat(),
        "source_zip": zip_path.name, "dataset_sha256": manifest["dataset_sha256"],
        "files_imported": sorted(copied), "validation": check_summary,
        "documentation_updated": [
            "README.md", "docs/UNIT5_IMPLEMENTATION.md", "docs/SYLLABUS_MAPPING.md",
            "reports/unit5/syllabus_evidence.md",
        ],
        "windows_blocker_preserved": blocker_copy.is_file(),
    }
    (report_dir / "colab_import_verification.json").write_text(json.dumps(import_report, indent=2) + "\n", encoding="utf-8")
    return import_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_zip", type=Path, help="Downloaded unit5_results.zip from the Colab notebook")
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--validate-only", action="store_true", help="Verify the ZIP without importing or editing files")
    args = parser.parse_args()
    try:
        result = import_results(args.results_zip.resolve(), args.project_root.resolve(), args.validate_only)
    except Exception as exc:
        parser.exit(2, f"Import rejected: {type(exc).__name__}: {exc}\n")
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
