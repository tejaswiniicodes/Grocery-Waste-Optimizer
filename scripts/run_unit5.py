"""Execute bounded Unit V Spark, neural training, evaluation, and packaging."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _run_package() -> dict[str, object]:
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    built = subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--outdir", str(dist)],
        cwd=ROOT, text=True, capture_output=True,
    )
    if built.returncode:
        raise RuntimeError(f"Wheel build failed:\n{built.stdout}\n{built.stderr}")
    wheels = sorted(dist.glob("grocery_waste_optimizer-*.whl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not wheels:
        raise RuntimeError("Build completed but no grocery_waste_optimizer wheel was found")
    wheel = wheels[0]
    with zipfile.ZipFile(wheel) as archive:
        entries = set(archive.namelist())
    required = {"grocery_audit/__init__.py", "grocery_audit/audit.py"}
    missing = sorted(required - entries)
    if missing:
        raise RuntimeError(f"Wheel is missing the required grocery_audit package files: {missing}")

    # Install only the local pure-Python wheel into a temporary target. Existing
    # pandas is reused; no heavy dependencies are reinstalled for this check.
    with tempfile.TemporaryDirectory(prefix="unit5_wheel_verify_") as temp_name:
        temp = Path(temp_name)
        target = temp / "site"
        install = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(target), str(wheel)],
            cwd=temp, text=True, capture_output=True,
        )
        if install.returncode:
            raise RuntimeError(f"Temporary wheel install failed:\n{install.stdout}\n{install.stderr}")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(target)
        verification = subprocess.run(
            [sys.executable, "-c", (
                "import json, grocery_audit, pandas as pd; "
                "bad=grocery_audit.detect_invalid_quantities(pd.DataFrame({'qty':[2,0,-1]}), ['qty']); "
                "assert len(bad)==2; "
                "print(json.dumps({'version':grocery_audit.__version__,'module':grocery_audit.__file__,'audit_rows':len(bad)}))"
            )],
            cwd=temp, env=env, text=True, capture_output=True,
        )
        if verification.returncode:
            raise RuntimeError(f"Temporary wheel import/audit failed:\n{verification.stdout}\n{verification.stderr}")
        result = json.loads(verification.stdout.strip().splitlines()[-1])
    return {
        "status": "verified", "build_command": "python -m build --wheel",
        "build_return_code": built.returncode, "wheel_filename": wheel.name,
        "wheel_size_bytes": wheel.stat().st_size, "grocery_audit_in_wheel": not missing,
        "required_package_files": sorted(required), "missing_package_files": missing,
        "temporary_install_without_dependencies": True, "import_and_audit_check": result,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["spark", "train", "evaluate", "package", "all"], default="all")
    args = parser.parse_args()
    report_dir = ROOT / "reports" / "unit5"
    report_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, object] = {}
    failures: dict[str, str] = {}

    if args.stage in {"spark", "all"}:
        try:
            from grocery_optimizer.distributed.spark_etl import run_spark_etl
            results["spark"] = run_spark_etl(ROOT)
        except Exception as exc:  # preserve independent train/package work if Java/Spark is blocked
            failures["spark"] = f"{type(exc).__name__}: {exc}"

    partitions = None
    if args.stage in {"train", "all"}:
        try:
            from grocery_optimizer.deep_learning.dataset import build_joint_daily_dataset
            partitions = build_joint_daily_dataset(ROOT)
            results["dataset"] = partitions.audit
            # Import torch only after the lightweight dataset build. If a
            # machine policy blocks its native DLL, keep the actual split
            # counts and target definitions in the blocker report.
            from grocery_optimizer.deep_learning.training import train_multitask
            results["training"] = train_multitask(partitions, ROOT)
        except Exception as exc:
            failures["train"] = f"{type(exc).__name__}: {exc}"
            blocked_by_application_control = "Application Control policy has blocked" in str(exc)
            neural_report = {
                "status": "blocked" if blocked_by_application_control else "failed",
                "reason": failures["train"],
                "blocker": "Windows Application Control prevented loading the installed PyTorch native DLL"
                if blocked_by_application_control else None,
                "dataset": {
                    "rows": partitions.audit.get("rows") if partitions else None,
                    "partition_rows": partitions.audit.get("partition_rows") if partitions else None,
                    "target_definitions": partitions.audit.get("target_definitions") if partitions else None,
                },
                "metrics": None,
                "model_artifacts_saved": [],
                "note": "No training or prediction metrics are claimed because the model could not run."
                if blocked_by_application_control else "Training did not complete; inspect the execution summary for the failure.",
            }
            (report_dir / "neural_metrics.json").write_text(
                json.dumps(neural_report, indent=2, default=str) + "\n", encoding="utf-8"
            )

    if args.stage == "evaluate" or (args.stage == "all" and "training" in results):
        try:
            from grocery_optimizer.deep_learning.dataset import build_joint_daily_dataset
            from grocery_optimizer.deep_learning.evaluation import evaluate_saved_model
            if partitions is None:
                partitions = build_joint_daily_dataset(ROOT)
            results["evaluation"] = evaluate_saved_model(ROOT, partitions)
        except Exception as exc:
            failures["evaluate"] = f"{type(exc).__name__}: {exc}"

    if args.stage in {"package", "all"}:
        try:
            package_result = _run_package()
            results["package"] = package_result
            (report_dir / "packaging_verification.json").write_text(
                json.dumps(package_result, indent=2, default=str) + "\n", encoding="utf-8"
            )
        except Exception as exc:
            failures["package"] = f"{type(exc).__name__}: {exc}"
            (report_dir / "packaging_verification.json").write_text(
                json.dumps({"status": "failed", "reason": failures["package"]}, indent=2) + "\n",
                encoding="utf-8",
            )

    status = "complete" if not failures else "partial"
    summary = {
        "status": status, "stage": args.stage,
        "completed_stages": sorted(results), "failures": failures, "results": results,
    }
    (report_dir / "unit5_execution_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "completed_stages": sorted(results), "failures": failures}, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
