"""Trusted local model persistence and reload checks."""
from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import patsy
import scipy
import sklearn
import statsmodels
import statsmodels.api as sm

from .design_matrix import rebuild_patsy_design


def library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "patsy": patsy.__version__,
        "scipy": scipy.__version__,
        "statsmodels": statsmodels.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


def save_sklearn_model(model, *, artifact_path: str | Path, metadata: dict[str, Any], verification_frame: pd.DataFrame) -> dict[str, Any]:
    path = Path(artifact_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = np.asarray(model.predict(verification_frame), dtype=float)
    joblib.dump(model, path, compress=3)
    reloaded = joblib.load(path)
    observed = np.asarray(reloaded.predict(verification_frame), dtype=float)
    maximum_difference = float(np.max(np.abs(expected - observed))) if len(expected) else 0.0
    if not np.allclose(expected, observed, rtol=1e-10, atol=1e-10):
        raise RuntimeError(f"Reloaded sklearn model predictions differ by {maximum_difference}")
    record = {
        **metadata,
        "artifact": str(path),
        "format": "joblib; load only trusted local artifacts",
        "verified_reloaded_predictions": int(len(expected)),
        "max_absolute_reload_difference": maximum_difference,
        "libraries": library_versions(),
    }
    path.with_suffix(".metadata.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return record


def save_statsmodels_model(
    result, spec, *, artifact_dir: str | Path, metadata: dict[str, Any],
    training_reference: pd.DataFrame, verification_frame: pd.DataFrame,
    numeric_columns, categorical_columns,
) -> dict[str, Any]:
    path = Path(artifact_dir)
    path.mkdir(parents=True, exist_ok=True)
    model_path = path / "statsmodels_result.pickle"
    reference_path = path / "patsy_training_reference.parquet"
    schema_path = path / "patsy_design_schema.json"
    result.save(str(model_path), remove_data=False)
    training_reference.to_parquet(reference_path, index=False)
    schema = {
        **spec.to_dict(),
        "numeric_columns": list(numeric_columns),
        "categorical_columns": list(categorical_columns),
    }
    schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    loaded_result = sm.load(str(model_path))
    rebuilt_spec = rebuild_patsy_design(spec.formula, pd.read_parquet(reference_path), schema)
    original_design = spec.transform(verification_frame)
    rebuilt_design = rebuilt_spec.transform(verification_frame)
    if list(rebuilt_design.columns) != list(original_design.columns):
        raise RuntimeError("Reloaded Patsy design matrix columns changed")
    expected = np.asarray(result.predict(original_design), dtype=float)
    observed = np.asarray(loaded_result.predict(rebuilt_design), dtype=float)
    maximum_difference = float(np.max(np.abs(expected - observed))) if len(expected) else 0.0
    if not np.allclose(expected, observed, rtol=1e-9, atol=1e-9):
        raise RuntimeError(f"Reloaded statsmodels model predictions differ by {maximum_difference}")
    record = {
        **metadata,
        "artifact": str(model_path),
        "patsy_training_reference": str(reference_path),
        "patsy_design_schema": str(schema_path),
        "design_reconstructed_from_training_reference": True,
        "verified_reloaded_predictions": int(len(expected)),
        "max_absolute_reload_difference": maximum_difference,
        "libraries": library_versions(),
    }
    (path / "model_metadata.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return record


def write_registry(records: list[dict[str, Any]], path: str | Path) -> dict[str, Any]:
    registry = {"schema_version": 1, "models": records, "libraries": library_versions()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(registry, indent=2, default=str), encoding="utf-8")
    return registry
