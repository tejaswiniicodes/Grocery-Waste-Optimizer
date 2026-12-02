from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from conftest import PROJECT_ROOT
from grocery_optimizer.modelling.design_matrix import fit_patsy_design
from grocery_optimizer.modelling.persistence import save_sklearn_model, save_statsmodels_model
from grocery_optimizer.modelling.sklearn_models import make_ridge_pipeline
from grocery_optimizer.modelling.statistical_models import fit_ols


def test_sklearn_pipeline_persists_and_reloads_matching_predictions(tmp_path):
    frame = pd.DataFrame({"x": np.arange(30, dtype=float), "category": ["A", "B"] * 15, "target": np.arange(30, dtype=float) * 0.2})
    model = make_ridge_pipeline(["x"], ["category"], alpha=1.0)
    model.fit(frame, frame.target)
    record = save_sklearn_model(
        model, artifact_path=tmp_path / "ridge.joblib",
        metadata={"model_id": "ridge", "target_definition": "fixture"},
        verification_frame=frame.head(10),
    )
    assert record["verified_reloaded_predictions"] == 10
    assert record["max_absolute_reload_difference"] == 0.0


def test_statsmodels_model_and_patsy_schema_reconstruct_after_reload(tmp_path):
    frame = pd.DataFrame({
        "target": np.arange(40, dtype=float) + np.tile([0.0, 1.0], 20),
        "x": np.linspace(0, 2, 40),
        "category": np.where(np.arange(40) % 2, "B", "A"),
    })
    result, spec = fit_ols(frame, "target ~ x + C(category)", numeric_columns=["x"], categorical_columns=["category"])
    record = save_statsmodels_model(
        result, spec, artifact_dir=tmp_path / "ols", metadata={"model_id": "ols"},
        training_reference=frame, verification_frame=frame.head(8),
        numeric_columns=["x"], categorical_columns=["category"],
    )
    assert record["design_reconstructed_from_training_reference"] is True
    assert record["verified_reloaded_predictions"] == 8
    assert record["max_absolute_reload_difference"] < 1e-12


def test_phase1_phase2_and_eval_checksums_are_recorded_as_preserved():
    integrity = json.loads((PROJECT_ROOT / "reports/unit2/dataset_integrity.json").read_text(encoding="utf-8"))
    assert integrity["unit1_source_checksums_match_before_after_prepare"] is True
    assert integrity["freshretailnet_eval_sample_checksum_before_after_evaluate"] is True
    manifests = json.loads((PROJECT_ROOT / "reports/unit2/phase1_phase2_manifest_verification.json").read_text(encoding="utf-8"))
    assert manifests["all_verified"] is True
    assert manifests["verified_rows"]["reports/dataset_manifest.csv"] == 9
    assert manifests["verified_rows"]["reports/synthetic_dataset_manifest.csv"] == 16
