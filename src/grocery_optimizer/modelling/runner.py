"""Stage runner for the reproducible Unit II workflow."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data_preparation import (
    ALLOWED_MARKDOWNS, LOT_CATEGORICAL, LOT_NUMERIC, REAL_CATEGORICAL,
    REAL_NUMERIC, SYNTHETIC_CATEGORICAL, SYNTHETIC_NUMERIC,
    prepare_training_data,
)
from .design_matrix import LOT_FORMULA, REAL_FORMULA, SYNTHETIC_FORMULA
MODEL_VERSION = "unit2-v1.0"


def _paths(root: Path) -> dict[str, Path]:
    return {
        "training": root / "data/processed/unit2/training_data",
        "predictions": root / "data/processed/unit2/predictions",
        "reports": root / "reports/unit2",
        "models": root / "outputs/models/unit2",
        "figures": root / "outputs/figures/unit2",
    }


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def _read_training(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data = _paths(root)["training"]
    synthetic = pd.read_parquet(data / "synthetic_hourly_open.parquet")
    real = pd.read_parquet(data / "real_freshretailnet_train.parquet")
    lot = pd.read_parquet(data / "lot_allocated_sales.parquet")
    synthetic["remaining_hours_model"] = pd.to_numeric(synthetic.remaining_hours_min, errors="coerce")
    return synthetic, real, lot


def _model_records(records: list[dict[str, Any]], filename: str) -> dict[str, dict[str, Any]]:
    return {record["model_id"]: record for record in records if record["model_id"].startswith(filename)}


def _predict_record(record: dict[str, Any], frame: pd.DataFrame, cache: dict[str, Any]) -> np.ndarray:
    model_id = record["model_id"]
    if model_id not in cache:
        if record["kind"] == "sklearn":
            import joblib
            cache[model_id] = joblib.load(record["artifact"])
        elif record["kind"] == "statsmodels_patsy":
            import statsmodels.api as sm
            result = sm.load(record["artifact"])
            schema = json.loads(Path(record["patsy_design_schema"]).read_text(encoding="utf-8"))
            training_reference = pd.read_parquet(record["patsy_training_reference"])
            from .design_matrix import rebuild_patsy_design
            spec = rebuild_patsy_design(record["formula"], training_reference, schema)
            cache[model_id] = (result, spec)
        else:
            raise ValueError(f"Unknown model artifact kind: {record['kind']}")
    model = cache[model_id]
    if record["kind"] == "statsmodels_patsy":
        result, spec = model
        return np.asarray(result.predict(spec.transform(frame)), dtype=float)
    return np.asarray(model.predict(frame), dtype=float)


def _training_reference(frame: pd.DataFrame, target: str, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    columns = list(dict.fromkeys([target] + numeric + categorical))
    return frame[columns].copy()


def _save_stat_model(
    result, spec, *, model_id: str, track: str, target: str, formula: str,
    train: pd.DataFrame, validation: pd.DataFrame, numeric: list[str], categorical: list[str],
    root: Path, validation_metrics: dict[str, Any], horizon: str, limitations: list[str],
) -> dict[str, Any]:
    from .persistence import save_statsmodels_model
    directory = _paths(root)["models"] / track / model_id
    target_column = formula.split("~", 1)[0].strip()
    reference = _training_reference(train, target_column, numeric, categorical)
    date_column = "decision_ts" if "decision_ts" in train else "dt"
    metadata = {
        "model_id": model_id,
        "model_version": MODEL_VERSION,
        "track": track,
        "model_type": "statsmodels Poisson GLM" if model_id.endswith("poisson_glm") else "statsmodels OLS",
        "training_dataset": "data/processed/unit2/training_data",
        "training_date_range": [str(pd.to_datetime(train[date_column]).min()), str(pd.to_datetime(train[date_column]).max())],
        "feature_schema": {"numeric": numeric, "categorical": categorical},
        "target_definition": target,
        "prediction_horizon": horizon,
        "preprocessing": "training median imputation and training-mode replacement for unseen categorical values; Patsy design reconstructed from saved train reference",
        "formula": formula,
        "validation_metrics": validation_metrics,
        "known_limitations": limitations,
    }
    record = save_statsmodels_model(
        result, spec, artifact_dir=directory, metadata=metadata,
        training_reference=reference, verification_frame=validation.head(250),
        numeric_columns=numeric, categorical_columns=categorical,
    )
    record.update({"model_id": model_id, "kind": "statsmodels_patsy", "track": track, "formula": formula})
    return record


def _save_sklearn_model(
    model, *, model_id: str, track: str, target: str, train: pd.DataFrame,
    validation: pd.DataFrame, numeric: list[str], categorical: list[str],
    root: Path, validation_metrics: dict[str, Any], model_type: str,
    horizon: str, limitations: list[str],
) -> dict[str, Any]:
    from .persistence import save_sklearn_model
    artifact = _paths(root)["models"] / track / f"{model_id}.joblib"
    date_column = "decision_ts" if "decision_ts" in train else "dt"
    metadata = {
        "model_id": model_id,
        "model_version": MODEL_VERSION,
        "track": track,
        "model_type": model_type,
        "training_dataset": "data/processed/unit2/training_data",
        "training_date_range": [str(pd.to_datetime(train[date_column]).min()), str(pd.to_datetime(train[date_column]).max())],
        "feature_schema": {"numeric": numeric, "categorical": categorical},
        "target_definition": target,
        "prediction_horizon": horizon,
        "preprocessing": "scikit-learn Pipeline and ColumnTransformer fitted only on training rows; median/mode imputation; StandardScaler and sparse OneHotEncoder(handle_unknown='ignore') for Ridge, train-fitted ordinal codes with native categorical splits for HistGradientBoosting",
        "formula": None,
        "validation_metrics": validation_metrics,
        "known_limitations": limitations,
    }
    record = save_sklearn_model(model, artifact_path=artifact, metadata=metadata, verification_frame=validation.head(250))
    record.update({"model_id": model_id, "kind": "sklearn", "track": track})
    return record


def _metrics_for(track: str, split: str, model_id: str, target, prediction, *, count: bool) -> dict[str, Any]:
    from .evaluation import comparison_row
    return comparison_row(track, split, model_id, target, prediction, count_target=count)


def train_models(project_root: str | Path) -> dict[str, Any]:
    from .evaluation import comparison_row
    from .forecasting import predict_candidate_demands
    from .persistence import write_registry
    from .reporting import write_model_figures
    from .sklearn_models import make_hist_gradient_pipeline, make_ridge_pipeline, tune_ridge_chronologically
    from .statistical_models import (
        coefficient_table, fit_ols, fit_poisson_glm, ols_diagnostics,
        poisson_diagnostics, predict_statsmodels, write_ols_text,
    )
    root = Path(project_root).resolve()
    paths = _paths(root)
    for key in ("reports", "models", "predictions", "figures"):
        paths[key].mkdir(parents=True, exist_ok=True)
    synthetic, real, lot = _read_training(root)
    syn_train = synthetic.loc[synthetic.split.eq("train")].reset_index(drop=True)
    syn_validation = synthetic.loc[synthetic.split.eq("validation")].reset_index(drop=True)
    real_train = real.loc[real.split.eq("train") & real.is_fully_available].reset_index(drop=True)
    real_validation = real.loc[real.split.eq("validation") & real.is_fully_available].reset_index(drop=True)
    lot_train = lot.loc[lot.split.eq("train")].reset_index(drop=True)
    lot_validation = lot.loc[lot.split.eq("validation")].reset_index(drop=True)
    if min(len(syn_train), len(syn_validation), len(real_train), len(real_validation), len(lot_train), len(lot_validation)) == 0:
        raise ValueError("At least one model partition is empty")

    version_records: list[dict[str, Any]] = []
    comparison: list[dict[str, Any]] = []
    validation_predictions: dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {}
    diagnostics: dict[str, Any] = {}
    design_report: dict[str, Any] = {}

    # Primary synthetic hourly demand: integer latent demand, open selling hours only.
    y_syn_val = syn_validation.demand_target.to_numpy(dtype=float)
    syn_glm, syn_glm_spec = fit_poisson_glm(
        syn_train, SYNTHETIC_FORMULA,
        numeric_columns=SYNTHETIC_NUMERIC + ["remaining_hours_model"],
        categorical_columns=SYNTHETIC_CATEGORICAL,
    )
    syn_glm_val = predict_statsmodels(syn_glm, syn_glm_spec, syn_validation)
    syn_glm_metrics = _metrics_for("synthetic_demand", "validation", "synthetic_poisson_glm", y_syn_val, syn_glm_val, count=True)
    comparison.append(syn_glm_metrics)
    version_records.append(_save_stat_model(
        syn_glm, syn_glm_spec, model_id="synthetic_poisson_glm", track="synthetic_demand",
        target="demand_target: synthetic latent integer store/SKU/hour demand",
        formula=SYNTHETIC_FORMULA, train=syn_train, validation=syn_validation,
        numeric=SYNTHETIC_NUMERIC + ["remaining_hours_model"], categorical=SYNTHETIC_CATEGORICAL,
        root=root, validation_metrics=syn_glm_metrics, horizon="1 hour",
        limitations=["Synthetic simulator labels; not measured store demand.", "Poisson mean-variance assumption may be violated by overdispersion.", "Markdown associations are not causal elasticity."],
    ))
    coefficients = coefficient_table(syn_glm, poisson=True)
    coefficients.to_csv(paths["reports"] / "poisson_coefficients.csv", index=False)
    (paths["reports"] / "poisson_summary.txt").write_text(syn_glm.summary().as_text(), encoding="utf-8")
    syn_glm_diag = poisson_diagnostics(syn_glm, y_syn_val, syn_glm_val)
    diagnostics["synthetic_poisson_glm"] = syn_glm_diag
    syn_glm_spec.transform(syn_validation.head(100), return_audit=True)
    design_report["synthetic_poisson"] = {
        "formula": SYNTHETIC_FORMULA, "training_matrix_shape": [int(syn_train.shape[0]), len(syn_glm_spec.columns)],
        "validation_matrix_shape": [int(syn_validation.shape[0]), len(syn_glm_spec.columns)],
        "columns": syn_glm_spec.columns, "intercept_present": "Intercept" in syn_glm_spec.columns,
        "markdown_remaining_hours_interaction": any("markdown_fraction:remaining_hours_model" in col for col in syn_glm_spec.columns),
        "explanation": "A * B adds both main effects and A:B; the interaction tests whether the synthetic association between markdown and demand varies by remaining shelf life.",
    }
    design_preview = syn_glm_spec.transform(syn_train.head(12))
    design_preview.to_csv(paths["reports"] / "synthetic_patsy_matrix_preview.csv", index=False)

    syn_ols, syn_ols_spec = fit_ols(
        syn_train, SYNTHETIC_FORMULA,
        numeric_columns=SYNTHETIC_NUMERIC + ["remaining_hours_model"],
        categorical_columns=SYNTHETIC_CATEGORICAL,
    )
    syn_ols_val = predict_statsmodels(syn_ols, syn_ols_spec, syn_validation)
    syn_ols_metrics = _metrics_for("synthetic_demand", "validation", "synthetic_ols", y_syn_val, syn_ols_val, count=True)
    comparison.append(syn_ols_metrics)
    version_records.append(_save_stat_model(
        syn_ols, syn_ols_spec, model_id="synthetic_ols", track="synthetic_demand",
        target="demand_target: synthetic latent integer store/SKU/hour demand",
        formula=SYNTHETIC_FORMULA, train=syn_train, validation=syn_validation,
        numeric=SYNTHETIC_NUMERIC + ["remaining_hours_model"], categorical=SYNTHETIC_CATEGORICAL,
        root=root, validation_metrics=syn_ols_metrics, horizon="1 hour",
        limitations=["OLS errors are not count-distributed and predictions can be negative.", "Synthetic data are generated labels, not measured customer demand.", "Markdown associations are not causal elasticity."],
    ))
    coefficient_table(syn_ols).to_csv(paths["reports"] / "synthetic_ols_coefficients.csv", index=False)
    write_ols_text(syn_ols, paths["reports"] / "synthetic_ols_summary.txt")
    diagnostics["synthetic_ols"] = ols_diagnostics(syn_ols, y_syn_val, syn_ols_val, syn_validation)
    validation_predictions["synthetic_ols"] = (syn_validation, y_syn_val, syn_ols_val)

    # Real normalized sales benchmark: only status-0 observations enter train and validation.
    y_real_val = real_validation.normalized_hourly_sale.to_numpy(dtype=float)
    real_ols, real_ols_spec = fit_ols(
        real_train, REAL_FORMULA, numeric_columns=REAL_NUMERIC, categorical_columns=REAL_CATEGORICAL,
    )
    real_ols_val = predict_statsmodels(real_ols, real_ols_spec, real_validation)
    real_ols_metrics = _metrics_for("real_demand", "validation", "real_ols", y_real_val, real_ols_val, count=False)
    comparison.append(real_ols_metrics)
    version_records.append(_save_stat_model(
        real_ols, real_ols_spec, model_id="real_ols", track="real_demand",
        target="normalized_hourly_sale: observed FreshRetailNet normalized sale on fully available hours",
        formula=REAL_FORMULA, train=real_train, validation=real_validation,
        numeric=REAL_NUMERIC, categorical=REAL_CATEGORICAL, root=root,
        validation_metrics=real_ols_metrics, horizon="1 hour rolling one-step ahead",
        limitations=["Normalized observed sales are not actual units or latent demand.", "Status-1 stockout observations are censored and excluded from target scoring.", "Historical price/markdown coefficients are associational."],
    ))
    coefficient_table(real_ols).to_csv(paths["reports"] / "real_ols_coefficients.csv", index=False)
    write_ols_text(real_ols, paths["reports"] / "ols_summary.txt")
    diagnostics["real_ols"] = ols_diagnostics(real_ols, y_real_val, real_ols_val, real_validation)
    validation_predictions["real_ols"] = (real_validation, y_real_val, real_ols_val)
    design_report["real_ols"] = {
        "formula": REAL_FORMULA, "training_matrix_shape": [int(len(real_train)), len(real_ols_spec.columns)],
        "validation_matrix_shape": [int(len(real_validation)), len(real_ols_spec.columns)],
        "columns": real_ols_spec.columns, "intercept_present": "Intercept" in real_ols_spec.columns,
    }

    # Lot experiment keeps the lot grain and calls its target FEFO-allocated sales.
    y_lot_val = lot_validation.allocated_sales_target.to_numpy(dtype=float)
    lot_ols, lot_ols_spec = fit_ols(
        lot_train, LOT_FORMULA, numeric_columns=LOT_NUMERIC, categorical_columns=LOT_CATEGORICAL,
    )
    lot_ols_val = predict_statsmodels(lot_ols, lot_ols_spec, lot_validation)
    lot_ols_metrics = _metrics_for("lot_allocated_sales", "validation", "lot_ols", y_lot_val, lot_ols_val, count=True)
    comparison.append(lot_ols_metrics)
    version_records.append(_save_stat_model(
        lot_ols, lot_ols_spec, model_id="lot_ols", track="lot_sales",
        target="allocated_sales_target: FEFO-allocated POS sales for one lot in the following 24 hours",
        formula=LOT_FORMULA, train=lot_train, validation=lot_validation,
        numeric=LOT_NUMERIC, categorical=LOT_CATEGORICAL, root=root,
        validation_metrics=lot_ols_metrics, horizon="24 hours",
        limitations=["This is lot-allocated sales, not latent store/SKU demand.", "Historical markdown associations are not causal.", "Only four expired units exist; no expiry classifier is fitted."],
    ))
    coefficient_table(lot_ols).to_csv(paths["reports"] / "lot_ols_coefficients.csv", index=False)
    write_ols_text(lot_ols, paths["reports"] / "lot_ols_summary.txt")
    diagnostics["lot_ols"] = ols_diagnostics(lot_ols, y_lot_val, lot_ols_val, lot_validation)
    design_report["lot_ols"] = {
        "formula": LOT_FORMULA, "training_matrix_shape": [int(len(lot_train)), len(lot_ols_spec.columns)],
        "validation_matrix_shape": [int(len(lot_validation)), len(lot_ols_spec.columns)],
        "columns": lot_ols_spec.columns, "markdown_remaining_hours_interaction": any("markdown_fraction:remaining_hours" in col for col in lot_ols_spec.columns),
    }

    # Chronological train-only tuning for Ridge; fresh pipelines are fit inside each fold.
    syn_fold = syn_train.assign(date_block=pd.to_datetime(syn_train.decision_ts).dt.normalize())
    syn_alpha, syn_cv = tune_ridge_chronologically(
        syn_fold, "demand_target", SYNTHETIC_NUMERIC, SYNTHETIC_CATEGORICAL, date_column="date_block",
    )
    syn_ridge = make_ridge_pipeline(SYNTHETIC_NUMERIC, SYNTHETIC_CATEGORICAL, alpha=syn_alpha)
    syn_ridge.fit(syn_train, syn_train.demand_target)
    syn_ridge_val = syn_ridge.predict(syn_validation)
    syn_ridge_metrics = _metrics_for("synthetic_demand", "validation", "synthetic_ridge", y_syn_val, syn_ridge_val, count=True)
    comparison.append(syn_ridge_metrics)
    version_records.append(_save_sklearn_model(
        syn_ridge, model_id="synthetic_ridge", track="synthetic_demand", target="demand_target: synthetic latent integer store/SKU/hour demand",
        train=syn_train, validation=syn_validation, numeric=SYNTHETIC_NUMERIC, categorical=SYNTHETIC_CATEGORICAL,
        root=root, validation_metrics=syn_ridge_metrics, model_type=f"Ridge regression (alpha={syn_alpha:g})",
        horizon="1 hour", limitations=["Synthetic simulator labels; not measured store demand.", "Model associations are not causal markdown elasticity."],
    ))
    syn_hgb = make_hist_gradient_pipeline(SYNTHETIC_NUMERIC, SYNTHETIC_CATEGORICAL)
    syn_hgb.fit(syn_train, syn_train.demand_target)
    syn_hgb_val = syn_hgb.predict(syn_validation)
    syn_hgb_metrics = _metrics_for("synthetic_demand", "validation", "synthetic_hist_gradient", y_syn_val, syn_hgb_val, count=True)
    comparison.append(syn_hgb_metrics)
    version_records.append(_save_sklearn_model(
        syn_hgb, model_id="synthetic_hist_gradient", track="synthetic_demand", target="demand_target: synthetic latent integer store/SKU/hour demand",
        train=syn_train, validation=syn_validation, numeric=SYNTHETIC_NUMERIC, categorical=SYNTHETIC_CATEGORICAL,
        root=root, validation_metrics=syn_hgb_metrics, model_type="HistGradientBoostingRegressor with native categorical splits",
        horizon="1 hour", limitations=["Synthetic simulator labels; not measured store demand.", "Model associations are not causal markdown elasticity."],
    ))

    # Equal split and evaluation-row baselines for context.
    mean_syn = float(syn_train.demand_target.mean())
    for name, prediction in [
        ("synthetic_train_mean_baseline", np.full(len(syn_validation), mean_syn)),
        ("synthetic_lag24_sales_baseline", pd.to_numeric(syn_validation.lag_sales_24h, errors="coerce").fillna(0).to_numpy(dtype=float)),
    ]:
        comparison.append(_metrics_for("synthetic_demand", "validation", name, y_syn_val, prediction, count=True))
    real_cv = real_train.assign(date_block=pd.to_datetime(real_train.dt).dt.normalize())
    real_alpha, real_cv_scores = tune_ridge_chronologically(
        real_cv, "normalized_hourly_sale", REAL_NUMERIC, REAL_CATEGORICAL, date_column="date_block",
    )
    real_ridge = make_ridge_pipeline(REAL_NUMERIC, REAL_CATEGORICAL, alpha=real_alpha)
    real_ridge.fit(real_train, real_train.normalized_hourly_sale)
    real_ridge_val = real_ridge.predict(real_validation)
    real_ridge_metrics = _metrics_for("real_demand", "validation", "real_ridge", y_real_val, real_ridge_val, count=False)
    comparison.append(real_ridge_metrics)
    version_records.append(_save_sklearn_model(
        real_ridge, model_id="real_ridge", track="real_demand", target="normalized_hourly_sale: in-stock normalized sales",
        train=real_train, validation=real_validation, numeric=REAL_NUMERIC, categorical=REAL_CATEGORICAL,
        root=root, validation_metrics=real_ridge_metrics, model_type=f"Ridge regression (alpha={real_alpha:g})",
        horizon="1 hour rolling one-step ahead", limitations=["Normalized observed sales are not actual units or latent demand.", "Status-1 observations are censored and excluded."],
    ))
    real_hgb = make_hist_gradient_pipeline(REAL_NUMERIC, REAL_CATEGORICAL)
    real_hgb.fit(real_train, real_train.normalized_hourly_sale)
    real_hgb_val = real_hgb.predict(real_validation)
    real_hgb_metrics = _metrics_for("real_demand", "validation", "real_hist_gradient", y_real_val, real_hgb_val, count=False)
    comparison.append(real_hgb_metrics)
    version_records.append(_save_sklearn_model(
        real_hgb, model_id="real_hist_gradient", track="real_demand", target="normalized_hourly_sale: in-stock normalized sales",
        train=real_train, validation=real_validation, numeric=REAL_NUMERIC, categorical=REAL_CATEGORICAL,
        root=root, validation_metrics=real_hgb_metrics, model_type="HistGradientBoostingRegressor with native categorical splits",
        horizon="1 hour rolling one-step ahead", limitations=["Normalized observed sales are not actual units or latent demand.", "Status-1 observations are censored and excluded."],
    ))
    mean_real = float(real_train.normalized_hourly_sale.mean())
    for name, prediction in [
        ("real_train_mean_baseline", np.full(len(real_validation), mean_real)),
        ("real_lag24_seasonal_baseline", pd.to_numeric(real_validation.lag_sales_24h, errors="coerce").fillna(0).to_numpy(dtype=float)),
    ]:
        comparison.append(_metrics_for("real_demand", "validation", name, y_real_val, prediction, count=False))
    for name, prediction in [
        ("lot_train_mean_baseline", np.full(len(lot_validation), float(lot_train.allocated_sales_target.mean()))),
        ("lot_lag1d_sales_baseline", pd.to_numeric(lot_validation.lag_sales_1d, errors="coerce").fillna(0).to_numpy(dtype=float)),
    ]:
        comparison.append(_metrics_for("lot_allocated_sales", "validation", name, y_lot_val, prediction, count=True))

    cv_report = {"synthetic_ridge": {"selected_alpha": syn_alpha, "fold_scores": syn_cv}, "real_ridge": {"selected_alpha": real_alpha, "fold_scores": real_cv_scores}}
    _json(paths["reports"] / "chronological_cv.json", cv_report)
    comparison_frame = pd.DataFrame(comparison)
    comparison_frame.to_csv(paths["reports"] / "model_comparison_validation.csv", index=False)

    selectable = {
        "synthetic_demand": ["synthetic_poisson_glm", "synthetic_ols", "synthetic_ridge", "synthetic_hist_gradient"],
        "real_demand": ["real_ols", "real_ridge", "real_hist_gradient"],
    }
    selections: dict[str, str] = {}
    selection_details: dict[str, Any] = {}
    for track, candidates in selectable.items():
        rows = comparison_frame.loc[comparison_frame.track.eq(track) & comparison_frame.model.isin(candidates)].sort_values(
            ["mae_operational_clipped", "rmse_operational_clipped", "model"], kind="stable",
        )
        if rows.empty:
            raise RuntimeError(f"No validation candidates are available for {track}")
        winner = rows.iloc[0]
        selections[track] = str(winner.model)
        selection_details[track] = {
            "selected_model": str(winner.model),
            "selection_metric": "validation MAE after nonnegative operational clipping; RMSE breaks ties",
            "selected_validation_mae": float(winner.mae_operational_clipped),
            "selected_validation_rmse": float(winner.rmse_operational_clipped),
            "compared_candidates": candidates,
        }
    selections["lot_allocated_sales"] = "lot_ols"
    selection_details["lot_allocated_sales"] = {
        "selected_model": "lot_ols",
        "selection_metric": "required Patsy OLS interaction demonstration; baseline metrics are provided for context",
        "selected_validation_mae": float(lot_ols_metrics["mae_operational_clipped"]),
        "selected_validation_rmse": float(lot_ols_metrics["rmse_operational_clipped"]),
        "target_grain": "lot-level FEFO-allocated sales, 24-hour horizon",
    }
    selection = {
        "model_version": MODEL_VERSION,
        "finalized_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "finalized_before_test_and_official_eval_access",
        "test_accessed": False,
        "official_eval_sample_accessed": False,
        "selection_rule": "select only with validation partitions; minimum validation operational MAE; RMSE tie-break",
        "models": selections,
        "details": selection_details,
    }
    _json(paths["reports"] / "model_selection.json", selection)
    registry = write_registry(version_records, paths["reports"] / "model_registry.json")
    write_registry(version_records, paths["models"] / "model_registry.json")

    synthetic_predictors = {
        "synthetic_poisson_glm": lambda frame: predict_statsmodels(syn_glm, syn_glm_spec, frame),
        "synthetic_ols": lambda frame: predict_statsmodels(syn_ols, syn_ols_spec, frame),
        "synthetic_ridge": lambda frame: syn_ridge.predict(frame),
        "synthetic_hist_gradient": lambda frame: syn_hgb.predict(frame),
    }
    real_predictors = {
        "real_ols": lambda frame: predict_statsmodels(real_ols, real_ols_spec, frame),
        "real_ridge": lambda frame: real_ridge.predict(frame),
        "real_hist_gradient": lambda frame: real_hgb.predict(frame),
    }
    selected_syn_prediction = np.asarray(synthetic_predictors[selections["synthetic_demand"]](syn_validation), dtype=float)
    selected_real_prediction = np.asarray(real_predictors[selections["real_demand"]](real_validation), dtype=float)
    permutation_rows = [
        _permutation_mae_importance(
            synthetic_predictors[selections["synthetic_demand"]], syn_validation, y_syn_val,
            SYNTHETIC_NUMERIC + SYNTHETIC_CATEGORICAL, track="synthetic_demand",
        ),
        _permutation_mae_importance(
            real_predictors[selections["real_demand"]], real_validation, y_real_val,
            REAL_NUMERIC + REAL_CATEGORICAL, track="real_demand",
        ),
    ]
    pd.concat(permutation_rows, ignore_index=True).to_csv(paths["reports"] / "validation_permutation_importance.csv", index=False)

    # Record validation-only prediction files and final selection support.
    syn_best_record = next(record for record in version_records if record["model_id"] == selections["synthetic_demand"])
    bundle = {
        "model_id": selections["synthetic_demand"],
        "model_version": MODEL_VERSION,
        "model_kind": syn_best_record["kind"],
        "artifact": syn_best_record["artifact"],
        "feature_columns": (SYNTHETIC_NUMERIC + SYNTHETIC_CATEGORICAL) if syn_best_record["kind"] == "sklearn" else list(dict.fromkeys(SYNTHETIC_NUMERIC + ["remaining_hours_model"] + SYNTHETIC_CATEGORICAL)),
        "observed_markdown_range": [float(syn_train.markdown_fraction.min()), float(syn_train.markdown_fraction.max())],
        "supported_categories": sorted(syn_train.category.astype(str).unique().tolist()),
        "supported_stores": sorted(syn_train.store_id.astype(str).unique().tolist()),
        "supported_skus": sorted(syn_train.sku_id.astype(str).unique().tolist()),
        "numeric_ranges": {
            feature: [float(syn_train[feature].min()), float(syn_train[feature].max())]
            for feature in SYNTHETIC_NUMERIC if syn_train[feature].notna().any()
        },
        "support_counts": {
            f"{str(row.category)}|{str(row.expiry_urgency_bin)}|{float(row.markdown_fraction):.2f}": int(row.support_rows)
            for row in syn_train.assign(markdown_fraction=syn_train.markdown_fraction.round(2))
            .groupby(["category", "expiry_urgency_bin", "markdown_fraction"], observed=True)
            .size().rename("support_rows").reset_index().itertuples()
        },
    }
    if syn_best_record["kind"] == "statsmodels_patsy":
        bundle.update({
            "formula": syn_best_record["formula"],
            "patsy_design_schema": syn_best_record["patsy_design_schema"],
            "patsy_training_reference": syn_best_record["patsy_training_reference"],
        })
    _json(paths["models"] / "synthetic_demand/best_model.json", bundle)
    selected_validation = syn_validation.iloc[0]
    context_columns = list(dict.fromkeys(SYNTHETIC_NUMERIC + SYNTHETIC_CATEGORICAL + ["list_price_inr", "product_name"]))
    demo_features = {key: (None if pd.isna(selected_validation[key]) else selected_validation[key].item() if hasattr(selected_validation[key], "item") else selected_validation[key]) for key in context_columns}
    demo_features["hour"] = int(selected_validation.hour)
    demo_features["day_of_week"] = int(selected_validation.day_of_week)
    demo_features["remaining_hours_model"] = demo_features.get("remaining_hours_min")
    candidate_result = predict_candidate_demands(demo_features, project_root=root)
    _json(paths["predictions"] / "candidate_markdown_demo.json", candidate_result)
    pd.DataFrame(candidate_result["candidates"]).drop(columns=["hourly_predictions"]).to_csv(paths["predictions"] / "candidate_markdown_demo.csv", index=False)
    (paths["reports"] / "statistical_diagnostics.json").write_text(json.dumps(diagnostics, indent=2, default=str), encoding="utf-8")
    (paths["reports"] / "design_matrix_summary.json").write_text(json.dumps(design_report, indent=2), encoding="utf-8")

    # Persist validation prediction arrays for diagnostics/visuals; the test partition remains unopened.
    validation_prediction_frames: dict[str, list[pd.DataFrame]] = {"synthetic": [], "real": []}
    for model_id, (data, actual, raw) in validation_predictions.items():
        columns = [column for column in ["decision_ts", "dt", "store_id", "sku_id", "product_id", "category", "first_category_id", "markdown_fraction", "expiry_urgency_bin"] if column in data]
        part = data[columns].copy()
        part["actual"] = actual
        part["raw_prediction"] = raw
        part["operational_prediction"] = np.maximum(raw, 0)
        part["model_id"] = model_id
        track = "synthetic" if model_id.startswith("synthetic_") else "real"
        validation_prediction_frames[track].append(part)
    for track, frames in validation_prediction_frames.items():
        pd.concat(frames, ignore_index=True).to_parquet(paths["predictions"] / f"{track}_statistical_validation_predictions.parquet", index=False)
    candidate_curve = pd.DataFrame(candidate_result["candidates"])
    write_model_figures(
        root,
        validation_metrics=comparison_frame.loc[comparison_frame.split.eq("validation")],
        synthetic_validation=syn_validation,
        synthetic_actual=y_syn_val,
        synthetic_predicted=selected_syn_prediction,
        real_validation=real_validation,
        real_actual=y_real_val,
        real_predicted=selected_real_prediction,
        ols_residuals=y_real_val - real_ols_val,
        poisson_raw_predictions=syn_glm_val,
        urgency_prediction_table=_urgency_grid(syn_train, syn_glm, syn_glm_spec),
        candidate_curve=candidate_curve,
    )
    return {
        "selection": selection, "comparison": comparison_frame.to_dict(orient="records"),
        "diagnostics": diagnostics, "design_matrix_summary": design_report,
        "cv": cv_report, "registry": registry, "validation_prediction_rows": len(validation_predictions),
    }


def _urgency_grid(training: pd.DataFrame, result, spec) -> pd.DataFrame:
    markdowns = sorted(float(value) for value in training.markdown_fraction.dropna().unique())
    bins = [value for value in ["0_24h", "24_48h", "48_72h", "over_72h"] if value in set(training.expiry_urgency_bin.astype(str))]
    base: dict[str, Any] = {}
    for column, mode in spec.category_modes.items():
        base[column] = mode
    for column, median in spec.numeric_medians.items():
        base[column] = median
    rows = []
    for urgency in bins:
        subset = training.loc[training.expiry_urgency_bin.astype(str).eq(urgency), "remaining_hours_model"]
        remaining = float(subset.median()) if not subset.empty else float(training.remaining_hours_model.median())
        for markdown in markdowns:
            row = dict(base)
            row.update({
                "markdown_fraction": markdown, "remaining_hours_model": remaining,
                "remaining_hours_min": remaining, "category": str(base.get("category", training.category.mode().iloc[0])),
                "day_of_week": int(training.day_of_week.mode().iloc[0]), "hour": int(training.hour.mode().iloc[0]),
                "store_id": str(training.store_id.mode().iloc[0]), "sku_id": str(training.sku_id.mode().iloc[0]),
            })
            matrix = spec.transform(pd.DataFrame([row]))
            rows.append({"expiry_urgency_bin": urgency, "markdown_fraction": markdown, "predicted_count": float(result.predict(matrix).iloc[0])})
    return pd.DataFrame(rows)


def _permutation_mae_importance(predictor, frame: pd.DataFrame, target, features: list[str], *, track: str, sample_size: int = 3000) -> pd.DataFrame:
    """Validation-only permutation importance measured as change in clipped MAE."""
    sampled = frame.sample(n=min(sample_size, len(frame)), random_state=42)
    actual = np.asarray(target, dtype=float)[sampled.index.to_numpy()]
    sample = sampled.reset_index(drop=True)
    baseline = np.maximum(np.asarray(predictor(sample), dtype=float), 0.0)
    baseline_mae = float(np.mean(np.abs(actual - baseline)))
    rng = np.random.default_rng(42)
    rows = []
    for feature in features:
        if feature not in sample:
            continue
        changes = []
        original = sample[feature].to_numpy(copy=True)
        for _ in range(3):
            permuted = sample.copy()
            permuted[feature] = original[rng.permutation(len(original))]
            prediction = np.maximum(np.asarray(predictor(permuted), dtype=float), 0.0)
            changes.append(float(np.mean(np.abs(actual - prediction)) - baseline_mae))
        rows.append({
            "track": track, "feature": feature, "baseline_validation_mae": baseline_mae,
            "mean_permuted_validation_mae_increase": float(np.mean(changes)),
            "std_permuted_validation_mae_increase": float(np.std(changes, ddof=1)),
            "validation_rows_sampled": int(len(sample)), "repeats": 3,
            "interpretation": "predictive association; does not establish causality",
        })
    return pd.DataFrame(rows).sort_values("mean_permuted_validation_mae_increase", ascending=False)


def evaluate_models(project_root: str | Path) -> dict[str, Any]:
    """Evaluate finalized model choices on holdouts, then open the official eval sample."""
    from .evaluation import comparison_row, segment_metrics
    root = Path(project_root).resolve()
    paths = _paths(root)
    selection_path = paths["reports"] / "model_selection.json"
    if not selection_path.exists():
        raise RuntimeError("Run the train stage and finalize model_selection.json before evaluation.")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("status") != "finalized_before_test_and_official_eval_access" or selection.get("test_accessed") or selection.get("official_eval_sample_accessed"):
        raise RuntimeError("Model selection is not a fresh validation-only configuration; refusing to tune or reselect.")
    eval_sample_path = root / "data/samples/freshretailnet_eval_sample.parquet"
    if not eval_sample_path.exists():
        raise FileNotFoundError(f"Official FreshRetailNet evaluation sample is missing: {eval_sample_path}")
    from .data_preparation import _add_real_history, _sha256
    eval_checksum_before = _sha256(eval_sample_path)

    synthetic, real, lot = _read_training(root)
    registry = json.loads((paths["reports"] / "model_registry.json").read_text(encoding="utf-8"))
    records = registry["models"]
    cache: dict[str, Any] = {}
    metric_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    segment_frames: list[pd.DataFrame] = []
    design_test_verification: dict[str, Any] = {}

    # The synthetic and internal real-world tests are read only after selection is finalized.
    syn_test = synthetic.loc[synthetic.split.eq("test")].reset_index(drop=True)
    real_test_all = real.loc[real.split.eq("test")]
    real_test = real_test_all.loc[real_test_all.is_fully_available].reset_index(drop=True)
    lot_test = lot.loc[lot.split.eq("test")].reset_index(drop=True)
    tracks = [
        ("synthetic_demand", syn_test, "demand_target", True),
        ("real_demand", real_test, "normalized_hourly_sale", False),
        ("lot_sales", lot_test, "allocated_sales_target", True),
    ]
    for track, frame, target_column, count_target in tracks:
        comparison_track = "lot_allocated_sales" if track == "lot_sales" else track
        track_records = [row for row in records if row["track"] == track]
        for record in track_records:
            raw = _predict_record(record, frame, cache)
            if record["kind"] == "statsmodels_patsy":
                _, spec = cache[record["model_id"]]
                matrix = spec.transform(frame)
                design_test_verification[record["model_id"]] = {
                    "formula": record["formula"],
                    "test_matrix_shape": [int(matrix.shape[0]), int(matrix.shape[1])],
                    "training_design_columns": spec.columns,
                    "test_columns_match_training": list(matrix.columns) == spec.columns,
                    "fit_or_category_refit_on_test": False,
                }
            metric_rows.append(comparison_row(comparison_track, "test", record["model_id"], frame[target_column], raw, count_target=count_target))
            if record["model_id"] == selection["models"].get("synthetic_demand") or record["model_id"] == selection["models"].get("real_demand") or record["model_id"] == selection["models"].get("lot_allocated_sales"):
                segment_frames.append(segment_metrics(frame, frame[target_column], raw, track=comparison_track, model_name=record["model_id"], count_target=count_target))
            part = frame[[column for column in ["decision_ts", "dt", "store_id", "sku_id", "product_id", "category", "first_category_id", "hour", "markdown_fraction", "expiry_urgency_bin", "hours_stock_status", "stockout_target_audit"] if column in frame]].copy()
            part["actual"] = frame[target_column].to_numpy(dtype=float)
            part["raw_prediction"] = raw
            part["operational_prediction"] = np.maximum(raw, 0)
            part["model_id"] = record["model_id"]
            part["track"] = track
            part["split"] = "test"
            prediction_frames.append(part)
    # Baselines are scored on the same held-out rows.
    for track, frame, target_column in [("synthetic_demand", syn_test, "demand_target"), ("real_demand", real_test, "normalized_hourly_sale"), ("lot_allocated_sales", lot_test, "allocated_sales_target")]:
        count_target = track != "real_demand"
        if track == "synthetic_demand":
            baselines = [
                ("synthetic_train_mean_baseline", np.full(len(frame), float(synthetic.loc[synthetic.split.eq("train"), "demand_target"].mean()))),
                ("synthetic_lag24_sales_baseline", pd.to_numeric(frame.lag_sales_24h, errors="coerce").fillna(0).to_numpy(dtype=float)),
            ]
        elif track == "real_demand":
            baselines = [
                ("real_train_mean_baseline", np.full(len(frame), float(real.loc[real.split.eq("train") & real.is_fully_available, "normalized_hourly_sale"].mean()))),
                ("real_lag24_seasonal_baseline", pd.to_numeric(frame.lag_sales_24h, errors="coerce").fillna(0).to_numpy(dtype=float)),
            ]
        else:
            baselines = [
                ("lot_train_mean_baseline", np.full(len(frame), float(lot.loc[lot.split.eq("train"), "allocated_sales_target"].mean()))),
                ("lot_lag1d_sales_baseline", pd.to_numeric(frame.lag_sales_1d, errors="coerce").fillna(0).to_numpy(dtype=float)),
            ]
        for name, raw in baselines:
            metric_rows.append(comparison_row(track, "test", name, frame[target_column], raw, count_target=count_target))

    # Only now read official FreshRetailNet eval records. Earlier eval sales may be used as
    # prior lags for later rows; this is rolling one-step-ahead, never a multi-step forecast.
    eval_daily = pd.read_parquet(eval_sample_path)
    from ..unit1.features import FeatureBuilder
    eval_hourly = FeatureBuilder.melt_freshretail_train(eval_daily)
    eval_hourly["origin"] = "real_world_freshretailnet_eval_sample"
    eval_hourly["split"] = "official_eval"
    train_hourly_raw = pd.read_parquet(root / "data/processed/unit1/hourly_sales_long.parquet")
    combined = pd.concat([train_hourly_raw, eval_hourly], ignore_index=True, sort=False)
    combined = _add_real_history(combined)
    train_mask = combined.origin.astype(str).eq("real_world_freshretailnet_train")
    train_dates = pd.Series(sorted(pd.to_datetime(combined.loc[train_mask, "dt"]).dt.normalize().unique()))
    if len(train_dates) != 90:
        raise ValueError(f"Expected 90 train dates to rebuild the internal split, found {len(train_dates)}")
    d = pd.to_datetime(combined["dt"]).dt.normalize()
    train_end, validation_end = train_dates.iloc[62], train_dates.iloc[75]
    combined.loc[train_mask & d.le(train_end), "split"] = "train"
    combined.loc[train_mask & d.gt(train_end) & d.le(validation_end), "split"] = "validation"
    combined.loc[train_mask & d.gt(validation_end), "split"] = "test"
    official_eval = combined.loc[combined.origin.astype(str).eq("real_world_freshretailnet_eval_sample")].reset_index(drop=True)
    official_scored = official_eval.loc[official_eval.is_fully_available].reset_index(drop=True)
    if official_eval.empty:
        raise ValueError("Official evaluation sample unexpectedly contains no hourly rows")
    selected_real_id = selection["models"]["real_demand"]
    selected_real_record = next(row for row in records if row["model_id"] == selected_real_id)
    official_prediction = _predict_record(selected_real_record, official_scored, cache)
    official_metric = comparison_row("real_demand", "official_eval_sample", selected_real_id, official_scored.normalized_hourly_sale, official_prediction, count_target=False)
    metric_rows.append(official_metric)
    segment_frames.append(segment_metrics(official_scored, official_scored.normalized_hourly_sale, official_prediction, track="real_demand_official_eval", model_name=selected_real_id, count_target=False))
    official_prediction_frame = official_scored[["dt", "city_id", "store_id", "product_id", "first_category_id", "hour", "markdown_fraction", "hours_stock_status"]].copy()
    official_prediction_frame["actual_normalized_sale"] = official_scored.normalized_hourly_sale.to_numpy(dtype=float)
    official_prediction_frame["raw_prediction"] = official_prediction
    official_prediction_frame["operational_prediction"] = np.maximum(official_prediction, 0)
    official_prediction_frame["model_id"] = selected_real_id
    official_prediction_frame["evaluation_mode"] = "rolling one-step-ahead within official evaluation sample"
    official_prediction_frame.to_parquet(paths["predictions"] / "freshretailnet_official_eval_sample_predictions.parquet", index=False)

    comparison_validation = pd.read_csv(paths["reports"] / "model_comparison_validation.csv")
    complete_comparison = pd.concat([comparison_validation, pd.DataFrame(metric_rows)], ignore_index=True)
    complete_comparison.to_csv(paths["reports"] / "model_comparison.csv", index=False)
    complete_comparison.to_csv(paths["reports"] / "metrics.csv", index=False)
    for track in ["synthetic_demand", "real_demand", "lot_sales"]:
        rows = [frame for frame in prediction_frames if not frame.empty and str(frame["track"].iloc[0]) == track]
        if rows:
            pd.concat(rows, ignore_index=True).to_parquet(paths["predictions"] / f"{track}_heldout_test_predictions.parquet", index=False)
    if segment_frames:
        pd.concat(segment_frames, ignore_index=True).to_csv(paths["reports"] / "selected_model_segment_metrics.csv", index=False)
    _json(paths["reports"] / "design_matrix_test_verification.json", design_test_verification)

    # Data integrity verification is deliberately after model selection so the official eval
    # sample is not touched before the validation-only configuration is finalized.
    checksum_report = json.loads((paths["reports"] / "source_checksums_before_after.json").read_text(encoding="utf-8"))
    current_source_checksums = {key: _sha256(root / key) for key in checksum_report["before"]}
    source_checksums_match = current_source_checksums == checksum_report["before"] == checksum_report["after"]
    eval_checksum_after = _sha256(eval_sample_path)
    eval_checksum_match = eval_checksum_before == eval_checksum_after
    integrity = {
        "unit1_source_checksums_match_before_after_prepare": bool(source_checksums_match),
        "freshretailnet_eval_sample_checksum_before_after_evaluate": bool(eval_checksum_match),
        "freshretailnet_eval_sample_rows_read_after_selection": int(len(eval_daily)),
        "freshretailnet_eval_hourly_rows": int(len(official_eval)),
        "freshretailnet_eval_fully_available_rows_scored": int(len(official_scored)),
        "freshretailnet_eval_stockout_rows_excluded": int(official_eval.stockout_censored.sum()),
        "freshretailnet_eval_stockout_coverage_percent": float(official_eval.stockout_censored.mean() * 100),
        "phase1_manifest_path": "reports/dataset_manifest.csv",
        "phase2_manifest_path": "reports/synthetic_dataset_manifest.csv",
        "phase1_phase2_manifest_verification": "see reports/unit2/phase1_phase2_manifest_verification.json",
        "selection_finalized_before_eval_sample_read": True,
    }
    phase_manifest_report = _verify_phase_manifests(root)
    integrity["phase1_phase2_manifest_verified_rows"] = phase_manifest_report.get("verified_rows", {})
    integrity["phase1_phase2_manifest_failures"] = phase_manifest_report.get("failures", [])
    _json(paths["reports"] / "dataset_integrity.json", integrity)
    _json(paths["reports"] / "phase1_phase2_manifest_verification.json", phase_manifest_report)
    return {
        "metrics": metric_rows,
        "official_eval": official_metric,
        "official_eval_coverage": {key: integrity[key] for key in ["freshretailnet_eval_hourly_rows", "freshretailnet_eval_fully_available_rows_scored", "freshretailnet_eval_stockout_rows_excluded", "freshretailnet_eval_stockout_coverage_percent"]},
        "dataset_integrity": integrity,
    }


def _verify_phase_manifests(root: Path) -> dict[str, Any]:
    """Verify recorded inputs after selection; paths are confined to this project."""
    from .data_preparation import _sha256
    report: dict[str, Any] = {"verified_rows": {}, "failures": []}
    for relative in ["reports/dataset_manifest.csv", "reports/synthetic_dataset_manifest.csv"]:
        path = root / relative
        if not path.exists():
            report["failures"].append(f"missing manifest: {relative}")
            continue
        manifest = pd.read_csv(path)
        candidates = [column for column in manifest.columns if column.lower() in {"path", "relative_path", "file", "file_path", "local_path", "local_file_path"}]
        checksum_columns = [column for column in manifest.columns if "sha256" in column.lower() or "checksum" in column.lower()]
        if not candidates or not checksum_columns:
            report["failures"].append(f"unrecognized manifest schema: {relative} columns={list(manifest.columns)}")
            continue
        path_column, checksum_column = candidates[0], checksum_columns[0]
        verified = 0
        for row in manifest.to_dict(orient="records"):
            raw_path = str(row[path_column])
            raw_digest = str(row[checksum_column])
            if not raw_path or raw_path.lower() == "nan" or not raw_digest or raw_digest.lower() == "nan":
                continue
            candidate = Path(raw_path)
            candidate = (root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
            try:
                candidate.relative_to(root.resolve())
            except ValueError:
                report["failures"].append(f"manifest path escapes project root: {raw_path}")
                continue
            if not candidate.is_file():
                report["failures"].append(f"manifest file missing: {raw_path}")
                continue
            observed = _sha256(candidate)
            if observed.lower() != raw_digest.lower():
                report["failures"].append(f"checksum mismatch: {raw_path}")
            else:
                verified += 1
        report["verified_rows"][relative] = verified
    report["all_verified"] = not report["failures"]
    return report


def run_demo(project_root: str | Path) -> dict[str, Any]:
    from .forecasting import predict_candidate_demands, predict_demand
    root = Path(project_root).resolve()
    paths = _paths(root)
    if not (paths["models"] / "synthetic_demand/best_model.json").exists():
        raise RuntimeError("Run the train stage before demo.")
    synthetic = pd.read_parquet(paths["training"] / "synthetic_hourly_open.parquet")
    sample = synthetic.loc[synthetic.split.eq("validation") & synthetic.stock_qty.gt(0)].iloc[0]
    fields = list(dict.fromkeys(SYNTHETIC_NUMERIC + SYNTHETIC_CATEGORICAL + ["list_price_inr", "product_name"]))
    features = {key: (None if pd.isna(sample[key]) else sample[key].item() if hasattr(sample[key], "item") else sample[key]) for key in fields}
    features["hour"] = int(sample.hour)
    features["day_of_week"] = int(sample.day_of_week)
    features["remaining_hours_model"] = features.get("remaining_hours_min")
    example = {
        "product": str(sample.product_name),
        "sku_id": str(sample.sku_id),
        "store_id": str(sample.store_id),
        "decision_timestamp": str(sample.decision_ts),
        "available_inventory_units": int(sample.stock_qty),
        "remaining_shelf_life_hours": None if pd.isna(sample.remaining_hours_min) else float(sample.remaining_hours_min),
        "current_markdown_fraction": float(sample.markdown_fraction),
        "current_selling_price_inr": float(sample.list_price_inr) * (1 - float(sample.markdown_fraction)) if pd.notna(sample.list_price_inr) else None,
        "current_hourly_demand_forecast": predict_demand(features, project_root=root),
        "candidate_markdown_forecasts": predict_candidate_demands(features, project_root=root),
        "limitation": "Candidate curves are synthetic simulation-based associations, not validated causal counterfactuals; unsupported feature combinations are flagged.",
    }
    _json(paths["predictions"] / "demo_forecast.json", example)
    return example


def run_stage(project_root: str | Path, stage: str, *, development: bool = False) -> dict[str, Any]:
    root = Path(project_root).resolve()
    paths = _paths(root)
    if stage == "prepare":
        return prepare_training_data(root, development=development)
    if stage == "eda":
        if not (paths["training"] / "synthetic_hourly_open.parquet").exists():
            raise RuntimeError("Run --stage prepare before --stage eda.")
        from .reporting import run_eda
        return run_eda(root)
    if stage == "train":
        if not (paths["training"] / "synthetic_hourly_open.parquet").exists():
            raise RuntimeError("Run --stage prepare before --stage train.")
        return train_models(root)
    if stage == "evaluate":
        return evaluate_models(root)
    if stage == "demo":
        return run_demo(root)
    if stage == "all":
        from .reporting import run_eda
        prepare_training_data(root, development=development)
        eda = run_eda(root)
        trained = train_models(root)
        evaluated = evaluate_models(root)
        demo = run_demo(root)
        return {"eda": eda, "training": trained, "evaluation": evaluated, "demo": demo}
    raise ValueError(f"Unknown Unit II stage: {stage}")
