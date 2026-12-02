"""Statsmodels Poisson GLM and OLS fits for the required syllabus models."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import probplot
from statsmodels.stats.diagnostic import het_breuschpagan

from .design_matrix import fit_patsy_design


def fit_poisson_glm(train: pd.DataFrame, formula: str, *, numeric_columns, categorical_columns):
    target = formula.split("~", 1)[0].strip()
    y = pd.to_numeric(train[target], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(y).all() or (y < 0).any() or not np.equal(y, np.floor(y)).all():
        raise ValueError("Poisson GLM requires finite nonnegative integer count targets")
    spec, x_train, y_train = fit_patsy_design(
        train, formula, numeric_columns=numeric_columns, categorical_columns=categorical_columns,
    )
    model = sm.GLM(y_train, x_train, family=sm.families.Poisson(link=sm.families.links.Log()))
    result = model.fit(maxiter=100, cov_type="HC1")
    if not bool(result.converged):
        raise RuntimeError("Synthetic Poisson GLM did not converge")
    return result, spec


def fit_ols(train: pd.DataFrame, formula: str, *, numeric_columns, categorical_columns):
    spec, x_train, y_train = fit_patsy_design(
        train, formula, numeric_columns=numeric_columns, categorical_columns=categorical_columns,
    )
    result = sm.OLS(y_train, x_train).fit(cov_type="HC3")
    return result, spec


def predict_statsmodels(result, spec, frame: pd.DataFrame, *, return_audit: bool = False):
    matrix, audit = spec.transform(frame, return_audit=True)
    prediction = np.asarray(result.predict(matrix), dtype=float)
    return (prediction, audit) if return_audit else prediction


def coefficient_table(result, *, poisson: bool = False) -> pd.DataFrame:
    confidence = result.conf_int()
    table = pd.DataFrame({
        "term": result.params.index.astype(str),
        "coefficient": result.params.to_numpy(dtype=float),
        "robust_standard_error": result.bse.to_numpy(dtype=float),
        "ci_95_low": confidence.iloc[:, 0].to_numpy(dtype=float),
        "ci_95_high": confidence.iloc[:, 1].to_numpy(dtype=float),
        "p_value": result.pvalues.to_numpy(dtype=float),
    })
    table["incidence_rate_ratio"] = np.exp(table["coefficient"]) if poisson else np.nan
    return table


def poisson_diagnostics(result, y_true, y_pred) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    pearson_ratio = float(result.pearson_chi2 / result.df_resid) if result.df_resid > 0 else None
    return {
        "converged": bool(result.converged),
        "nobs_train": int(result.nobs),
        "deviance_train": float(result.deviance),
        "pearson_chi2_train": float(result.pearson_chi2),
        "pearson_chi2_over_df_resid": pearson_ratio,
        "material_overdispersion_flag_gt_1_5": bool(pearson_ratio is not None and pearson_ratio > 1.5),
        "mean_validation_poisson_deviance": float(sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Poisson()).family.deviance(y, np.maximum(pred, 1e-9)) / len(y)),
    }


def ols_diagnostics(result, y_true, y_pred, validation_frame: pd.DataFrame) -> dict[str, Any]:
    actual = np.asarray(y_true, dtype=float)
    prediction = np.asarray(y_pred, dtype=float)
    residuals = actual - prediction
    regressors = pd.DataFrame({
        "constant": np.ones(len(residuals)),
        "fitted": prediction,
        "markdown_fraction": pd.to_numeric(validation_frame.get("markdown_fraction", 0), errors="coerce").fillna(0).to_numpy(),
    })
    try:
        bp = het_breuschpagan(residuals, regressors)
        bp_result = {"lm_statistic": float(bp[0]), "lm_p_value": float(bp[1]), "f_statistic": float(bp[2]), "f_p_value": float(bp[3])}
    except (ValueError, np.linalg.LinAlgError) as exc:
        bp_result = {"error": str(exc)}
    q = probplot(residuals, dist="norm", fit=True)
    return {
        "r_squared_train": float(result.rsquared),
        "adjusted_r_squared_train": float(result.rsquared_adj),
        "validation_residual_mean": float(np.mean(residuals)),
        "validation_residual_std": float(np.std(residuals, ddof=1)) if len(residuals) > 1 else None,
        "validation_residual_skewness": float(pd.Series(residuals).skew()),
        "validation_residual_kurtosis": float(pd.Series(residuals).kurtosis()),
        "breusch_pagan_validation_residuals": bp_result,
        "qq_plot_correlation": float(q[1][2]),
        "negative_raw_validation_predictions": int((prediction < 0).sum()),
        "inference_note": "HC3 covariance is reported; repeated entity/time rows and simulated labels limit classical p-value interpretation.",
    }


def write_ols_text(result, path: str | Path) -> None:
    Path(path).write_text(result.summary().as_text(), encoding="utf-8")
