"""Patsy formulas with train-fitted missing/category handling."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd
import patsy


SYNTHETIC_FORMULA = (
    "demand_target ~ markdown_fraction * remaining_hours_model + C(category) + "
    "C(day_of_week) + C(hour) + C(store_id) + lag_sales_1h + "
    "lag_sales_24h + rolling_mean_sales_7d + stock_qty + quarantined_qty + "
    "lag_footfall_1h + lag_footfall_24h + lagged_ambient_temp_c + lagged_rain_mm"
)
REAL_FORMULA = (
    "normalized_hourly_sale ~ markdown_fraction * C(hour) + C(day_of_week) + "
    "C(store_id) + C(product_id) + lag_sales_1h + lag_sales_24h + "
    "rolling_mean_sales_7d + weather_temp_lag_24h + weather_rain_lag_24h + holiday_flag"
)
LOT_FORMULA = (
    "allocated_sales_target ~ markdown_fraction * remaining_hours + C(category) + "
    "C(day_of_week) + C(store_id) + footfall_lag + lag_sales_1d"
)


@dataclass
class PatsyDesignSpec:
    formula: str
    target_column: str
    numeric_medians: dict[str, float]
    category_modes: dict[str, str]
    category_levels: dict[str, list[str]]
    columns: list[str]
    _design_info: Any

    def transform(self, frame: pd.DataFrame, *, return_audit: bool = False):
        prepared, audit = _prepare_frame(frame, self.numeric_medians, self.category_modes, self.category_levels)
        matrix = patsy.build_design_matrices([self._design_info], prepared, return_type="dataframe")[0]
        if list(matrix.columns) != self.columns:
            raise ValueError("Patsy design columns changed from the training-fitted schema")
        if return_audit:
            return matrix, audit
        return matrix

    def to_dict(self) -> dict[str, Any]:
        return {
            "formula": self.formula,
            "target_column": self.target_column,
            "numeric_medians": self.numeric_medians,
            "category_modes": self.category_modes,
            "category_levels": self.category_levels,
            "columns": self.columns,
        }


def _prepare_frame(
    frame: pd.DataFrame,
    numeric_medians: dict[str, float],
    category_modes: dict[str, str],
    category_levels: dict[str, list[str]],
) -> tuple[pd.DataFrame, dict[str, int]]:
    prepared = frame.copy()
    unseen: dict[str, int] = {}
    for column, median in numeric_medians.items():
        if column not in prepared:
            raise ValueError(f"Patsy input missing numeric feature {column!r}")
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(median)
    for column, mode in category_modes.items():
        if column not in prepared:
            raise ValueError(f"Patsy input missing categorical feature {column!r}")
        values = prepared[column].astype("string").fillna(mode)
        is_unseen = ~values.isin(set(category_levels[column]))
        unseen[column] = int(is_unseen.sum())
        prepared[column] = values.where(~is_unseen, mode).astype(str)
    return prepared, unseen


def fit_patsy_design(
    train: pd.DataFrame,
    formula: str,
    *,
    numeric_columns: Iterable[str],
    categorical_columns: Iterable[str],
) -> tuple[PatsyDesignSpec, pd.DataFrame, pd.Series]:
    """Fit design metadata and matrix on training rows only."""
    target = formula.split("~", 1)[0].strip()
    numeric = list(dict.fromkeys(numeric_columns))
    categorical = list(dict.fromkeys(categorical_columns))
    medians: dict[str, float] = {}
    for column in numeric:
        if column not in train:
            raise ValueError(f"Training frame is missing numeric feature {column!r}")
        values = pd.to_numeric(train[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        medians[column] = float(values.median()) if values.notna().any() else 0.0
    modes: dict[str, str] = {}
    levels: dict[str, list[str]] = {}
    clean = train.copy()
    for column in numeric:
        clean[column] = pd.to_numeric(clean[column], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(medians[column])
    for column in categorical:
        if column not in clean:
            raise ValueError(f"Training frame is missing categorical feature {column!r}")
        values = clean[column].astype("string").fillna("__MISSING__")
        modes[column] = str(values.mode(dropna=True).iloc[0]) if len(values) else "__MISSING__"
        levels[column] = sorted(values.astype(str).unique().tolist())
        clean[column] = values.astype(str)
    if target not in clean:
        raise ValueError(f"Training frame is missing target {target!r}")
    y = pd.to_numeric(clean[target], errors="raise")
    if not np.isfinite(y.to_numpy(dtype=float)).all():
        raise ValueError(f"Training target {target!r} contains non-finite values")
    y_matrix, x_matrix = patsy.dmatrices(formula, clean, return_type="dataframe", NA_action="raise")
    if y_matrix.shape[1] != 1 or y_matrix.columns[0] != target:
        raise ValueError("Patsy target design is not a single expected response column")
    spec = PatsyDesignSpec(formula, target, medians, modes, levels, list(x_matrix.columns), x_matrix.design_info)
    return spec, x_matrix, y_matrix.iloc[:, 0].rename(target)


def rebuild_patsy_design(formula: str, training_reference: pd.DataFrame, schema: dict[str, Any]) -> PatsyDesignSpec:
    """Recreate Patsy design info from persisted training data, without serializing DesignInfo."""
    spec, _, _ = fit_patsy_design(
        training_reference, formula,
        numeric_columns=schema.get("numeric_columns", []),
        categorical_columns=schema.get("categorical_columns", []),
    )
    if schema.get("columns") is not None and spec.columns != schema["columns"]:
        raise ValueError("Reconstructed Patsy columns differ from the saved training design")
    return spec
