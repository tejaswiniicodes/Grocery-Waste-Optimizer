from __future__ import annotations

import numpy as np
import pandas as pd

from grocery_optimizer.modelling.design_matrix import fit_patsy_design, rebuild_patsy_design


def _frame(rows=80):
    rng = np.random.default_rng(42)
    category = np.where(np.arange(rows) % 2, "Bakery", "Dairy")
    remaining = 12 + np.arange(rows) % 80
    markdown = (np.arange(rows) % 3) * 0.1
    return pd.DataFrame({
        "demand_target": rng.poisson(1.1, rows),
        "markdown_fraction": markdown,
        "remaining_hours_model": remaining.astype(float),
        "category": category,
        "store_id": np.where(np.arange(rows) % 2, "S1", "S2"),
        "sku_id": np.where(np.arange(rows) % 2, "A", "B"),
        "day_of_week": np.arange(rows) % 7,
        "hour": 8 + np.arange(rows) % 14,
        "lag_sales_1h": rng.uniform(0, 3, rows),
    })


def test_patsy_intercept_categorical_and_expiry_interaction_columns():
    frame = _frame()
    formula = "demand_target ~ markdown_fraction * remaining_hours_model + C(category) + C(day_of_week) + C(hour) + C(store_id) + lag_sales_1h"
    spec, matrix, target = fit_patsy_design(
        frame, formula,
        numeric_columns=["markdown_fraction", "remaining_hours_model", "day_of_week", "hour", "lag_sales_1h"],
        categorical_columns=["category", "store_id"],
    )
    assert len(target) == len(frame)
    assert "Intercept" in matrix
    assert any("C(category)" in column for column in matrix)
    assert "markdown_fraction:remaining_hours_model" in matrix
    assert matrix.shape == (80, len(spec.columns))


def test_unseen_categories_map_to_training_mode_and_keep_design_columns():
    frame = _frame()
    formula = "demand_target ~ markdown_fraction * remaining_hours_model + C(category) + C(store_id) + lag_sales_1h"
    spec, _, _ = fit_patsy_design(
        frame, formula,
        numeric_columns=["markdown_fraction", "remaining_hours_model", "lag_sales_1h"],
        categorical_columns=["category", "store_id"],
    )
    validation = frame.iloc[:5].copy()
    validation["category"] = "NewCategory"
    matrix, audit = spec.transform(validation, return_audit=True)
    assert list(matrix.columns) == spec.columns
    assert audit["category"] == 5
    assert np.isfinite(matrix.to_numpy()).all()


def test_patsy_design_rebuild_uses_reference_training_rows():
    frame = _frame()
    formula = "demand_target ~ markdown_fraction * remaining_hours_model + C(category) + lag_sales_1h"
    numeric = ["markdown_fraction", "remaining_hours_model", "lag_sales_1h"]
    categorical = ["category"]
    spec, _, _ = fit_patsy_design(frame, formula, numeric_columns=numeric, categorical_columns=categorical)
    rebuilt = rebuild_patsy_design(
        formula, frame,
        {**spec.to_dict(), "numeric_columns": numeric, "categorical_columns": categorical},
    )
    assert rebuilt.columns == spec.columns
    pd.testing.assert_frame_equal(rebuilt.transform(frame.head()), spec.transform(frame.head()))
