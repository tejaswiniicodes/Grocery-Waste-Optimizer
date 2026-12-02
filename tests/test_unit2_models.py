from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from grocery_optimizer.modelling.data_preparation import _add_real_history
from grocery_optimizer.modelling.evaluation import comparison_row, forecast_metrics
from grocery_optimizer.modelling.sklearn_models import (
    chronological_date_folds, make_ridge_pipeline,
)
from grocery_optimizer.modelling.statistical_models import fit_poisson_glm


def test_metric_calculation_and_zero_denominator_wape():
    metrics = forecast_metrics([0, 2, 4], [1, 2, 3])
    assert metrics["mae"] == pytest.approx(2 / 3)
    assert metrics["wape_percent"] == pytest.approx(100 / 3)
    assert forecast_metrics([0, 0], [1, 2])["wape_percent"] is None
    comparison = comparison_row("track", "validation", "ols", [0, 1], [-2, 1], count_target=True)
    assert comparison["negative_raw_predictions"] == 1
    assert comparison["mae_operational_clipped"] == pytest.approx(0.0)


def test_poisson_glm_rejects_fractional_normalized_target_before_fit():
    frame = pd.DataFrame({
        "demand_target": [0.1, 1.5, 2.0],
        "markdown_fraction": [0.0, 0.1, 0.2],
        "x": [1.0, 2.0, 3.0],
        "category": ["A", "A", "B"],
    })
    with pytest.raises(ValueError, match="nonnegative integer"):
        fit_poisson_glm(frame, "demand_target ~ markdown_fraction + x + C(category)", numeric_columns=["markdown_fraction", "x"], categorical_columns=["category"])


def test_ridge_pipeline_fits_preprocessing_on_train_and_ignores_unknown_category():
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0], "category": ["A", "B", "A"]})
    target = pd.Series([1.0, 2.0, 3.0])
    model = make_ridge_pipeline(["x"], ["category"], alpha=1.0)
    model.fit(train, target)
    validation = pd.DataFrame({"x": [4.0], "category": ["UNSEEN"]})
    assert np.isfinite(model.predict(validation)).all()
    encoder = model.named_steps["preprocess"].named_transformers_["categorical"].named_steps["onehot"]
    assert "UNSEEN" not in encoder.categories_[0]


def test_chronological_folds_keep_each_date_whole_and_ordered():
    frame = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=20).repeat(3), "row": range(60)})
    folds = list(chronological_date_folds(frame, date_column="date", n_splits=3))
    assert len(folds) == 3
    for train_idx, validation_idx in folds:
        train_dates = set(frame.iloc[train_idx].date)
        validation_dates = set(frame.iloc[validation_idx].date)
        assert train_dates.isdisjoint(validation_dates)
        assert max(train_dates) < min(validation_dates)
        assert all((frame.date == date).sum() == 3 for date in validation_dates)


def test_real_sales_lags_mask_stockout_values_before_the_next_hour():
    frame = pd.DataFrame({
        "city_id": [0] * 4, "store_id": [1] * 4, "product_id": [9] * 4,
        "dt": ["2024-01-01"] * 4, "hour": [8, 9, 10, 11],
        "normalized_hourly_sale": [1.0, 99.0, 3.0, 4.0],
        "hours_stock_status": [0, 1, 0, 0], "discount": [1.0] * 4,
        "avg_temperature": [20.0] * 4, "precpt": [0.0] * 4,
        "origin": ["real_world_freshretailnet_train"] * 4, "split": ["train"] * 4,
    })
    result = _add_real_history(frame)
    assert pd.isna(result.loc[2, "lag_sales_1h"])
    assert result.loc[3, "lag_sales_1h"] == 3.0
    assert result.loc[2, "normalized_hourly_sale"] == 3.0
