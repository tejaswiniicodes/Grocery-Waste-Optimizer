"""Train-only sparse preprocessing pipelines and chronological tuning helpers."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def make_ridge_pipeline(numeric_columns, categorical_columns, *, alpha: float = 1.0) -> Pipeline:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    preprocess = ColumnTransformer(
        [("numeric", numeric, list(numeric_columns)), ("categorical", categorical, list(categorical_columns))],
        remainder="drop", sparse_threshold=1.0,
    )
    return Pipeline([("preprocess", preprocess), ("model", Ridge(alpha=alpha, solver="lsqr"))])


def make_hist_gradient_pipeline(numeric_columns, categorical_columns, *, max_leaf_nodes: int = 15) -> Pipeline:
    """Use native categorical splits; dense design stays low width and bounded."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)),
    ])
    preprocess = ColumnTransformer(
        [("numeric", numeric, list(numeric_columns)), ("categorical", categorical, list(categorical_columns))],
        remainder="drop", sparse_threshold=0,
    )
    categorical_indices = list(range(len(numeric_columns), len(numeric_columns) + len(categorical_columns)))
    model = HistGradientBoostingRegressor(
        max_iter=90, learning_rate=0.08, max_leaf_nodes=max_leaf_nodes,
        l2_regularization=1.0, categorical_features=categorical_indices,
        early_stopping=False, random_state=42,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def chronological_date_folds(frame: pd.DataFrame, *, date_column: str, n_splits: int = 3) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expanding windows whose boundaries are whole dates."""
    date_values = pd.to_datetime(frame[date_column]).dt.strftime("%Y-%m-%d")
    dates = np.array(sorted(date_values.dropna().unique()))
    if len(dates) < n_splits + 2:
        raise ValueError(f"Need at least {n_splits + 2} unique dates, found {len(dates)}")
    validation_width = max(1, len(dates) // (n_splits + 2))
    first_validation = len(dates) - n_splits * validation_width
    values = date_values.to_numpy()
    for fold in range(n_splits):
        train_stop = first_validation + fold * validation_width
        validation_stop = min(len(dates), train_stop + validation_width)
        train_dates = dates[:train_stop]
        validation_dates = dates[train_stop:validation_stop]
        train_mask = np.isin(values, train_dates)
        validation_mask = np.isin(values, validation_dates)
        if train_mask.any() and validation_mask.any():
            yield np.flatnonzero(train_mask), np.flatnonzero(validation_mask)


def tune_ridge_chronologically(train_frame: pd.DataFrame, target: str, numeric_columns, categorical_columns, *, date_column: str, alphas=(0.1, 1.0, 10.0)):
    """Select Ridge strength using only expanding date blocks inside training data."""
    folds = list(chronological_date_folds(train_frame, date_column=date_column, n_splits=3))
    scores: list[dict[str, float]] = []
    for alpha in alphas:
        fold_mae = []
        for train_idx, validation_idx in folds:
            fold_train, fold_validation = train_frame.iloc[train_idx], train_frame.iloc[validation_idx]
            model = make_ridge_pipeline(numeric_columns, categorical_columns, alpha=float(alpha))
            model.fit(fold_train, fold_train[target])
            prediction = np.maximum(model.predict(fold_validation), 0)
            fold_mae.append(float(np.mean(np.abs(fold_validation[target].to_numpy(dtype=float) - prediction))))
        scores.append({"alpha": float(alpha), "mean_fold_operational_mae": float(np.mean(fold_mae)), "folds": len(fold_mae)})
    best = min(scores, key=lambda row: row["mean_fold_operational_mae"])
    return float(best["alpha"]), scores
