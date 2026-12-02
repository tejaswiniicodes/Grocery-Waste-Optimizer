"""JSON-serializable synthetic hourly demand interface for later API integration."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import pandas as pd
import statsmodels.api as sm

from .data_preparation import ALLOWED_MARKDOWNS, SYNTHETIC_CATEGORICAL, SYNTHETIC_NUMERIC
from .design_matrix import rebuild_patsy_design


def _project_root(project_root: str | Path | None = None) -> Path:
    if project_root is not None:
        return Path(project_root).resolve()
    return Path(__file__).resolve().parents[3]


@lru_cache(maxsize=4)
def _bundle(project_root: str | Path | None = None) -> dict[str, Any]:
    path = _project_root(project_root) / "outputs/models/unit2/synthetic_demand/best_model.json"
    if not path.exists():
        raise FileNotFoundError(f"Trained synthetic demand model is missing: {path}")
    bundle = json.loads(path.read_text(encoding="utf-8"))
    if bundle["model_kind"] == "sklearn":
        bundle["model"] = joblib.load(bundle["artifact"])
    elif bundle["model_kind"] == "statsmodels_patsy":
        bundle["model"] = sm.load(bundle["artifact"])
        schema = json.loads(Path(bundle["patsy_design_schema"]).read_text(encoding="utf-8"))
        reference = pd.read_parquet(bundle["patsy_training_reference"])
        bundle["design_spec"] = rebuild_patsy_design(bundle["formula"], reference, schema)
    else:
        raise ValueError(f"Unsupported saved model kind: {bundle['model_kind']}")
    return bundle


def _row(features: Mapping[str, Any], feature_columns: list[str]) -> pd.DataFrame:
    values = dict(features)
    if "remaining_hours_min" not in values and "remaining_hours_model" in values:
        values["remaining_hours_min"] = values["remaining_hours_model"]
    for column in SYNTHETIC_NUMERIC:
        values.setdefault(column, None)
    for column in SYNTHETIC_CATEGORICAL:
        values.setdefault(column, "__MISSING__")
    return pd.DataFrame([{column: values.get(column) for column in feature_columns}])


def _urgency_bin(remaining_hours: Any) -> str:
    try:
        value = float(remaining_hours)
    except (TypeError, ValueError):
        return "unknown"
    if value <= 24:
        return "0_24h"
    if value <= 48:
        return "24_48h"
    if value <= 72:
        return "48_72h"
    return "over_72h"


def _support_result(bundle: dict[str, Any], features: Mapping[str, Any], markdown: float) -> dict[str, Any]:
    category = str(features.get("category", "__MISSING__"))
    urgency = _urgency_bin(features.get("remaining_hours_min", features.get("remaining_hours_model")))
    key = f"{category}|{urgency}|{markdown:.2f}"
    support = bundle.get("support_counts", {}).get(key, 0)
    low, high = bundle.get("observed_markdown_range", [None, None])
    outside_range = low is None or markdown < float(low) - 1e-9 or markdown > float(high) + 1e-9
    known_categories = set(bundle.get("supported_categories", []))
    unknown_category = category not in known_categories
    unknown_store = str(features.get("store_id", "__MISSING__")) not in set(bundle.get("supported_stores", []))
    unknown_sku = str(features.get("sku_id", "__MISSING__")) not in set(bundle.get("supported_skus", []))
    outside_numeric_ranges: list[str] = []
    for feature, bounds in bundle.get("numeric_ranges", {}).items():
        value = features.get(feature)
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if numeric < float(bounds[0]) or numeric > float(bounds[1]):
            outside_numeric_ranges.append(feature)
    warnings: list[str] = []
    if support == 0:
        warnings.append("This category × expiry-urgency × markdown combination had no training rows.")
    if outside_range:
        warnings.append("This markdown is outside the overall training markdown range.")
    if unknown_category:
        warnings.append("This product category was not observed in synthetic training data.")
    if unknown_store:
        warnings.append("This store identifier was not observed in synthetic training data.")
    if unknown_sku:
        warnings.append("This SKU identifier was not observed in synthetic training data.")
    if outside_numeric_ranges:
        warnings.append("These numeric features are outside their training ranges: " + ", ".join(outside_numeric_ranges) + ".")
    return {
        "training_support_rows": int(support),
        "supported": bool(support > 0 and not outside_range and not unknown_category and not unknown_store and not unknown_sku and not outside_numeric_ranges),
        "outside_overall_training_markdown_range": bool(outside_range),
        "unknown_category": bool(unknown_category),
        "unknown_store": bool(unknown_store),
        "unknown_sku": bool(unknown_sku),
        "outside_numeric_ranges": outside_numeric_ranges,
        "support_warning": " ".join(warnings) if warnings else None,
    }


def _predict(bundle: dict[str, Any], features: Mapping[str, Any], markdown: float) -> tuple[float, dict[str, Any]]:
    row_values = dict(features)
    row_values["markdown_fraction"] = float(markdown)
    if row_values.get("list_price_inr") is not None:
        row_values["selling_price_inr"] = float(row_values["list_price_inr"]) * (1.0 - float(markdown))
    frame = _row(row_values, bundle["feature_columns"])
    if bundle["model_kind"] == "statsmodels_patsy":
        design = bundle["design_spec"].transform(frame)
        raw = float(bundle["model"].predict(design)[0])
    else:
        raw = float(bundle["model"].predict(frame)[0])
    support = _support_result(bundle, row_values, float(markdown))
    return max(0.0, raw), support


def predict_demand(features: Mapping[str, Any], *, project_root: str | Path | None = None) -> dict[str, Any]:
    """Predict nonnegative fractional hourly demand from a decision-time row."""
    bundle = _bundle(project_root)
    markdown = float(features.get("markdown_fraction", 0.0))
    if not 0.0 <= markdown < 1.0:
        raise ValueError("markdown_fraction must be in [0, 1)")
    predicted, support = _predict(bundle, features, markdown)
    list_price = features.get("list_price_inr")
    return {
        "predicted_hourly_demand": float(predicted),
        "model_id": bundle["model_id"],
        "model_version": bundle["model_version"],
        "prediction_horizon": "1 hour",
        "target": "synthetic latent integer demand; forecast is an expected fractional count",
        "estimate_type": "simulation-based model estimate; not a validated causal counterfactual",
        "markdown_fraction": markdown,
        "candidate_selling_price_inr": float(list_price) * (1 - markdown) if list_price is not None else None,
        **support,
    }


def predict_candidate_demands(
    features: Mapping[str, Any],
    markdown_actions: Sequence[float] = ALLOWED_MARKDOWNS,
    *,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Compare permitted markdowns using only the supplied decision-time context."""
    actions = [float(action) for action in markdown_actions]
    for action in actions:
        if not any(abs(action - permitted) < 1e-9 for permitted in ALLOWED_MARKDOWNS):
            raise ValueError(f"Unsupported markdown action {action}; allowed values are {list(ALLOWED_MARKDOWNS)}")
    bundle = _bundle(project_root)
    start_hour = int(features.get("hour", 8))
    open_hours = list(range(max(8, start_hour), 22))
    if not open_hours:
        raise ValueError("No open selling hours remain at this decision time")
    list_price = features.get("list_price_inr")
    remaining = features.get("remaining_hours_min", features.get("remaining_hours_model"))
    candidates = []
    for action in actions:
        hourly: list[dict[str, Any]] = []
        for hour in open_hours:
            row = dict(features)
            row["hour"] = hour
            if remaining is not None:
                try:
                    row["remaining_hours_min"] = max(0.0, float(remaining) - (hour - start_hour))
                except (TypeError, ValueError):
                    pass
            demand, support = _predict(bundle, row, action)
            hourly.append({"hour": int(hour), "predicted_demand": float(demand), "supported": support["supported"]})
        support = _support_result(bundle, features, action)
        candidates.append({
            "markdown_fraction": action,
            "candidate_selling_price_inr": float(list_price) * (1 - action) if list_price is not None else None,
            "predicted_remaining_open_hours_demand": float(sum(item["predicted_demand"] for item in hourly)),
            "hourly_predictions": hourly,
            **support,
        })
    return {
        "model_id": bundle["model_id"],
        "model_version": bundle["model_version"],
        "prediction_horizon": f"remaining open hours, {len(open_hours)} one-hour forecasts",
        "aggregation_method": "sum hourly estimates from current hour through 21; decision-time lags, weather, footfall and inventory context are held fixed; remaining shelf life counts down by forecast hour",
        "estimate_type": "simulation-based model estimates; not validated causal counterfactuals",
        "candidates": candidates,
    }

