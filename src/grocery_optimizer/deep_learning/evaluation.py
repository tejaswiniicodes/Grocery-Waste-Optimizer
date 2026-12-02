"""Held-out evaluation and compact Unit V diagnostic figures."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score,
)

from .dataset import DatasetPartitions, build_joint_daily_dataset
from .model import DemandSpoilageNetwork


def _demand_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 and np.var(actual) > 0 else None,
    }


def _select_threshold(actual: np.ndarray, probabilities: np.ndarray) -> float:
    """Select event threshold on validation data only; ties favor fewer alerts."""
    if len(actual) == 0 or int(actual.sum()) == 0:
        return 0.5
    candidates = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(actual, probabilities >= threshold, zero_division=0) for threshold in candidates]
    best = max(scores)
    return float(max(threshold for threshold, score in zip(candidates, scores) if score == best))


def _select_unit_threshold(positive_units: np.ndarray, exposure_units: np.ndarray, risk: np.ndarray) -> float:
    positive = positive_units.astype(float)
    negative = np.maximum(exposure_units.astype(float) - positive, 0)
    if positive.sum() == 0:
        return 0.5
    candidates = np.linspace(0.05, 0.95, 91)
    scores: list[float] = []
    for threshold in candidates:
        predicted = risk >= threshold
        tp = float(positive[predicted].sum())
        fp = float(negative[predicted].sum())
        fn = float(positive[~predicted].sum())
        scores.append(2 * tp / max(2 * tp + fp + fn, 1e-12))
    best = max(scores)
    return float(max(threshold for threshold, score in zip(candidates, scores) if score == best))


def _binary_metrics(actual: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    predicted = (probabilities >= threshold).astype(np.int64)
    counts = np.bincount(actual.astype(np.int64), minlength=2)
    return {
        "threshold": float(threshold),
        "positive_count": int(counts[1]), "negative_count": int(counts[0]),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "confusion_matrix_tn_fp_fn_tp": confusion_matrix(actual, predicted, labels=[0, 1]).tolist(),
        "average_precision": float(average_precision_score(actual, probabilities)) if counts[1] > 0 else None,
        "roc_auc": float(roc_auc_score(actual, probabilities)) if counts[1] > 0 and counts[0] > 0 else None,
    }


def _unit_metrics(positive_units: np.ndarray, exposure_units: np.ndarray, risk: np.ndarray,
                  threshold: float) -> dict[str, Any]:
    """Compute per-unit classification metrics with binomial exposure weights."""
    positive = positive_units.astype(float)
    exposure = exposure_units.astype(float)
    negative = np.maximum(exposure - positive, 0)
    predicted_positive = risk >= threshold
    tp = float(positive[predicted_positive].sum())
    fp = float(negative[predicted_positive].sum())
    fn = float(positive[~predicted_positive].sum())
    tn = float(negative[~predicted_positive].sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    labels = np.concatenate([np.ones(len(positive), dtype=np.int8), np.zeros(len(negative), dtype=np.int8)])
    scores = np.concatenate([risk, risk])
    weights = np.concatenate([positive, negative])
    valid = weights > 0
    labels, scores, weights = labels[valid], scores[valid], weights[valid]
    has_positive = bool(positive.sum() > 0)
    has_negative = bool(negative.sum() > 0)
    return {
        "threshold": float(threshold), "positive_unit_count": int(positive.sum()),
        "negative_unit_count": int(negative.sum()), "precision": precision, "recall": recall, "f1": f1,
        "confusion_matrix_tn_fp_fn_tp": [[int(round(tn)), int(round(fp))], [int(round(fn)), int(round(tp))]],
        "average_precision": float(average_precision_score(labels, scores, sample_weight=weights)) if has_positive else None,
        "roc_auc": float(roc_auc_score(labels, scores, sample_weight=weights)) if has_positive and has_negative else None,
    }


def _event_probability(per_unit_risk: np.ndarray, exposure_units: np.ndarray) -> np.ndarray:
    """Convert per-unit risk to any-event probability under independent-unit assumption."""
    risk = np.clip(per_unit_risk.astype(float), 0.0, 1.0 - 1e-12)
    exposure = np.maximum(exposure_units.astype(float), 0.0)
    return -np.expm1(exposure * np.log1p(-risk))


def _plot_evaluation(root: Path, history: pd.DataFrame, actual_demand: np.ndarray, predicted_demand: np.ndarray,
                     actual_spoilage: np.ndarray, event_probability: np.ndarray, threshold: float,
                     metrics: dict[str, Any]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = root / "outputs" / "figures" / "unit5"
    output.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(history.epoch, history.train_loss, marker="o", label="Train")
    ax.plot(history.epoch, history.validation_loss, marker="o", label="Validation")
    ax.set(title="Multi-head training loss", xlabel="Epoch", ylabel="Weighted loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "training_validation_loss.png", dpi=150)
    plt.close(fig)
    paths.append("training_validation_loss.png")

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(actual_demand, predicted_demand, s=10, alpha=0.5, color="#2f7e70")
    bound = max(float(np.max(actual_demand, initial=0)), float(np.max(predicted_demand, initial=0)), 1.0)
    ax.plot([0, bound], [0, bound], linestyle="--", color="#b65045")
    ax.set(title="Test daily latent demand", xlabel="Actual units / 24 h", ylabel="Predicted units / 24 h")
    fig.tight_layout()
    fig.savefig(output / "actual_vs_predicted_demand.png", dpi=150)
    plt.close(fig)
    paths.append("actual_vs_predicted_demand.png")

    cm = np.asarray(metrics["confusion_matrix_tn_fp_fn_tp"], dtype=int).reshape(2, 2)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    image = ax.imshow(cm, cmap="Blues")
    for (row, col), value in np.ndenumerate(cm):
        ax.text(col, row, str(value), ha="center", va="center", color="black")
    ax.set_xticks([0, 1], ["No event", "Event"])
    ax.set_yticks([0, 1], ["No event", "Event"])
    ax.set(xlabel="Predicted", ylabel="Actual", title=f"Test spoilage event (threshold={threshold:.2f})")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output / "spoilage_confusion_matrix.png", dpi=150)
    plt.close(fig)
    paths.append("spoilage_confusion_matrix.png")

    if metrics.get("average_precision") is not None:
        from sklearn.metrics import precision_recall_curve
        precision, recall, _ = precision_recall_curve(actual_spoilage, event_probability)
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.plot(recall, precision, color="#6f4a8e", label=f"AP={metrics['average_precision']:.3f}")
        ax.axhline(float(np.mean(actual_spoilage)), color="#777777", linestyle="--", label="Test prevalence")
        ax.set(xlabel="Recall", ylabel="Precision", title="Test spoilage event precision-recall")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "spoilage_precision_recall.png", dpi=150)
        plt.close(fig)
        paths.append("spoilage_precision_recall.png")
    return [f"outputs/figures/unit5/{path}" for path in paths]


def evaluate_saved_model(project_root: str | Path, partitions: DatasetPartitions | None = None) -> dict[str, Any]:
    """Load the saved state, tune thresholds on validation, report test metrics."""
    import torch

    root = Path(project_root).resolve()
    partitions = partitions or build_joint_daily_dataset(root)
    model_dir = root / "outputs" / "models" / "unit5"
    config = json.loads((model_dir / "model_config.json").read_text(encoding="utf-8"))
    preprocessor = joblib.load(model_dir / "feature_preprocessor.joblib")
    checkpoint = torch.load(model_dir / "demand_spoilage_model.pt", map_location="cpu", weights_only=True)
    model = DemandSpoilageNetwork(int(config["input_features"]), tuple(config["hidden_sizes"]))
    model.load_state_dict(checkpoint)
    model.eval()

    def predict(name: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        frame = partitions.split(name)
        x = preprocessor.transform(frame[partitions.feature_columns]).astype(np.float32)
        with torch.no_grad():
            demand, logits = model(torch.as_tensor(x, dtype=torch.float32))
            demand_units = demand.numpy().reshape(-1) * float(config["target_scale_demand_units"])
            unit_risk = torch.sigmoid(logits).numpy().reshape(-1)
        return frame, demand_units, unit_risk

    train_frame = partitions.split("train")
    validation_frame, validation_demand, validation_unit_risk = predict("validation")
    test_frame, test_demand, test_unit_risk = predict("test")
    validation_exposure = validation_frame.spoilage_exposure_units.to_numpy(dtype=float)
    test_exposure = test_frame.spoilage_exposure_units.to_numpy(dtype=float)
    validation_event_probability = _event_probability(validation_unit_risk, validation_exposure)
    test_event_probability = _event_probability(test_unit_risk, test_exposure)
    event_threshold = _select_threshold(validation_frame.spoilage_target.to_numpy(dtype=np.int64), validation_event_probability)
    unit_threshold = _select_unit_threshold(
        validation_frame.spoilage_units_target.to_numpy(dtype=float), validation_exposure, validation_unit_risk
    )

    demand_by_sku = train_frame.groupby("sku_id").demand_target.mean().to_dict()
    global_demand = float(train_frame.demand_target.mean())
    baseline_demand = np.asarray([demand_by_sku.get(sku, global_demand) for sku in test_frame.sku_id], dtype=float)
    grouped_units = train_frame.groupby("sku_id").agg(
        positive=("spoilage_units_target", "sum"), exposure=("spoilage_exposure_units", "sum")
    )
    grouped_units["risk"] = grouped_units.positive / grouped_units.exposure.replace(0, np.nan)
    global_risk = float(train_frame.spoilage_units_target.sum() / max(train_frame.spoilage_exposure_units.sum(), 1))
    risk_by_sku = grouped_units.risk.fillna(global_risk).to_dict()
    validation_baseline_unit_risk = np.asarray([risk_by_sku.get(sku, global_risk) for sku in validation_frame.sku_id], dtype=float)
    test_baseline_unit_risk = np.asarray([risk_by_sku.get(sku, global_risk) for sku in test_frame.sku_id], dtype=float)
    validation_baseline_event_probability = _event_probability(validation_baseline_unit_risk, validation_exposure)
    test_baseline_event_probability = _event_probability(test_baseline_unit_risk, test_exposure)
    baseline_event_threshold = _select_threshold(validation_frame.spoilage_target.to_numpy(dtype=np.int64), validation_baseline_event_probability)
    baseline_unit_threshold = _select_unit_threshold(
        validation_frame.spoilage_units_target.to_numpy(dtype=float), validation_exposure, validation_baseline_unit_risk
    )

    actual_demand = test_frame.demand_target.to_numpy(dtype=float)
    actual_event = test_frame.spoilage_target.to_numpy(dtype=np.int64)
    actual_positive_units = test_frame.spoilage_units_target.to_numpy(dtype=float)
    model_event_metrics = _binary_metrics(actual_event, test_event_probability, event_threshold)
    baseline_event_metrics = _binary_metrics(actual_event, test_baseline_event_probability, baseline_event_threshold)
    model_unit_metrics = _unit_metrics(actual_positive_units, test_exposure, test_unit_risk, unit_threshold)
    baseline_unit_metrics = _unit_metrics(actual_positive_units, test_exposure, test_baseline_unit_risk, baseline_unit_threshold)
    demand_model_metrics = _demand_metrics(actual_demand, test_demand)
    demand_baseline_metrics = _demand_metrics(actual_demand, baseline_demand)
    classes: dict[str, Any] = {}
    for name in ("train", "validation", "test"):
        subset = partitions.split(name)
        positive_units = int(subset.spoilage_units_target.sum())
        exposure_units = int(subset.spoilage_exposure_units.sum())
        classes[name] = {
            "rows": len(subset), "event_positive_store_sku_days": int(subset.spoilage_target.sum()),
            "event_negative_store_sku_days": int((subset.spoilage_target == 0).sum()),
            "spoilage_positive_units": positive_units, "spoilage_negative_units": exposure_units - positive_units,
        }
    report = {
        "status": "complete", "model": "CPU multi-head PyTorch neural network",
        "architecture": config["architecture"], "target_windows_hours": {"demand": 24, "spoilage": 24},
        "rows": {name: len(partitions.split(name)) for name in ("train", "validation", "test")},
        "spoilage_class_counts": classes,
        "demand": {
            "target": "daily latent units over following 24-hour window (14 configured open hours)",
            "model_test": demand_model_metrics, "per_sku_training_mean_baseline_test": demand_baseline_metrics,
        },
        "spoilage": {
            "target": "per-unit risk from spoilage units / saleable opening units, excluding expired and quarantined disposal",
            "event_probability_conversion": "1 - (1 - per_unit_risk) ** saleable_opening_units, assuming independent units",
            "event_level_model_test": model_event_metrics,
            "event_level_training_per_sku_baseline_test": baseline_event_metrics,
            "per_unit_model_test": model_unit_metrics,
            "per_unit_training_prevalence_baseline_test": baseline_unit_metrics,
            "event_threshold": event_threshold, "per_unit_threshold": unit_threshold,
            "threshold_selection": "maximize validation F1 over thresholds 0.05..0.95; test not used",
        },
        "validation_demand_metrics": _demand_metrics(validation_frame.demand_target.to_numpy(dtype=float), validation_demand),
        "limitations": ["All data and targets are synthetic scenario outputs.", "Per-unit risk is not calibrated or validated as a food-safety probability.", "The daily model is evaluated at store/SKU/day grain and is not directly comparable to the Unit II hourly model."],
    }
    report_dir = root / "reports" / "unit5"
    report_dir.mkdir(parents=True, exist_ok=True)
    predictions = test_frame[["store_id", "sku_id", "decision_ts", "split", "demand_target", "spoilage_target",
                              "spoilage_units_target", "spoilage_exposure_units"]].copy()
    predictions["demand_prediction"] = test_demand
    predictions["demand_baseline_prediction"] = baseline_demand
    predictions["spoilage_unit_risk"] = test_unit_risk
    predictions["spoilage_event_probability"] = test_event_probability
    predictions["expected_spoilage_units"] = test_unit_risk * test_exposure
    predictions["spoilage_event_prediction"] = (test_event_probability >= event_threshold).astype(int)
    predictions.to_parquet(root / "data" / "processed" / "unit5" / "test_predictions.parquet", index=False)
    history = pd.read_csv(report_dir / "training_history.csv")
    figures = _plot_evaluation(root, history, actual_demand, test_demand, actual_event,
                               test_event_probability, event_threshold, model_event_metrics)
    report["figures"] = figures
    (report_dir / "neural_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
