"""Computed, source-separated Unit II summaries and figures."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import probplot


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_eda(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root)
    training = root / "data/processed/unit2/training_data"
    figures = root / "outputs/figures/unit2"
    figures.mkdir(parents=True, exist_ok=True)
    synthetic = pd.read_parquet(training / "synthetic_hourly_open.parquet")
    synthetic = synthetic.loc[synthetic.split.eq("train")].copy()
    real_all = pd.read_parquet(training / "real_freshretailnet_train.parquet")
    real_train = real_all.loc[real_all.split.eq("train")].copy()
    real_available = real_train.loc[real_train.is_fully_available].copy()

    summary = {
        "eda_rows": {"synthetic_hourly_train_open": int(len(synthetic)), "freshretailnet_train_all": int(len(real_train)), "freshretailnet_train_fully_available": int(len(real_available))},
        "synthetic_demand_target": {
            "count": int(synthetic.demand_target.count()), "mean": float(synthetic.demand_target.mean()),
            "std": float(synthetic.demand_target.std()), "median": float(synthetic.demand_target.median()),
            "min": int(synthetic.demand_target.min()), "max": int(synthetic.demand_target.max()),
            "zero_fraction": float(synthetic.demand_target.eq(0).mean()),
        },
        "synthetic_markdown_fraction": {
            "mean": float(synthetic.markdown_fraction.mean()), "min": float(synthetic.markdown_fraction.min()),
            "max": float(synthetic.markdown_fraction.max()),
            "distinct_values": sorted(float(value) for value in synthetic.markdown_fraction.dropna().unique()),
        },
        "synthetic_remaining_hours": {
            "missing": int(synthetic.remaining_hours_min.isna().sum()),
            "median": float(synthetic.remaining_hours_min.median()),
            "range": [float(synthetic.remaining_hours_min.min()), float(synthetic.remaining_hours_min.max())],
        },
        "synthetic_stockout_target_audit_fraction": float(synthetic.stockout_target_audit.mean()),
        "real_world_train_target": {
            "normalized_sale_count": int(real_available.normalized_hourly_sale.count()),
            "mean": float(real_available.normalized_hourly_sale.mean()),
            "std": float(real_available.normalized_hourly_sale.std()),
            "min": float(real_available.normalized_hourly_sale.min()),
            "max": float(real_available.normalized_hourly_sale.max()),
            "out_of_stock_rows_excluded_from_primary_analysis": int(real_train.stockout_censored.sum()),
            "stockout_coverage_percent": float(real_train.stockout_censored.mean() * 100),
        },
        "interpretation": "Descriptive associations only. Normalized observed sales are not latent demand; markdown correlations do not identify causal price effects.",
    }
    (root / "reports/unit2/eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    counts = synthetic.demand_target.value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values, color="#2a788e")
    ax.set_yscale("log")
    ax.set(title="Synthetic hourly latent demand: open hours, train dates", xlabel="Demand units", ylabel="Intervals (log scale)")
    _save(fig, figures / "eda_synthetic_target_distribution.png")

    hourly = synthetic.groupby("hour").demand_target.mean()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(hourly.index, hourly.values, marker="o", color="#287c8e")
    ax.set(title="Mean synthetic demand by open hour (training partition)", xlabel="Hour of day", ylabel="Mean integer demand")
    ax.set_xticks(hourly.index)
    _save(fig, figures / "eda_demand_by_hour.png")

    daily = synthetic.assign(date=pd.to_datetime(synthetic.decision_ts).dt.date).groupby("date").demand_target.sum()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(daily.index.astype(str), daily.values, color="#21918c", linewidth=1.3)
    ax.set(title="Daily synthetic demand summed across open-hour rows (training partition)", xlabel="Date", ylabel="Demand units across stores and products")
    ax.tick_params(axis="x", rotation=45)
    _save(fig, figures / "eda_daily_demand_pattern.png")

    by_category = synthetic.groupby("category", observed=True).demand_target.agg(["mean", "count"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(by_category.index.astype(str), by_category["mean"], color="#5ec962")
    ax.set(title="Synthetic demand by category (training partition)", xlabel="Mean demand per open hour", ylabel="Product category")
    _save(fig, figures / "eda_demand_by_category.png")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    markdown_counts = synthetic.markdown_fraction.value_counts().sort_index()
    ax.bar([f"{x:.0%}" for x in markdown_counts.index], markdown_counts.values, color="#414487")
    ax.set(title="Synthetic markdown observations (training partition)", xlabel="Markdown fraction", ylabel="Rows")
    _save(fig, figures / "eda_markdown_distribution.png")

    grouped = synthetic.groupby("markdown_fraction", as_index=False).agg(mean_demand=("demand_target", "mean"), rows=("demand_target", "size"))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(grouped.markdown_fraction * 100, grouped.mean_demand, marker="o", color="#35b779")
    for row in grouped.itertuples():
        ax.annotate(f"n={row.rows:,}", (row.markdown_fraction * 100, row.mean_demand), xytext=(4, 5), textcoords="offset points", fontsize=8)
    ax.set(title="Observed markdown and synthetic demand (association only)", xlabel="Markdown (%)", ylabel="Mean demand")
    _save(fig, figures / "eda_demand_vs_markdown.png")

    urgency = synthetic.groupby("expiry_urgency_bin", observed=True).demand_target.agg(["mean", "count"])
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.bar(urgency.index.astype(str), urgency["mean"], color="#fde725")
    ax.set(title="Demand by remaining shelf-life band (training partition)", xlabel="Time to earliest eligible expiry", ylabel="Mean demand")
    _save(fig, figures / "eda_demand_vs_expiry_urgency.png")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    remaining = synthetic.remaining_hours_min.dropna()
    ax.hist(remaining, bins=35, color="#5ec962")
    ax.set(title="Remaining shelf-life distribution (training partition)", xlabel="Hours to earliest eligible expiry", ylabel="Open-hour rows")
    _save(fig, figures / "eda_remaining_shelf_life_distribution.png")

    footfall = synthetic.dropna(subset=["lag_footfall_1h"]).copy()
    if not footfall.empty:
        footfall["footfall_quantile"] = pd.qcut(footfall.lag_footfall_1h, q=min(8, max(2, footfall.lag_footfall_1h.nunique())), duplicates="drop")
        binned = footfall.groupby("footfall_quantile", observed=True).agg(footfall=("lag_footfall_1h", "mean"), demand=("demand_target", "mean"))
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        ax.plot(binned.footfall, binned.demand, marker="o", color="#440154")
        ax.set(title="Lagged footfall and demand (descriptive bins)", xlabel="Mean lagged footfall", ylabel="Mean demand")
        _save(fig, figures / "eda_lagged_footfall_vs_demand.png")

    stockout_counts = synthetic.stockout_target_audit.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.bar(["No stockout", "Stockout label"], [int(stockout_counts.get(0, 0)), int(stockout_counts.get(1, 0))], color=["#21918c", "#d1495b"])
    ax.set(title="Future stockout labels in training rows (audit only)", ylabel="Intervals")
    _save(fig, figures / "eda_stockout_label_frequency.png")

    missing = synthetic[[
        "lag_sales_1h", "lag_sales_24h", "rolling_mean_sales_7d", "remaining_hours_min",
        "lag_footfall_1h", "lag_footfall_24h", "lagged_ambient_temp_c", "lagged_rain_mm",
    ]].isna().mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(missing.index, missing.values * 100, color="#31688e")
    ax.set(title="Missing predictor values before train-fitted imputation", xlabel="Missing rows (%)", ylabel="Feature")
    _save(fig, figures / "eda_synthetic_missingness.png")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(["Zero demand", "Positive demand"], [summary["synthetic_demand_target"]["zero_fraction"], 1 - summary["synthetic_demand_target"]["zero_fraction"]], color=["#3b528b", "#5ec962"])
    ax.set(title="Zero demand frequency in synthetic open hours", ylabel="Share of intervals", ylim=(0, 1))
    _save(fig, figures / "eda_zero_demand_frequency.png")

    fig, ax = plt.subplots(figsize=(7, 4.0))
    labels = ["Fully available", "Stockout censored"]
    values = [int(real_train.is_fully_available.sum()), int(real_train.stockout_censored.sum())]
    ax.bar(labels, values, color=["#21918c", "#d1495b"])
    ax.set(title="FreshRetailNet train-sample availability", ylabel="Hourly observations")
    _save(fig, figures / "eda_freshretailnet_stockout_coverage.png")

    tables = [
        synthetic.groupby("category", observed=True).agg(rows=("demand_target", "size"), mean_demand=("demand_target", "mean"), zero_fraction=("demand_target", lambda s: float(s.eq(0).mean()))).reset_index(),
    ]
    tables[0].to_csv(root / "reports/unit2/eda_by_category.csv", index=False)
    pd.DataFrame([summary["synthetic_demand_target"], summary["real_world_train_target"]], index=["synthetic_open_hour_demand", "freshretailnet_normalized_sales"]).to_csv(root / "reports/unit2/eda_target_summary.csv")
    return summary


def write_model_figures(
    project_root: str | Path,
    *,
    validation_metrics: pd.DataFrame,
    synthetic_validation: pd.DataFrame,
    synthetic_actual: np.ndarray,
    synthetic_predicted: np.ndarray,
    real_validation: pd.DataFrame,
    real_actual: np.ndarray,
    real_predicted: np.ndarray,
    ols_residuals: np.ndarray,
    poisson_raw_predictions: np.ndarray,
    urgency_prediction_table: pd.DataFrame,
    candidate_curve: pd.DataFrame,
) -> None:
    root = Path(project_root)
    figures = root / "outputs/figures/unit2"
    for metric, filename, title in [
        ("mae_operational_clipped", "model_mae_comparison_validation.png", "Validation MAE by model (lower is better)"),
        ("rmse_operational_clipped", "model_rmse_comparison_validation.png", "Validation RMSE by model (lower is better)"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 5))
        plot_data = validation_metrics.sort_values(metric)
        labels = plot_data.track + ": " + plot_data.model
        ax.barh(labels, plot_data[metric], color=["#287c8e" if x == "synthetic_demand" else "#5b8e7d" for x in plot_data.track])
        ax.set(title=title, xlabel=metric.replace("_", " "))
        _save(fig, figures / filename)

    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.scatter(synthetic_actual, np.maximum(synthetic_predicted, 0), s=8, alpha=.18, color="#287c8e")
    maximum = max(float(np.max(synthetic_actual)), float(np.max(synthetic_predicted)), 1.0)
    ax.plot([0, maximum], [0, maximum], "--", color="black", linewidth=1)
    ax.set(title="Synthetic validation: actual vs selected forecast", xlabel="Latent demand target (units)", ylabel="Operational forecast (units)")
    _save(fig, figures / "synthetic_actual_vs_predicted.png")

    daily = synthetic_validation.assign(
        actual=synthetic_actual,
        predicted=np.maximum(synthetic_predicted, 0),
        date=pd.to_datetime(synthetic_validation.decision_ts).dt.date,
    ).groupby("date").agg(actual=("actual", "sum"), predicted=("predicted", "sum"))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(daily.index.astype(str), daily.actual, label="Actual", color="#440154")
    ax.plot(daily.index.astype(str), daily.predicted, label="Forecast", color="#21918c")
    ax.set(title="Synthetic validation daily open-hour demand", xlabel="Date", ylabel="Demand units summed across scored rows")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    _save(fig, figures / "synthetic_daily_validation_forecast.png")

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fitted = real_actual - ols_residuals
    axes[0, 0].scatter(fitted, real_actual, s=7, alpha=.18)
    axes[0, 0].set(title="Real benchmark: actual vs fitted", xlabel="OLS fitted normalized sales", ylabel="Observed normalized sales")
    axes[0, 1].scatter(fitted, ols_residuals, s=7, alpha=.18)
    axes[0, 1].axhline(0, color="black", linewidth=1)
    axes[0, 1].set(title="Residual vs fitted", xlabel="OLS fitted normalized sales", ylabel="Residual")
    axes[1, 0].hist(ols_residuals, bins=45, color="#31688e")
    axes[1, 0].set(title="Validation residual distribution", xlabel="Observed − fitted", ylabel="Rows")
    qq = probplot(ols_residuals, dist="norm", fit=False)
    axes[1, 1].scatter(qq[0], qq[1], s=7, alpha=.2)
    axes[1, 1].set(title="Validation residual Q-Q plot", xlabel="Normal theoretical quantiles", ylabel="Residual quantiles")
    _save(fig, figures / "real_ols_residual_analysis.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].hist(poisson_raw_predictions, bins=50, color="#5ec962")
    axes[0].set(title="Poisson validation fitted mean", xlabel="Expected synthetic demand", ylabel="Rows")
    axes[1].scatter(np.maximum(synthetic_actual, 0), np.maximum(poisson_raw_predictions, 0), s=7, alpha=.16, color="#440154")
    axes[1].set(title="Poisson: actual vs fitted", xlabel="Synthetic latent demand", ylabel="Poisson expected count")
    _save(fig, figures / "synthetic_poisson_diagnostics.png")

    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    for urgency, group in urgency_prediction_table.groupby("expiry_urgency_bin", observed=True):
        ax.plot(group.markdown_fraction * 100, group.predicted_count, marker="o", label=str(urgency))
    ax.set(title="Poisson predictions by markdown and expiry urgency", xlabel="Markdown (%)", ylabel="Model expected count")
    ax.legend(title="Remaining shelf life")
    _save(fig, figures / "synthetic_markdown_expiry_interaction.png")

    if not candidate_curve.empty:
        fig, ax = plt.subplots(figsize=(7.3, 4.5))
        ax.plot(candidate_curve.markdown_fraction * 100, candidate_curve.predicted_remaining_open_hours_demand, marker="o", color="#35b779")
        for row in candidate_curve.itertuples():
            if not row.supported:
                ax.annotate("outside support", (row.markdown_fraction * 100, row.predicted_remaining_open_hours_demand), fontsize=7, rotation=20)
        ax.set(title="Candidate markdown demand curve (model estimate)", xlabel="Candidate markdown (%)", ylabel="Predicted demand across remaining open hours")
        _save(fig, figures / "candidate_markdown_demand_curve.png")

    errors = pd.DataFrame({"category": synthetic_validation.category.astype(str), "absolute_error": np.abs(synthetic_actual - np.maximum(synthetic_predicted, 0))})
    by_category = errors.groupby("category").absolute_error.mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(by_category.index, by_category.values, color="#2a788e")
    ax.set(title="Synthetic validation absolute error by category", xlabel="MAE (units)", ylabel="Category")
    _save(fig, figures / "synthetic_error_by_category.png")

    real_labels = real_validation.first_category_id.astype(str)
    real_error = pd.DataFrame({"category": real_labels.to_numpy(), "absolute_error": np.abs(real_actual - np.maximum(real_predicted, 0))})
    by_real_category = real_error.groupby("category").absolute_error.mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(by_real_category.index, by_real_category.values, color="#5b8e7d")
    ax.set(title="FreshRetailNet normalized-sales error by first category", xlabel="MAE (normalized units)", ylabel="First category ID")
    _save(fig, figures / "real_error_by_category.png")
