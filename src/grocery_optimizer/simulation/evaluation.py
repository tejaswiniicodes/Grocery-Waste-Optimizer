"""Paired metrics, seed uncertainty, and JSON-safe evaluation tables."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


METRICS = [
    "physical_waste_units", "revenue_inr", "net_contribution_inr", "lost_demand_units",
    "stockout_frequency_rate", "average_markdown_fraction", "supported_recommendation_rate",
    "fallback_rate", "average_optimization_seconds", "closing_physical_units",
]


def compare_policies(bundle: dict[str, Any]) -> dict[str, pd.DataFrame]:
    summaries = bundle["summaries"].copy()
    if summaries.empty:
        raise ValueError("no run summaries are available to compare")
    rows: list[dict[str, Any]] = []
    for (scenario, seed), group in summaries.groupby(["scenario", "seed"], sort=True):
        by_policy = {str(row["policy"]): row for row in group.to_dict("records")}
        if not {"baseline", "optimized"}.issubset(by_policy):
            continue
        base, opt = by_policy["baseline"], by_policy["optimized"]
        row: dict[str, Any] = {"scenario": scenario, "seed": int(seed)}
        for metric in METRICS:
            base_value = base.get(metric)
            opt_value = opt.get(metric)
            row[f"baseline_{metric}"] = base_value
            row[f"optimized_{metric}"] = opt_value
            if pd.notna(base_value) and pd.notna(opt_value):
                difference = float(opt_value) - float(base_value)
                row[f"optimized_minus_baseline_{metric}"] = difference
                if metric == "physical_waste_units":
                    row["waste_reduction_percent"] = ((float(base_value) - float(opt_value)) / float(base_value) * 100.0) if float(base_value) > 0 else np.nan
                elif metric == "net_contribution_inr":
                    row["profit_improvement_percent_of_positive_baseline"] = (difference / float(base_value) * 100.0) if float(base_value) > 0 else np.nan
        rows.append(row)
    paired = pd.DataFrame(rows)
    aggregation_rows: list[dict[str, Any]] = []
    if not paired.empty:
        for scenario, group in paired.groupby("scenario", sort=True):
            for column in [c for c in paired.columns if c not in {"scenario", "seed"}]:
                values = pd.to_numeric(group[column], errors="coerce").dropna()
                aggregation_rows.append({
                    "scenario": scenario,
                    "measure": column,
                    "mean": float(values.mean()) if len(values) else np.nan,
                    "median": float(values.median()) if len(values) else np.nan,
                    "std_seed": float(values.std(ddof=1)) if len(values) > 1 else 0.0 if len(values) == 1 else np.nan,
                    "n_seeds": int(len(values)),
                })
    scenario_stats = pd.DataFrame(aggregation_rows)
    category = pd.DataFrame()
    sku = pd.DataFrame()
    if not bundle["daily"].empty:
        category = bundle["daily"].groupby(["scenario", "seed", "policy", "category"], as_index=False).agg(
            received_units=("received_units", "sum"), sold_units=("sold_units", "sum"),
            latent_demand_units=("latent_demand_units", "sum"), lost_demand_units=("lost_demand_units", "sum"),
            physical_waste_units=("physical_waste_units", "sum"), revenue_inr=("revenue_inr", "sum"),
            closing_inventory_value_inr=("closing_inventory_value_inr", "last"),
            closing_physical_units=("closing_physical_units", "last"), stockout_hours=("stockout_hours", "sum"),
        )
        sku = bundle["daily"].groupby(["scenario", "seed", "policy", "store_id", "sku_id"], as_index=False).agg(
            received_units=("received_units", "sum"), sold_units=("sold_units", "sum"),
            latent_demand_units=("latent_demand_units", "sum"), lost_demand_units=("lost_demand_units", "sum"),
            physical_waste_units=("physical_waste_units", "sum"), revenue_inr=("revenue_inr", "sum"),
            closing_inventory_value_inr=("closing_inventory_value_inr", "last"),
            closing_physical_units=("closing_physical_units", "last"), stockout_hours=("stockout_hours", "sum"),
        )
    return {"paired_by_seed": paired, "scenario_statistics": scenario_stats, "category_by_seed": category, "sku_by_seed": sku}


def save_comparison(comparison: dict[str, pd.DataFrame], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for name, frame in comparison.items():
        path = output_dir / f"{name}.csv"
        frame.to_csv(path, index=False)
        paths[name] = str(path)
    return paths
