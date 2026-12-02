"""Fourteen figures generated from the saved Unit IV experiment outputs."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def create_unit4_figures(
    bundle: dict[str, Any],
    comparison: dict[str, pd.DataFrame],
    storage_report: dict[str, Any] | None,
    simulation_benchmark: dict[str, Any] | None,
    output_dir: Path,
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = bundle["summaries"]
    daily = bundle["daily"]
    decisions = bundle["decisions"]
    paired = comparison.get("paired_by_seed", pd.DataFrame())
    paths: list[str] = []
    plt.style.use("seaborn-v0_8-whitegrid")
    colors = {"baseline": "#5879A6", "optimized": "#D98545"}

    def save(fig: Any, name: str) -> None:
        fig.tight_layout()
        path = output_dir / name
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(path))

    def grouped_metric(metric: str, title: str, ylabel: str, name: str, *, percent: bool = False, log_scale: bool = False) -> None:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        if summaries.empty or metric not in summaries:
            ax.text(0.5, 0.5, "No simulation data available", ha="center", va="center", transform=ax.transAxes)
        else:
            means = summaries.groupby(["scenario", "policy"])[metric].mean().unstack("policy")
            stds = summaries.groupby(["scenario", "policy"])[metric].std().unstack("policy").fillna(0)
            x = np.arange(len(means.index))
            width = 0.36
            for index, policy in enumerate(("baseline", "optimized")):
                if policy in means:
                    values = means[policy].to_numpy(dtype=float)
                    errors = stds[policy].to_numpy(dtype=float)
                    ax.bar(x + (index - 0.5) * width, values, width, yerr=errors, capsize=3,
                           color=colors[policy], label=policy.title())
            ax.set_xticks(x, means.index, rotation=20, ha="right")
            ax.legend()
        ax.set_title(title + "\nSynthetic paired experiment; bars show seed means ± SD")
        ax.set_ylabel(ylabel + (" (%)" if percent else ""))
        if log_scale:
            ax.set_yscale("log")
        save(fig, name)

    # 1: Baseline versus optimized total waste.
    grouped_metric("physical_waste_units", "Total physical waste by scenario", "Waste units", "01_total_waste.png")

    # 2: Cause-specific waste quantities, including quarantine disposal as a separate audit line.
    fig, ax = plt.subplots(figsize=(10, 5.5))
    causes = ["expired_units", "temperature_related_waste_units", "other_spoilage_units"]
    labels = ["Expired", "Temperature related", "Other spoilage"]
    if not summaries.empty:
        means = summaries.groupby("policy")[causes].mean().reindex(["baseline", "optimized"])
        bottom = np.zeros(len(means))
        for cause, label, color in zip(causes, labels, ["#8B6E4E", "#C44E52", "#55A868", "#8172B2"]):
            values = means[cause].fillna(0).to_numpy()
            ax.bar(means.index, values, bottom=bottom, label=label, color=color)
            bottom += values
        ax.legend(fontsize=8)
    q_units = int(summaries["quarantine_disposal_units"].mean()) if not summaries.empty else 0
    ax.set_title(f"Physical waste breakdown by cause\nQuarantine disposal is a subset of temperature-related waste (mean {q_units} units)")
    ax.set_ylabel("Units; mean across scenario-seed runs")
    save(fig, "02_waste_breakdown.png")

    # 3–4: Revenue and inventory-adjusted net contribution.
    grouped_metric("revenue_inr", "Revenue by scenario", "INR", "03_revenue.png")
    grouped_metric("net_contribution_inr", "Inventory-adjusted net contribution", "INR", "04_net_contribution.png")

    # 5: Daily closing physical inventory trajectory with variation across seeds.
    fig, ax = plt.subplots(figsize=(11, 5.5))
    if not daily.empty:
        trajectory = daily.groupby(["scenario", "policy", "date", "seed"], as_index=False)["closing_physical_units"].sum()
        focus = trajectory[trajectory["scenario"] == bundle["scenario_names"][0]]
        stats = focus.groupby(["policy", "date"])["closing_physical_units"].agg(["mean", "std"]).reset_index()
        for policy in ("baseline", "optimized"):
            subset = stats[stats["policy"] == policy]
            if not subset.empty:
                x = np.arange(len(subset))
                y = subset["mean"].to_numpy()
                err = subset["std"].fillna(0).to_numpy()
                ax.plot(x, y, marker="o", linewidth=1.6, color=colors[policy], label=policy.title())
                ax.fill_between(x, y - err, y + err, alpha=0.18, color=colors[policy])
        if len(stats):
            dates = stats[stats["policy"] == stats["policy"].iloc[0]]["date"].tolist()
            ax.set_xticks(np.arange(len(dates)), dates, rotation=35, ha="right")
        ax.legend()
        ax.set_title(f"Daily inventory trajectory — {bundle['scenario_names'][0]}\nMean ± seed SD")
    ax.set_ylabel("Closing physical units")
    save(fig, "05_inventory_trajectory.png")

    # 6: Remaining shelf-life distribution at daily close.
    fig, ax = plt.subplots(figsize=(9, 5.5))
    if not daily.empty:
        for policy in ("baseline", "optimized"):
            values = daily.loc[(daily["policy"] == policy) & daily["average_remaining_shelf_life_hours"].notna(), "average_remaining_shelf_life_hours"]
            if len(values):
                ax.hist(values, bins=18, alpha=0.55, density=True, label=policy.title(), color=colors[policy])
        ax.legend()
    ax.set_title("Remaining shelf-life at daily close")
    ax.set_xlabel("Saleable-unit weighted remaining hours")
    ax.set_ylabel("Density")
    save(fig, "06_shelf_life_distribution.png")

    # 7: Realized daily financial margin against shelf life.
    fig, ax = plt.subplots(figsize=(9, 5.5))
    if not daily.empty:
        frame = daily[(daily["revenue_inr"] > 0) & daily["average_remaining_shelf_life_hours"].notna()].copy()
        frame["realized_gross_margin"] = (frame["revenue_inr"] - frame["cogs_sold_inr"]) / frame["revenue_inr"]
        for policy in ("baseline", "optimized"):
            subset = frame[frame["policy"] == policy]
            if not subset.empty:
                ax.scatter(subset["average_remaining_shelf_life_hours"], subset["realized_gross_margin"] * 100,
                           alpha=0.6, s=22, color=colors[policy], label=policy.title())
        ax.legend()
    ax.set_title("Remaining shelf life versus realized gross margin")
    ax.set_xlabel("Remaining shelf-life hours")
    ax.set_ylabel("Gross margin (%)")
    save(fig, "07_shelf_life_vs_margin.png")

    # 8: Applied markdown action distribution.
    fig, ax = plt.subplots(figsize=(9, 5.5))
    if not decisions.empty:
        bins = np.arange(-0.025, 0.526, 0.05)
        for policy in ("baseline", "optimized"):
            values = decisions.loc[decisions["policy"] == policy, "markdown_fraction"] * 100
            if len(values):
                ax.hist(values, bins=bins * 100, alpha=0.55, label=policy.title(), color=colors[policy])
        ax.legend()
    ax.set_title("Applied markdown distribution")
    ax.set_xlabel("Markdown (%)")
    ax.set_ylabel("Decision count")
    save(fig, "08_markdown_distribution.png")

    # 9: Stockout frequency by scenario.
    grouped_metric("stockout_frequency_rate", "Stockout frequency by scenario", "Share of open SKU-hours", "09_stockout_frequency.png")

    # 10–11: Paired differences across scenario/seed.
    def paired_difference(column: str, title: str, ylabel: str, name: str, invert: bool = False) -> None:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        if not paired.empty and column in paired:
            source = paired.groupby("scenario")[column]
            means = source.mean()
            std = source.std().fillna(0)
            x = np.arange(len(means))
            ax.bar(x, means.to_numpy(), yerr=std.to_numpy(), capsize=3, color="#6C91BF")
            ax.scatter(x, means.to_numpy(), color="#263238", marker="D", s=20, zorder=3)
            for position, value in zip(x, means.to_numpy()):
                if np.isfinite(value) and np.isclose(value, 0.0):
                    ax.annotate("0", (position, 0), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_xticks(x, means.index, rotation=20, ha="right")
            ax.set_ylabel(ylabel)
            ax.set_title(title + "\nOptimized minus baseline; mean ± seed SD")
        else:
            ax.text(0.5, 0.5, "No paired runs available", ha="center", va="center", transform=ax.transAxes)
        save(fig, name)
    paired_difference("waste_reduction_percent", "Relative waste change across scenarios", "Waste reduction (%)", "10_waste_reduction.png")
    paired_difference("optimized_minus_baseline_net_contribution_inr", "Profit difference across scenarios", "INR", "11_profit_difference.png")

    # 12: Full Python orchestration simulation time.
    grouped_metric("simulation_seconds", "Complete policy simulation runtime", "Seconds per scenario-seed-policy run (log scale)", "12_simulation_runtime.png", log_scale=True)

    # 13: Storage format size comparison, annotate unavailable HDF5 explicitly.
    fig, ax = plt.subplots(figsize=(9, 5.5))
    storage_rows = (storage_report or {}).get("results", [])
    if not storage_rows:
        storage_rows = (storage_report or {}).get("benchmarks", {}).get("results", [])
    valid = [row for row in storage_rows if row.get("status") == "ok" and row.get("file_size_bytes") is not None]
    if valid:
        ax.bar([row["format"] for row in valid], [row["file_size_bytes"] / 1024 for row in valid], color="#72A0C1")
        ax.set_ylabel("File size (KiB)")
        ax.tick_params(axis="x", rotation=20)
    blocked = [row for row in storage_rows if row.get("status") != "ok"]
    note = "HDF5: blocked" if any("HDF5" in row.get("format", "") for row in blocked) else ""
    ax.set_title("Storage format file sizes\nEquivalent numeric daily data; " + (note or "format-specific compression shown"))
    save(fig, "13_storage_comparison.png")

    # 14: Numerical kernel times, separate from end-to-end pricing runtime.
    fig, ax = plt.subplots(figsize=(9, 5.5))
    measurements = (simulation_benchmark or {}).get("measurements", [])
    if measurements:
        ax.bar([row["backend"] for row in measurements], [row["median_warm_seconds"] for row in measurements], color=["#8C9EAA", "#75A68B", "#D98545", "#A478B5"][:len(measurements)])
        ax.set_yscale("log")
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylabel("Median warm kernel seconds (log scale)")
    ax.set_title("Simulation kernel benchmark\nControlled numeric workload; excludes model and DP latency")
    save(fig, "14_serial_parallel_performance.png")
    return paths
