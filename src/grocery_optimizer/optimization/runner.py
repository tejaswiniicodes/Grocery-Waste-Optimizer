"""Unit III output pipeline, demonstrations, figures, and integrity checks."""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from .benchmarks import run_benchmarks
from .dynamic_programming import solve_single_lot_dp
from .forecast_adapter import load_phase4_bread_context
from .memory_layout import run_memory_layout_demo
from .multi_lot import LotBucket, poisson_demand_outcomes, solve_multi_lot_dp
from .numba_kernels import numba_candidate_rewards, numpy_candidate_rewards
from .pricing import ALLOWED_MARKDOWNS, calculate_selling_prices, json_safe
from .recommendations import optimize_markdown
from .vectorized_engine import vectorized_action_rewards


def _dirs(root: Path) -> tuple[Path, Path, Path]:
    data = root / "data/processed/unit3"
    reports = root / "reports/unit3"
    figures = root / "outputs/figures/unit3"
    for path in (data, reports, figures):
        path.mkdir(parents=True, exist_ok=True)
    return data, reports, figures


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(value), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _write_parquet(path: Path, rows: list[Mapping[str, Any]]) -> None:
    frame = pd.DataFrame(list(rows))
    for column in frame.columns:
        if frame[column].map(lambda value: isinstance(value, (dict, list, tuple))).any():
            frame[column] = frame[column].map(lambda value: json.dumps(json_safe(value), ensure_ascii=False) if isinstance(value, (dict, list, tuple)) else value)
    frame.to_parquet(path, index=False)


def _plot_line(path: Path, x: np.ndarray, y: np.ndarray, *, xlabel: str, ylabel: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
    ax.plot(x, y, marker="o", linewidth=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_optimizer(result: Mapping[str, Any], figures: Path) -> None:
    candidates = result.get("candidate_evaluations", [])
    if candidates:
        table = pd.DataFrame(candidates).sort_values("markdown_fraction")
        x = table.markdown_fraction.to_numpy(dtype=float) * 100
        _plot_line(figures / "candidate_discount_demand.png", x, table.expected_demand_units_central.to_numpy(dtype=float), xlabel="Markdown (%)", ylabel="Expected daily demand (units)", title="White bread: Phase 4 forecast by candidate markdown")
        _plot_line(figures / "candidate_discount_revenue.png", x, table.expected_revenue_inr.to_numpy(dtype=float), xlabel="Markdown (%)", ylabel="Expected immediate revenue (INR)", title="White bread: one-interval projected revenue")
        _plot_line(figures / "candidate_discount_value.png", x, table.immediate_incremental_value_inr.to_numpy(dtype=float), xlabel="Markdown (%)", ylabel="Immediate value (INR)", title="White bread: one-interval value before continuation")

    dp = result.get("dynamic_programming", {})
    values = dp.get("value_table", [])
    actions = dp.get("action_table", [])
    states = sorted({state for row in values for state in row.get("values", {})})
    if values and states:
        value_matrix = np.full((len(values), len(states)), np.nan, dtype=float)
        action_matrix = np.full_like(value_matrix, np.nan)
        for t, row in enumerate(values):
            for col, state in enumerate(states):
                val = row.get("values", {}).get(state)
                if val is not None:
                    value_matrix[t, col] = float(val)
                idx = actions[t].get(state) if t < len(actions) else None
                if idx is not None and int(idx) >= 0:
                    action_matrix[t, col] = float(ALLOWED_MARKDOWNS[int(idx)]) * 100
        for path, matrix, colorbar, title in (
            (figures / "dp_value_table_heatmap.png", value_matrix, "Value (INR)", "Multi-lot DP value table by day and lot state"),
            (figures / "dp_optimal_action_heatmap.png", action_matrix, "Markdown (%)", "Multi-lot DP action table by day and lot state"),
        ):
            fig, ax = plt.subplots(figsize=(12.5, 5.4), constrained_layout=True)
            image = ax.imshow(matrix, aspect="auto", interpolation="nearest", origin="lower")
            ax.set_xticks(np.arange(len(states)))
            ax.set_xticklabels(states, rotation=75, ha="right", fontsize=7)
            ax.set_yticks(np.arange(len(values)))
            ax.set_yticklabels([f"Day {i + 1}" for i in range(len(values))])
            ax.set_xlabel("Remaining inventory state by lot")
            ax.set_ylabel("Decision period")
            ax.set_title(title)
            fig.colorbar(image, ax=ax, label=colorbar)
            fig.savefig(path, dpi=160)
            plt.close(fig)

    schedule = result.get("projected_schedule", [])
    if schedule:
        frame = pd.DataFrame(schedule)
        times = pd.to_datetime(frame.decision_ts)
        action_maps = [row if isinstance(row, Mapping) else {} for row in frame.action_probability_by_markdown]
        markdowns = sorted({float(action) for mapping in action_maps for action in mapping})
        fig, ax = plt.subplots(figsize=(9.8, 4.8), constrained_layout=True)
        bottom = np.zeros(len(frame), dtype=np.float64)
        for markdown in markdowns:
            masses = np.asarray([
                sum(float(probability) for action, probability in mapping.items() if np.isclose(float(action), markdown))
                for mapping in action_maps
            ], dtype=np.float64)
            ax.bar(times, masses * 100.0, bottom=bottom * 100.0, width=0.72, label=f"{markdown:.0%}")
            bottom += masses
        no_stock = np.clip(1.0 - bottom, 0.0, 1.0)
        if np.any(no_stock > 1e-12):
            ax.bar(times, no_stock * 100.0, bottom=bottom * 100.0, width=0.72, color="#9e9e9e", label="No saleable stock")
        ax.set_ylim(0.0, 100.0)
        ax.set_ylabel("Probability mass across inventory states (%)")
        ax.set_xlabel("Decision time")
        ax.set_title("Optimal markdown action by projected inventory state")
        ax.legend(title="Action", bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.25)
        fig.savefig(figures / "projected_markdown_schedule.png", dpi=160)
        plt.close(fig)
        inventory = [int(result.get("available_eligible_inventory_units", 0))]
        inventory.extend(pd.to_numeric(frame.expected_inventory_by_lot_after_period.map(lambda x: sum(json.loads(x).values()) if isinstance(x, str) else sum(x.values())), errors="coerce").fillna(0).tolist())
        _plot_line(figures / "projected_inventory_trajectory.png", np.arange(len(inventory)), np.asarray(inventory, dtype=float), xlabel="Decision boundary (0 = current)", ylabel="Expected saleable units", title="Projected inventory trajectory (not measured outcomes)")


def _candidate_inputs(result: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    table = pd.DataFrame(result.get("candidate_evaluations", []))
    if table.empty:
        raise ValueError("The optimization report has no candidate evaluations to benchmark")
    table = table.sort_values("markdown_fraction")
    return table.selling_price_inr.to_numpy(dtype=np.float64), table.expected_demand_units_central.to_numpy(dtype=np.float64)


def run_optimization_stage(root: Path, *, development: bool = False) -> dict[str, Any]:
    data, reports, figures = _dirs(root)
    context = load_phase4_bread_context(root)
    config = json.loads((root / "reports/unit2/model_selection.json").read_text(encoding="utf-8"))
    if config.get("models", {}).get("synthetic_demand") != "synthetic_hist_gradient":
        raise RuntimeError("The frozen synthetic HistGradientBoosting selection differs from the Phase 4 contract")
    max_states = 20_000 if development else None
    result = optimize_markdown(context, project_root=root, max_state_count=max_states)
    if result.get("recommendation_status") != "recommendation_available_for_human_review":
        raise RuntimeError(f"The actual Phase 4 bread example did not yield a supported recommendation: {result.get('recommendation_status')}")
    _write_json(reports / "optimization_summary.json", result)
    _write_parquet(data / "candidate_evaluations.parquet", result.get("candidate_evaluations", []))
    summary_fields = {k: v for k, v in result.items() if k not in {"candidate_evaluations", "projected_schedule", "dynamic_programming", "support_audit"}}
    _write_parquet(data / "markdown_recommendations.parquet", [summary_fields])
    _write_parquet(data / "projected_schedules.parquet", result.get("projected_schedule", []))
    pd.DataFrame(result.get("support_audit", [])).to_csv(reports / "forecast_support_audit.csv", index=False)
    _plot_optimizer(result, figures)
    return {
        "status": "complete",
        "recommendation_status": result["recommendation_status"],
        "recommended_markdown_fraction": result["recommended_markdown_fraction"],
        "recommended_selling_price_inr": result["recommended_selling_price_inr"],
        "candidate_count": len(result.get("candidate_evaluations", [])),
        "support_audit_rows": len(result.get("support_audit", [])),
        "periods": len(result.get("projected_schedule", [])),
        "development_mode": bool(development),
    }


def _read_optimization(root: Path) -> dict[str, Any]:
    path = root / "reports/unit3/optimization_summary.json"
    if not path.exists():
        run_optimization_stage(root)
    return json.loads(path.read_text(encoding="utf-8"))


def run_memory_stage(root: Path, *, development: bool = False) -> dict[str, Any]:
    result = _read_optimization(root)
    prices, demands = _candidate_inputs(result)
    q0 = int(result["available_eligible_inventory_units"])
    reports = root / "reports/unit3"
    figures = root / "outputs/figures/unit3"
    config = yaml.safe_load((root / "configs/optimization.yaml").read_text(encoding="utf-8"))
    memory_cfg = config.get("memory", {})
    expected = demands[None, :]
    report = run_memory_layout_demo(
        expected,
        list_price_inr=42.0,
        markdown_actions=ALLOWED_MARKDOWNS,
        inventory_states=np.arange(q0 + 1, dtype=np.int64),
        disposal_cost_per_unit_inr=1.04,
        repeats=3 if development else int(memory_cfg.get("repeats", 7)),
        access_iterations=25 if development else int(memory_cfg.get("access_iterations", 100)),
    )
    report["source_candidate_context"] = "actual Phase 4 White bread/S001 current-period model candidate forecasts"
    _write_json(reports / "memory_layout_report.json", report)
    keys = list(report["reduction_access_benchmark"])
    c = [report["reduction_access_benchmark"][key]["c_order_seconds_median"] for key in keys]
    f = [report["reduction_access_benchmark"][key]["f_order_seconds_median"] for key in keys]
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    positions = np.arange(len(keys))
    ax.bar(positions - 0.18, c, width=0.36, label="C order")
    ax.bar(positions + 0.18, f, width=0.36, label="Fortran order")
    ax.set_xticks(positions)
    ax.set_xticklabels([key.replace("sum_over_", "sum ").replace("_axis_", " axis ") for key in keys])
    ax.set_ylabel("Median seconds")
    ax.set_title(f"Memory traversal for reward array shape {report['c_order']['shape']}")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.2)
    fig.savefig(figures / "memory_layout_comparison.png", dpi=160)
    plt.close(fig)
    return {"status": "complete", "shape": report["c_order"]["shape"], "c_strides": report["c_order"]["strides_bytes"], "f_strides": report["f_order"]["strides_bytes"], "view_checks": report["view_and_copy_checks"], "reduction_access_benchmark": report["reduction_access_benchmark"]}


def run_benchmark_stage(root: Path, *, development: bool = False) -> dict[str, Any]:
    result = _read_optimization(root)
    prices, demands = _candidate_inputs(result)
    reports = root / "reports/unit3"
    figures = root / "outputs/figures/unit3"
    config = yaml.safe_load((root / "configs/optimization.yaml").read_text(encoding="utf-8"))
    bench_cfg = config.get("benchmark", {})
    batch_sizes = (1, 256) if development else tuple(int(x) for x in bench_cfg.get("batch_sizes", [1, 256, 4096]))
    report = run_benchmarks(
        prices, demands,
        random_seed=int(bench_cfg.get("random_seed", 42)),
        batch_sizes=batch_sizes,
        repeats=3 if development else int(bench_cfg.get("repeats", 7)),
        warmup_calls=5 if development else int(bench_cfg.get("warmup_calls", 20)),
    )
    _write_json(reports / "benchmark_summary.json", report)
    pd.DataFrame(report["workloads"]).to_csv(reports / "benchmark_results.csv", index=False)
    table = pd.DataFrame(report["workloads"])
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    x = table.candidate_evaluations.to_numpy(dtype=int)
    ax.plot(x, table.scalar_python_median_seconds, marker="o", label="Scalar Python")
    ax.plot(x, table.numpy_median_seconds, marker="o", label="NumPy")
    ax.plot(x, table.numba_warm_median_seconds, marker="o", label="Numba warm")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Candidate evaluations (log scale)")
    ax.set_ylabel("Median seconds (log scale)")
    ax.set_title("Equivalent reward calculation benchmark")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend()
    fig.savefig(figures / "backend_performance.png", dpi=160)
    plt.close(fig)
    return {
        "status": "complete",
        "numba_available": report["numba_available"],
        "workloads": report["workloads"],
        "numba_kernel_definition_compile_seconds": report["numba_kernel_definition_compile_seconds"],
        "numba_first_call_seconds": report["numba_first_call_seconds"],
    }


def _controlled_urgency_fixture() -> dict[str, Any]:
    actions = ALLOWED_MARKDOWNS
    means = np.array([
        [0.5, 0.8, 1.2, 1.6, 2.0, 2.8, 3.8],
        [0.2, 0.4, 0.7, 1.0, 1.5, 2.6, 4.2],
    ], dtype=np.float64)
    all_supported = np.ones((2, 5, len(actions)), dtype=bool)
    wait_mask = all_supported.copy()
    wait_mask[0, :, 1:] = False
    immediate_mask = all_supported.copy()
    immediate_mask[0, :, 0] = False
    common = {
        "initial_inventory": 4,
        "list_price_inr": 50.0,
        "markdown_actions": actions,
        "disposal_cost_per_unit_inr": 2.0,
        "expires_after_period": [False, True],
        "spoilage_probability_per_period": 0.0,
    }
    wait = solve_single_lot_dp(means, support_mask=wait_mask, **common)
    immediate = solve_single_lot_dp(means, support_mask=immediate_mask, **common)
    optimized = solve_single_lot_dp(means, support_mask=all_supported, **common)
    return {
        "origin": "controlled deterministic fixture; not an original scenario record",
        "initial_inventory_units": 4,
        "list_price_inr": 50.0,
        "shelf_life": "expires after the second decision interval",
        "expected_demand_by_period_and_markdown": means.tolist(),
        "waiting_policy_value_inr": wait["incremental_decision_value_inr"],
        "waiting_first_markdown": wait["recommended_markdown_fraction"],
        "immediate_markdown_policy_value_inr": immediate["incremental_decision_value_inr"],
        "immediate_first_markdown": immediate["recommended_markdown_fraction"],
        "unconstrained_dp_value_inr": optimized["incremental_decision_value_inr"],
        "unconstrained_recommended_first_markdown": optimized["recommended_markdown_fraction"],
        "value_difference_immediate_minus_wait_inr": float(immediate["incremental_decision_value_inr"] - wait["incremental_decision_value_inr"]),
    }


def _controlled_multi_lot_fixture() -> dict[str, Any]:
    tz = "Asia/Kolkata"
    start = pd.Timestamp("2026-03-05 08:00:00", tz=tz)
    lots = [
        LotBucket("L_URGENT", start + pd.Timedelta(days=1) - pd.Timedelta(hours=3), start - pd.Timedelta(days=3), 2, 2, 0, 20.0, 1.0),
        LotBucket("L_MIDDLE", start + pd.Timedelta(days=1) - pd.Timedelta(hours=3), start - pd.Timedelta(days=2), 3, 3, 0, 20.0, 1.0),
        LotBucket("L_FRESH", start + pd.Timedelta(days=3) - pd.Timedelta(hours=3), start - pd.Timedelta(days=1), 2, 2, 0, 20.0, 1.0),
    ]
    periods = []
    for day in range(4):
        day_start = start + pd.Timedelta(days=day)
        periods.append({"start": day_start, "close": day_start + pd.Timedelta(hours=14), "next_open": day_start + pd.Timedelta(days=1)})
    daily_means = [2.7, 2.0, 1.8, 2.1]

    def forecast(period_index: int, state: tuple[int, ...], action_index: int) -> dict[str, Any]:
        return {"expected_demand": daily_means[period_index] * (1.0 + 1.5 * float(ALLOWED_MARKDOWNS[action_index])), "supported": True}

    solved = solve_multi_lot_dp(
        lots, periods, list_price_inr=50.0, markdown_actions=ALLOWED_MARKDOWNS,
        forecast_provider=forecast, spoilage_probability_per_period=0.0,
        terminal_inventory_value_per_unit_inr=0.0, max_state_count=1000,
    )
    starting_units = sum(lot.saleable_units for lot in lots)
    accounted = solved["expected_fulfilled_sales_units"] + solved["expected_waste_units"] + solved["terminal_inventory_units"]
    first = solved["schedule"][0]
    first_lot_sales = first["expected_fefo_sales_by_lot"]
    shared_budget_ok = first["expected_fulfilled_sales_units"] <= first["expected_demand_units"] + 1e-9
    conservation_ok = abs(starting_units - accounted) < 1e-8
    return {
        "origin": "controlled FEFO fixture; one shared SKU forecast budget, not a Phase 2 data modification",
        "starting_units": starting_units,
        "lots": [{"lot_id": lot.lot_id, "saleable_units": lot.saleable_units, "expiry_at": lot.expiry_at.isoformat()} for lot in lots],
        "status": solved["status"],
        "recommended_markdown_fraction": solved.get("recommended_markdown_fraction"),
        "first_period_expected_sku_demand": first["expected_demand_units"],
        "first_period_expected_fulfilled_sales": first["expected_fulfilled_sales_units"],
        "first_period_fefo_sales_by_lot": first_lot_sales,
        "projected_total_sales_units": solved.get("expected_fulfilled_sales_units"),
        "projected_expiry_units": solved.get("expected_expiry_units"),
        "projected_spoilage_units": solved.get("expected_spoilage_units"),
        "terminal_inventory_units": solved.get("terminal_inventory_units"),
        "shared_sku_demand_budget_check": bool(shared_budget_ok),
        "inventory_conservation_check": bool(conservation_ok),
        "dp_value_table": solved.get("value_table"),
        "dp_action_table": solved.get("action_table"),
    }


def _ineligible_fixtures(context: Mapping[str, Any], root: Path) -> dict[str, Any]:
    now = pd.Timestamp(context["decision_ts"])
    base_lot = context["lots"][0]
    outputs = {}
    fixtures = {
        "expired": {"expiry_at": now - pd.Timedelta(hours=1), "physical_units": 1, "saleable_units": 0, "quarantined_units": 0, "stock": 0, "quarantine": 0},
        "quarantined": {"expiry_at": now + pd.Timedelta(days=1), "physical_units": 2, "saleable_units": 0, "quarantined_units": 2, "stock": 0, "quarantine": 2},
        "zero_inventory": {"expiry_at": now + pd.Timedelta(days=1), "physical_units": 0, "saleable_units": 0, "quarantined_units": 0, "stock": 0, "quarantine": 0},
    }
    for name, row in fixtures.items():
        item = copy.deepcopy(context)
        item["lots"] = [{
            **base_lot,
            "lot_id": f"FIXTURE-{name}",
            "received_at": now - pd.Timedelta(days=1),
            "expiry_at": row["expiry_at"],
            "physical_units": row["physical_units"],
            "saleable_units": row["saleable_units"],
            "quarantined_units": row["quarantined_units"],
            "eligibility_known": True,
        }]
        item["forecast_features"] = dict(context["forecast_features"])
        item["forecast_features"]["stock_qty"] = row["stock"]
        item["forecast_features"]["quarantined_qty"] = row["quarantine"]
        outputs[name] = optimize_markdown(item, project_root=root).get("recommendation_status")
    missing = copy.deepcopy(context)
    missing["lots"] = [{**base_lot, "lot_id": "FIXTURE-MISSING-ELIGIBILITY", "eligibility_known": False}]
    outputs["missing_critical_eligibility"] = optimize_markdown(missing, project_root=root).get("recommendation_status")
    return outputs


def _unsupported_fixture(context: Mapping[str, Any], root: Path) -> dict[str, Any]:
    item = copy.deepcopy(context)
    item["sku_id"] = "UNKNOWN-SKU-FIXTURE"
    item["forecast_features"] = dict(context["forecast_features"])
    item["forecast_features"]["sku_id"] = item["sku_id"]
    result = optimize_markdown(item, project_root=root)
    return {
        "recommendation_status": result.get("recommendation_status"),
        "recommended_markdown_fraction": result.get("recommended_markdown_fraction"),
        "human_review_required": result.get("human_review_required"),
        "warning_count": len(result.get("forecast_support_warnings", [])),
        "warnings": result.get("forecast_support_warnings", []),
        "supported_candidate_count": sum(bool(row.get("supported")) for row in result.get("support_audit", [])),
        "unsupported_action_rows": sum(not bool(row.get("supported")) for row in result.get("support_audit", [])),
    }


def _dp_validation_report() -> dict[str, Any]:
    actions = np.array([0.0, 0.5], dtype=np.float64)
    means = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float64)
    result = solve_single_lot_dp(
        means,
        initial_inventory=2,
        list_price_inr=10.0,
        markdown_actions=actions,
        disposal_cost_per_unit_inr=1.0,
        expires_after_period=[False, True],
    )
    prices = calculate_selling_prices(10.0, actions)
    best_exhaustive = -np.inf
    best_path: tuple[int, ...] | None = None
    for path in itertools.product(range(len(actions)), repeat=len(means)):
        stock = 2
        value = 0.0
        for period, action_idx in enumerate(path):
            demand = int(means[period, action_idx])
            sold = min(stock, demand)
            stock -= sold
            value += float(prices[action_idx]) * sold
            if period == len(means) - 1:
                value -= stock * 1.0
                stock = 0
        if value > best_exhaustive + 1e-12:
            best_exhaustive, best_path = value, path
    stateful_means = np.broadcast_to(means[:, None, :], (len(means), 3, len(actions)))
    reward = vectorized_action_rewards(stateful_means, 10.0, actions, np.arange(3), 1.0, expires_after_period=True)
    mean_count, cap = 2.0, 1
    expected_sales = sum(probability * min(cap, demand) for demand, probability in poisson_demand_outcomes(mean_count, cap))
    naive = min(mean_count, cap)
    return {
        "exact_small_case": {
            "state_inventory_units": [0, 1, 2],
            "periods": 2,
            "actions": actions.tolist(),
            "dp_value_inr": result["incremental_decision_value_inr"],
            "exhaustive_best_path_indices": list(best_path) if best_path is not None else None,
            "exhaustive_best_value_inr": float(best_exhaustive),
            "absolute_difference": float(abs(result["incremental_decision_value_inr"] - best_exhaustive)),
            "passed": bool(np.isclose(result["incremental_decision_value_inr"], best_exhaustive, atol=1e-10)),
        },
        "poisson_fulfillment_check": {
            "expected_demand_mean": mean_count,
            "available_units": cap,
            "correct_expected_fulfilled_sales": float(expected_sales),
            "incorrect_min_mean_stock_shortcut": float(naive),
            "difference": float(naive - expected_sales),
            "passed": bool(expected_sales < naive),
        },
        "array_evidence": {
            "reward_tensor_shape": list(reward.shape),
            "shape_contract": "(periods, inventory_states, markdown_actions)",
            "dtype": str(reward.dtype),
            "nbytes": int(reward.nbytes),
            "vectorized_ufuncs": ["np.minimum", "np.maximum", "np.multiply", "np.subtract"],
            "reductions": ["np.sum", "np.max", "np.argmax"],
        },
        "fractional_reference_demand_assumption": result["demand_discretization"],
    }


def run_demo_stage(
    root: Path,
    *,
    optimization: Mapping[str, Any] | None = None,
    memory: Mapping[str, Any] | None = None,
    benchmark: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if optimization is None:
        optimization = _read_optimization(root)
    if memory is None:
        memory = run_memory_stage(root)
    if benchmark is None:
        benchmark = run_benchmark_stage(root)
    context = load_phase4_bread_context(root)
    urgency = _controlled_urgency_fixture()
    multi = _controlled_multi_lot_fixture()
    eligibility = _ineligible_fixtures(context, root)
    unsupported = _unsupported_fixture(context, root)
    dp_validation = _dp_validation_report()
    if not all((dp_validation["exact_small_case"]["passed"], dp_validation["poisson_fulfillment_check"]["passed"], multi["shared_sku_demand_budget_check"], multi["inventory_conservation_check"])):
        raise AssertionError("A Unit III demonstration invariant failed")
    report = {
        "demonstration_A_actual_phase4_bread": {
            "origin": "actual Phase 4 White bread validation context plus Unit I lot snapshots",
            "recommendation": {key: optimization.get(key) for key in (
                "store_id", "sku_id", "product_name", "decision_timestamp", "available_eligible_inventory_units",
                "remaining_shelf_life_hours", "current_markdown_fraction", "current_selling_price_inr",
                "recommended_markdown_fraction", "recommended_selling_price_inr", "projected_fulfilled_sales_units",
                "projected_waste_within_horizon_units", "projected_revenue_inr", "incremental_decision_value_inr",
                "projected_net_profit_inr", "forecast_support_warnings", "recommendation_status",
            )},
            "candidate_evaluations": optimization.get("candidate_evaluations", []),
            "previous_phase4_20_percent_remaining_day_demand": 9.956,
            "unit3_20_percent_recursively_projected_current_day_demand": next((row["expected_demand_units_central"] for row in optimization.get("candidate_evaluations", []) if np.isclose(row["markdown_fraction"], 0.20)), None),
            "difference_note": "Unit II holds stock and decision-time lag context fixed across each remaining-hour sum. Unit III recursively feeds expected within-day fulfilled sales and projected inventory into later hourly feature rows; this changes the total without refitting the frozen model.",
        },
        "demonstration_B_expiry_urgency": urgency,
        "demonstration_C_shared_sku_multi_lot_fefo": multi,
        "demonstration_D_ineligible_inventory": eligibility,
        "demonstration_E_forecast_support": {
            "actual_context_candidate_support": [
                {"markdown_fraction": row["markdown_fraction"], "supported": row["supported"], "training_support_rows_min": row["training_support_rows_min"], "warnings": row["support_warnings"]}
                for row in optimization.get("candidate_evaluations", [])
            ],
            "unknown_sku_fixture": unsupported,
            "policy": "unsupported actions are excluded; no supported path returns manual review; no aggressive fallback is selected",
        },
        "demonstration_F_memory_performance": {
            "memory_shape": memory.get("shape"),
            "memory_strides_c": memory.get("c_strides"),
            "memory_strides_f": memory.get("f_strides"),
            "view_checks": memory.get("view_checks"),
            "benchmark_workloads": benchmark.get("workloads"),
            "compile_first_call_seconds": benchmark.get("compile_first_call_seconds"),
        },
        "dp_validation": dp_validation,
        "controlled_fixture_note": "Urgency, FEFO and ineligible examples are deterministic test/demo fixtures. They do not alter or re-simulate the Phase 2 source data.",
    }
    reports = root / "reports/unit3"
    _write_json(reports / "demo_examples.json", report)
    _write_json(reports / "dp_validation.json", dp_validation)
    return {"status": "complete", "demo_cases": 6, "exact_dp_passed": dp_validation["exact_small_case"]["passed"], "poisson_expectation_check_passed": dp_validation["poisson_fulfillment_check"]["passed"], "shared_sku_fefo_passed": multi["shared_sku_demand_budget_check"], "inventory_conservation_passed": multi["inventory_conservation_check"]}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _model_hashes(root: Path) -> dict[str, str]:
    folder = root / "outputs/models/unit2"
    return {path.relative_to(root).as_posix(): _sha256(path) for path in sorted(folder.rglob("*")) if path.is_file()}


def verify_prior_integrity(root: Path, model_hashes_before: Mapping[str, str] | None = None) -> dict[str, Any]:
    from grocery_optimizer.modelling.runner import _verify_phase_manifests

    phase_manifest = _verify_phase_manifests(root)
    source_report_path = root / "reports/unit2/source_checksums_before_after.json"
    source_report = json.loads(source_report_path.read_text(encoding="utf-8"))
    current_sources = {key: _sha256(root / Path(key)) for key in source_report["before"]}
    unit1_sources_match = current_sources == source_report["before"] == source_report["after"]
    model_hashes_after = _model_hashes(root)
    if model_hashes_before is None:
        model_hashes_before = model_hashes_after
    model_unchanged = dict(model_hashes_before) == model_hashes_after
    report = {
        "phase1_phase2_manifest_verification": phase_manifest,
        "unit1_phase2_source_checksums_match": bool(unit1_sources_match),
        "unit1_source_checksum_count": len(current_sources),
        "unit2_model_artifacts_unchanged": bool(model_unchanged),
        "unit2_model_artifact_count": len(model_hashes_after),
        "unit2_model_artifact_sha256": model_hashes_after,
        "model_hashes_before_and_after_match": bool(model_unchanged),
        "all_verified": bool(phase_manifest.get("all_verified") and unit1_sources_match and model_unchanged),
        "failures": list(phase_manifest.get("failures", [])) + ([] if unit1_sources_match else ["Unit I source checksums differ from the frozen Phase 4 report."]) + ([] if model_unchanged else ["One or more Unit II model artifacts changed during Unit III."]),
    }
    _write_json(root / "reports/unit3/integrity_verification.json", report)
    return report


def run_stage(project_root: str | Path, stage: str, *, development: bool = False) -> dict[str, Any]:
    root = Path(project_root).resolve()
    if stage not in {"optimize", "memory", "benchmark", "demo", "all"}:
        raise ValueError(f"Unknown Unit III stage: {stage}")
    _dirs(root)
    models_before = _model_hashes(root)
    if stage == "optimize":
        output: dict[str, Any] = {"optimize": run_optimization_stage(root, development=development)}
    elif stage == "memory":
        output = {"memory": run_memory_stage(root, development=development)}
    elif stage == "benchmark":
        output = {"benchmark": run_benchmark_stage(root, development=development)}
    elif stage == "demo":
        optimization = _read_optimization(root)
        memory = run_memory_stage(root, development=development)
        benchmark = run_benchmark_stage(root, development=development)
        output = {"demo": run_demo_stage(root, optimization=optimization, memory=memory, benchmark=benchmark)}
    else:
        optimization = run_optimization_stage(root, development=development)
        memory = run_memory_stage(root, development=development)
        benchmark = run_benchmark_stage(root, development=development)
        demo = run_demo_stage(root, optimization=_read_optimization(root), memory=memory, benchmark=benchmark)
        output = {"optimize": optimization, "memory": memory, "benchmark": benchmark, "demo": demo}
    integrity = verify_prior_integrity(root, models_before)
    output["integrity"] = {key: integrity[key] for key in ("all_verified", "unit1_source_checksum_count", "unit2_model_artifact_count", "unit2_model_artifacts_unchanged", "phase1_phase2_manifest_verification")}
    if not integrity["all_verified"]:
        raise RuntimeError(f"Prior Phase 1–4 integrity verification failed: {integrity['failures']}")
    return output

