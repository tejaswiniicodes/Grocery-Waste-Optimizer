"""JSON-serializable optimizer interface for pricing decisions."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from .forecast_adapter import (
    DecisionPeriod,
    ForecastAdapter,
    build_decision_periods,
    validate_forecast_features,
)
from .multi_lot import (
    LotBucket,
    StateSpaceLimitError,
    _fefo_sales,
    _risk_branches,
    poisson_demand_outcomes,
    solve_multi_lot_dp,
)
from .pricing import (
    ALLOWED_MARKDOWNS,
    calculate_selling_prices,
    finite_nonnegative,
    finite_positive,
    json_safe,
    parse_aware_timestamp,
)


def _root(project_root: str | Path | None) -> Path:
    return Path(project_root).resolve() if project_root is not None else Path(__file__).resolve().parents[3]


def _config(root: Path, config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else root / "configs/optimization.yaml"
    if not path.is_absolute():
        path = root / path
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid optimization configuration: {path}")
    return config


def _normalize_context(context: Mapping[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate lot eligibility, costs, forecast inputs, and one shared SKU context."""
    errors: list[str] = []
    try:
        store_id = str(context["store_id"]).strip()
        sku_id = str(context["sku_id"]).strip()
        if not store_id or not sku_id:
            errors.append("store_id and sku_id are required")
        decision_ts = parse_aware_timestamp(context.get("decision_ts"), "decision_ts")
        list_price = finite_positive(context.get("list_price_inr"), "list_price_inr")
        product_unit_cost = finite_nonnegative(context.get("unit_cost_inr"), "unit_cost_inr")
        finite_nonnegative(context.get("disposal_cost_per_unit_inr"), "disposal_cost_per_unit_inr")
        current_markdown = float(context.get("current_markdown_fraction", 0.0))
        if not np.isfinite(current_markdown) or not np.isclose(current_markdown, ALLOWED_MARKDOWNS, atol=1e-9, rtol=0).any():
            errors.append("current_markdown_fraction must be one of the configured markdown actions")
    except (KeyError, TypeError, ValueError) as exc:
        return None, [str(exc)]
    raw_lots = context.get("lots")
    if not isinstance(raw_lots, Sequence) or isinstance(raw_lots, (str, bytes)) or not raw_lots:
        errors.append("lots must provide per-lot physical, saleable, quarantined, and expiry state")
        return None, errors
    normalized_lots: list[LotBucket] = []
    seen: set[str] = set()
    expired_units = 0
    saleable_units = 0
    quarantine_units = 0
    acquisition_cost = 0.0
    physical_units = 0
    for raw in raw_lots:
        if not isinstance(raw, Mapping):
            errors.append("each lot must be a mapping")
            continue
        if raw.get("eligibility_known") is not True:
            errors.append(f"lot {raw.get('lot_id', '<unknown>')} has missing or unreliable eligibility; review required")
            continue
        try:
            lot_id = str(raw["lot_id"]).strip()
            if not lot_id or lot_id in seen:
                raise ValueError("lot_id must be non-empty and unique")
            seen.add(lot_id)
            expiry = parse_aware_timestamp(raw.get("expiry_at"), f"lot {lot_id} expiry_at").tz_convert(decision_ts.tz)
            received = parse_aware_timestamp(raw.get("received_at"), f"lot {lot_id} received_at").tz_convert(decision_ts.tz)
            physical = int(raw["physical_units"])
            quarantined = int(raw["quarantined_units"])
            saleable = int(raw["saleable_units"])
            if any(isinstance(raw[name], bool) or int(raw[name]) != raw[name] for name in ("physical_units", "quarantined_units", "saleable_units")):
                raise ValueError("lot quantities must be integers")
            if min(physical, quarantined, saleable) < 0 or quarantined > physical or saleable > physical - quarantined:
                raise ValueError("lot quantities violate physical/quarantine/saleable bounds")
            unit_cost = finite_nonnegative(raw.get("unit_cost_inr", product_unit_cost), f"lot {lot_id} unit_cost_inr")
            disposal = finite_nonnegative(raw.get("disposal_cost_per_unit_inr", context["disposal_cost_per_unit_inr"]), f"lot {lot_id} disposal_cost_per_unit_inr")
            acquisition_cost += physical * unit_cost
            physical_units += physical
            quarantine_units += quarantined
            if expiry <= decision_ts:
                expired_units += physical
                saleable = 0
            else:
                saleable_units += saleable
            normalized_lots.append(LotBucket(
                lot_id=lot_id,
                expiry_at=expiry,
                received_at=received,
                saleable_units=saleable,
                physical_units=physical,
                quarantined_units=quarantined,
                unit_cost_inr=unit_cost,
                disposal_cost_per_unit_inr=disposal,
            ))
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"lot eligibility/cost validation failed: {exc}")
    if errors:
        return None, errors
    if not normalized_lots:
        return None, ["no reliable lot records remain after validation"]

    features = context.get("forecast_features")
    if not isinstance(features, Mapping):
        return None, ["forecast_features are required; demand will not be fabricated"]
    forecast_features = dict(features)
    feature_errors = validate_forecast_features(forecast_features)
    if feature_errors:
        return None, feature_errors
    if str(forecast_features.get("store_id")) != store_id or str(forecast_features.get("sku_id")) != sku_id:
        errors.append("forecast store/SKU IDs do not match the inventory context")
    if not str(forecast_features.get("category", "")).strip():
        errors.append("category is required by the frozen synthetic model")
    if "hour" not in forecast_features or "day_of_week" not in forecast_features:
        errors.append("forecast hour and day_of_week are required")
    stock_feature = float(forecast_features.get("stock_qty", np.nan))
    quarantine_feature = float(forecast_features.get("quarantined_qty", np.nan))
    if not np.isclose(stock_feature, saleable_units, atol=1e-9):
        errors.append(f"forecast stock_qty ({stock_feature:g}) does not match eligible lot units ({saleable_units})")
    if not np.isclose(quarantine_feature, quarantine_units, atol=1e-9):
        errors.append(f"forecast quarantined_qty ({quarantine_feature:g}) does not match known quarantined units ({quarantine_units})")
    if errors:
        return None, errors

    active = [lot for lot in normalized_lots if lot.saleable_units > 0]
    if active:
        remaining = min((lot.expiry_at - decision_ts).total_seconds() / 3600.0 for lot in active)
    else:
        remaining = None
    forecast_features["hour"] = int(decision_ts.hour)
    forecast_features["day_of_week"] = int(decision_ts.dayofweek)
    forecast_features["stock_qty"] = int(saleable_units)
    forecast_features["quarantined_qty"] = int(quarantine_units)
    forecast_features["markdown_fraction"] = current_markdown
    if remaining is not None:
        forecast_features["remaining_hours_min"] = float(remaining)
        forecast_features["remaining_hours_model"] = float(remaining)
    return {
        "store_id": store_id,
        "sku_id": sku_id,
        "product_name": str(context.get("product_name", sku_id)),
        "decision_ts": decision_ts,
        "list_price_inr": list_price,
        "unit_cost_inr": product_unit_cost,
        "disposal_cost_per_unit_inr": float(context["disposal_cost_per_unit_inr"]),
        "current_markdown_fraction": current_markdown,
        "current_selling_price_inr": list_price * (1 - current_markdown),
        "forecast_features": forecast_features,
        "lots": normalized_lots,
        "saleable_units": saleable_units,
        "physical_units": physical_units,
        "quarantined_units": quarantine_units,
        "expired_units_at_decision": expired_units,
        "acquisition_cost_inr": float(acquisition_cost),
        "relevant_lot_ids": [lot.lot_id for lot in normalized_lots],
        "active_lots": active,
    }, []


def _ineligible_result(context: Mapping[str, Any], errors: list[str]) -> dict[str, Any]:
    store_id = str(context.get("store_id", ""))
    sku_id = str(context.get("sku_id", ""))
    try:
        ts = parse_aware_timestamp(context.get("decision_ts"), "decision_ts").isoformat()
    except Exception:
        ts = None
    return json_safe({
        "store_id": store_id,
        "sku_id": sku_id,
        "product_name": context.get("product_name"),
        "decision_timestamp": ts,
        "recommended_markdown_fraction": None,
        "recommended_selling_price_inr": None,
        "recommendation_status": "review_required",
        "optimization_method": "none",
        "human_review_required": True,
        "forecast_support_warnings": errors,
        "planning_assumptions": ["No demand, sales, or pricing outcome was imputed because critical eligibility/context information is missing or inconsistent."],
    })


def _no_sale_result(context: Mapping[str, Any], clean: Mapping[str, Any], status: str) -> dict[str, Any]:
    return json_safe({
        "store_id": clean["store_id"],
        "sku_id": clean["sku_id"],
        "product_name": clean["product_name"],
        "relevant_lot_ids": clean["relevant_lot_ids"],
        "decision_timestamp": clean["decision_ts"],
        "available_eligible_inventory_units": 0,
        "quarantined_inventory_units": clean["quarantined_units"],
        "expired_inventory_units_at_decision": clean["expired_units_at_decision"],
        "remaining_shelf_life_hours": None,
        "current_markdown_fraction": clean["current_markdown_fraction"],
        "current_selling_price_inr": clean["current_selling_price_inr"],
        "recommended_markdown_fraction": None,
        "recommended_selling_price_inr": None,
        "expected_demand_units": None,
        "projected_fulfilled_sales_units": 0,
        "projected_remaining_inventory_units": 0,
        "projected_waste_within_horizon_units": 0,
        "projected_revenue_inr": 0.0,
        "incremental_decision_value_inr": 0.0,
        "acquisition_cost_inr": clean["acquisition_cost_inr"],
        "projected_net_profit_inr": -clean["acquisition_cost_inr"],
        "model_version": None,
        "optimization_method": "none",
        "forecast_support_warnings": [],
        "planning_assumptions": ["Ineligible inventory is not offered for sale; quarantined stock is distinct from physical waste."],
        "recommendation_status": status,
        "human_review_required": True,
    })


def _config_actions(config: Mapping[str, Any]) -> np.ndarray:
    actions = np.asarray(config.get("allowed_markdowns", ALLOWED_MARKDOWNS), dtype=np.float64)
    calculate_selling_prices(1.0, actions)
    return actions


def evaluate_markdown_actions(
    context: Mapping[str, Any],
    *,
    project_root: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate the current interval's configured markdowns with support flags."""
    root = _root(project_root)
    config = _config(root, config_path)
    clean, errors = _normalize_context(context)
    if errors or clean is None:
        return _ineligible_result(context, errors)
    if clean["saleable_units"] <= 0:
        if clean["quarantined_units"]:
            status = "no_sale_quarantined_inventory"
        elif clean["expired_units_at_decision"]:
            status = "no_sale_expired_inventory"
        else:
            status = "no_sale_zero_inventory"
        return _no_sale_result(context, clean, status)
    actions = _config_actions(config)
    periods, period_issue = build_decision_periods(
        clean["decision_ts"], clean["active_lots"],
        opening_hour=int(config.get("opening_hour", 8)),
        closing_hour=int(config.get("closing_hour", 22)),
        max_horizon_days=int(config.get("max_planning_days", 14)),
    )
    if period_issue:
        return _ineligible_result(context, [period_issue])
    adapter = ForecastAdapter(
        clean["forecast_features"], clean["active_lots"], periods,
        project_root=root,
        list_price_inr=clean["list_price_inr"],
        markdown_actions=actions,
    )
    state = tuple(lot.saleable_units for lot in clean["active_lots"])
    prices = calculate_selling_prices(clean["list_price_inr"], actions)
    risk_probability = float(config.get("spoilage_probability_per_open_day", 0.025))
    waste_penalty = float(config.get("waste_penalty_per_unit_inr", 0.0))
    expiring = tuple(lot.expiry_at <= periods[0].next_open for lot in clean["active_lots"])
    output = []
    for idx, action in enumerate(actions):
        forecast = adapter.provider(0, state, idx)
        mean = float(forecast["expected_demand"])
        expected_sales = expected_revenue = expected_spoilage = expected_expiry = expected_disposal = expected_inventory = 0.0
        for demand_units, demand_probability in poisson_demand_outcomes(mean, sum(state)):
            sold = _fefo_sales(state, demand_units, clean["active_lots"], periods[0].start)
            sale_units = sum(sold)
            expected_sales += demand_probability * sale_units
            expected_revenue += demand_probability * float(prices[idx]) * sale_units
            remaining = tuple(state[i] - sold[i] for i in range(len(state)))
            for next_state, risk_prob, spoiled, expired, disposal, _ in _risk_branches(
                remaining, expiring, clean["active_lots"], risk_probability
            ):
                branch_probability = demand_probability * risk_prob
                expected_spoilage += branch_probability * spoiled
                expected_expiry += branch_probability * expired
                expected_disposal += branch_probability * disposal
                expected_inventory += branch_probability * sum(next_state)
        revenue = expected_revenue
        waste = expected_spoilage + expected_expiry
        output.append({
            "markdown_fraction": float(action),
            "selling_price_inr": float(prices[idx]),
            "expected_demand_units_low_sensitivity": mean * float(config.get("demand_sensitivity_low_multiplier", 0.8)),
            "expected_demand_units_central": mean,
            "expected_demand_units_high_sensitivity": mean * float(config.get("demand_sensitivity_high_multiplier", 1.2)),
            "expected_fulfilled_sales_units": float(expected_sales),
            "expected_revenue_inr": float(revenue),
            "expected_disposal_expense_inr": float(expected_disposal),
            "projected_spoilage_units": float(expected_spoilage),
            "projected_expiry_units": float(expected_expiry),
            "projected_waste_units": float(waste),
            "immediate_incremental_value_inr": float(revenue - expected_disposal - waste_penalty * waste),
            "projected_inventory_after_interval_units": float(expected_inventory),
            "training_support_rows_min": int(forecast["training_support_rows_min"]),
            "supported": bool(forecast["supported"]),
            "support_warnings": forecast["support_warnings"],
            "forecast_horizon": "hourly forecasts summed once for this open selling interval",
            "forecast_context": forecast["forecast_context"],
        })
    return json_safe({
        "store_id": clean["store_id"],
        "sku_id": clean["sku_id"],
        "decision_timestamp": clean["decision_ts"],
        "available_eligible_inventory_units": clean["saleable_units"],
        "candidate_evaluations": output,
        "supported_candidate_count": sum(item["supported"] for item in output),
        "unsupported_candidate_count": sum(not item["supported"] for item in output),
        "uncertainty_note": f"Low/high values use {config.get('demand_sensitivity_low_multiplier', 0.8):.0%}/{config.get('demand_sensitivity_high_multiplier', 1.2):.0%} multiplicative planning sensitivities; they are not calibrated confidence intervals.",
        "model_version": "unit2-v1.0",
    })


def optimize_markdown(
    context: Mapping[str, Any],
    *,
    project_root: str | Path | None = None,
    config_path: str | Path | None = None,
    max_state_count: int | None = None,
) -> dict[str, Any]:
    """Optimize a shared store/SKU price path across its individual eligible lots."""
    root = _root(project_root)
    config = _config(root, config_path)
    clean, errors = _normalize_context(context)
    if errors or clean is None:
        return _ineligible_result(context, errors)
    if clean["saleable_units"] <= 0:
        if clean["quarantined_units"]:
            status = "no_sale_quarantined_inventory"
        elif clean["expired_units_at_decision"]:
            status = "no_sale_expired_inventory"
        else:
            status = "no_sale_zero_inventory"
        return _no_sale_result(context, clean, status)

    actions = _config_actions(config)
    periods, period_issue = build_decision_periods(
        clean["decision_ts"], clean["active_lots"],
        opening_hour=int(config.get("opening_hour", 8)),
        closing_hour=int(config.get("closing_hour", 22)),
        max_horizon_days=int(config.get("max_planning_days", 14)),
    )
    if period_issue:
        return _ineligible_result(context, [period_issue])
    adapter = ForecastAdapter(
        clean["forecast_features"], clean["active_lots"], periods,
        project_root=root,
        list_price_inr=clean["list_price_inr"],
        markdown_actions=actions,
    )
    state = tuple(lot.saleable_units for lot in clean["active_lots"])
    probability = float(config.get("spoilage_probability_per_open_day", 0.025))
    terminal_fraction = float(config.get("terminal_inventory_value_fraction_of_unit_cost", 0.25))
    terminal_value = clean["unit_cost_inr"] * terminal_fraction
    try:
        result = solve_multi_lot_dp(
            clean["active_lots"], [period.as_dict() for period in periods],
            list_price_inr=clean["list_price_inr"],
            markdown_actions=actions,
            forecast_provider=adapter.provider,
            spoilage_probability_per_period=probability,
            waste_penalty_per_unit_inr=float(config.get("waste_penalty_per_unit_inr", 0.0)),
            terminal_inventory_value_per_unit_inr=terminal_value,
            minimum_selling_price_inr=config.get("minimum_selling_price_inr"),
            max_state_count=int(max_state_count or config.get("max_multi_lot_states", 100_000)),
        )
    except StateSpaceLimitError as exc:
        return _ineligible_result(context, [f"Bounded multi-lot DP stopped safely: {exc}"])

    support_audit: list[dict[str, Any]] = []
    warning_set: set[str] = set()
    for (period_idx, lot_state, action_idx), forecast in sorted(adapter._cache.items()):
        warning_set.update(forecast["support_warnings"])
        support_audit.append({
            "period_index": period_idx,
            "decision_ts": periods[period_idx].start.isoformat(),
            "eligible_inventory_state_units": int(sum(lot_state)),
            "inventory_by_lot": "|".join(map(str, lot_state)),
            "markdown_fraction": float(actions[action_idx]),
            "expected_demand_units": float(forecast["expected_demand"]),
            "training_support_rows_min": int(forecast["training_support_rows_min"]),
            "supported": bool(forecast["supported"]),
            "support_warnings": " | ".join(forecast["support_warnings"]),
        })

    if result.get("status") != "optimized":
        return json_safe({
            "store_id": clean["store_id"], "sku_id": clean["sku_id"],
            "product_name": clean["product_name"], "relevant_lot_ids": clean["relevant_lot_ids"],
            "decision_timestamp": clean["decision_ts"],
            "available_eligible_inventory_units": clean["saleable_units"],
            "current_markdown_fraction": clean["current_markdown_fraction"],
            "current_selling_price_inr": clean["current_selling_price_inr"],
            "recommended_markdown_fraction": None,
            "recommended_selling_price_inr": None,
            "recommendation_status": "review_required_unsupported_forecast",
            "human_review_required": True,
            "optimization_method": "bounded_multi_lot_dynamic_programming",
            "forecast_model_id": "synthetic_hist_gradient",
            "model_version": "unit2-v1.0",
            "forecast_support_warnings": sorted(warning_set) or [result.get("reason", "No supported action path.")],
            "support_audit": support_audit,
            "planning_assumptions": ["Unsupported forecast actions are excluded; no fallback markdown was selected."],
        })

    current_index = int(np.flatnonzero(np.isclose(actions, clean["current_markdown_fraction"], atol=1e-9, rtol=0))[0])
    current_forecast = adapter.provider(0, state, current_index)
    chosen_action = int(np.flatnonzero(np.isclose(actions, result["recommended_markdown_fraction"], atol=1e-9, rtol=0))[0])
    chosen_forecast = adapter.provider(0, state, chosen_action)
    disposal = float(result["expected_disposal_expense_inr"])
    expected_revenue = float(result["expected_revenue_inr"])
    net_profit = expected_revenue - disposal - float(clean["acquisition_cost_inr"])
    remaining_hours = min((lot.expiry_at - clean["decision_ts"]).total_seconds() / 3600 for lot in clean["active_lots"])
    current_price = clean["current_selling_price_inr"]
    schedule = result["schedule"]
    summary = {
        "store_id": clean["store_id"],
        "sku_id": clean["sku_id"],
        "product_name": clean["product_name"],
        "relevant_lot_ids": clean["relevant_lot_ids"],
        "decision_timestamp": clean["decision_ts"],
        "available_eligible_inventory_units": int(clean["saleable_units"]),
        "physical_inventory_units": int(clean["physical_units"]),
        "quarantined_inventory_units": int(clean["quarantined_units"]),
        "expired_inventory_units_at_decision": int(clean["expired_units_at_decision"]),
        "remaining_shelf_life_hours": float(remaining_hours),
        "list_price_inr": float(clean["list_price_inr"]),
        "current_markdown_fraction": float(clean["current_markdown_fraction"]),
        "current_selling_price_inr": float(current_price),
        "recommended_markdown_fraction": float(result["recommended_markdown_fraction"]),
        "recommended_selling_price_inr": float(result["recommended_price_inr"]),
        "expected_demand_units_current_markdown_first_interval": float(current_forecast["expected_demand"]),
        "expected_demand_units_recommended_first_interval": float(chosen_forecast["expected_demand"]),
        "projected_fulfilled_sales_units": float(result["expected_fulfilled_sales_units"]),
        "projected_remaining_inventory_units": float(result["terminal_inventory_units"]),
        "projected_physical_expiry_units": float(result["expected_expiry_units"]),
        "projected_probabilistic_spoilage_units": float(result["expected_spoilage_units"]),
        "projected_waste_within_horizon_units": float(result["expected_waste_units"]),
        "projected_revenue_inr": expected_revenue,
        "expected_disposal_expense_inr": disposal,
        "unit_acquisition_cost_inr": float(clean["unit_cost_inr"]),
        "acquisition_cost_inr": float(clean["acquisition_cost_inr"]),
        "incremental_decision_value_inr": float(result["incremental_decision_value_inr"]),
        "projected_net_profit_inr": float(net_profit),
        "forecast_model_id": "synthetic_hist_gradient",
        "model_version": "unit2-v1.0",
        "optimization_method": "bounded_multi_lot_dynamic_programming",
        "forecast_support_warnings": sorted(warning_set),
        "selected_first_action_supported": bool(chosen_forecast["supported"]),
        "support_audit": support_audit,
        "recommendation_status": "recommendation_available_for_human_review",
        "human_review_required": True,
        "is_autonomous_pricing": False,
        "is_causal_price_effect": False,
        "planning_assumptions": [
            "One markdown action is shared across this store/SKU for each daily open interval; SKU demand is forecast once and allocated FEFO across lots.",
            "Hourly forecasts advance the clock and remaining shelf life; decision-time lag_sales_24h, rolling mean, weather and footfall stay frozen while stock and within-interval lag_sales_1h are recursively projected.",
            "Fractional daily mean demand uses an uncalibrated Poisson count scenario; demand at or above available SKU stock is grouped exactly for fulfillment.",
            f"The configurable synthetic per-day spoilage probability is {probability:.4f}; quarantine remains ineligible and is not counted as physical waste.",
            "Acquisition is sunk in the DP and charged once only in projected cohort net profit; disposal is a per-unit INR event expense from the product master.",
            "Any terminal inventory beyond the bounded horizon receives a configured continuation value; it is not incorrectly called expiry waste.",
            "Forecast markdown associations are simulation estimates, not causal counterfactuals; this is decision support, not food-safety certification.",
        ],
        "candidate_evaluations": [],
        "projected_schedule": schedule,
        "dynamic_programming": {
            "state_definition": result["state_definition"],
            "demand_discretization": result["demand_discretization"],
            "tie_break_rule": result["tie_break_rule"],
            "initial_state": result["initial_state"],
            "state_count_bound": result["state_count_bound"],
            "value_table": result["value_table"],
            "action_table": result["action_table"],
        },
    }
    candidate_eval = evaluate_markdown_actions(context, project_root=root, config_path=config_path)
    summary["candidate_evaluations"] = candidate_eval.get("candidate_evaluations", [])
    return json_safe(summary)


def reconstruct_schedule(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the JSON-safe projected schedule saved in an optimizer result."""
    schedule = result.get("projected_schedule", result.get("schedule", []))
    if not isinstance(schedule, Sequence) or isinstance(schedule, (str, bytes)):
        raise ValueError("optimizer result has no projected schedule")
    return json_safe(list(schedule))

