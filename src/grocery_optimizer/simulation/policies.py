"""Simulation-only pricing policies, reusing the frozen Phase 2 and Unit III code."""
from __future__ import annotations

from time import perf_counter
from typing import Any, Mapping

import numpy as np
import pandas as pd

from grocery_optimizer.optimization.recommendations import optimize_markdown
from grocery_optimizer.scenario.simulator import _markdown
from grocery_optimizer.simulation.random_inputs import keyed_rng


def _baseline_action(lots: list[Any], at: pd.Timestamp, config: Mapping[str, Any], seed_parts: tuple[Any, ...]) -> tuple[float, str, float | None]:
    return _markdown(
        lots,
        at,
        [float(v) for v in config["allowed_markdowns"]],
        config["markdown_assumptions"],
        keyed_rng(*seed_parts),
    )


def _failure_class(status: str, messages: list[str]) -> str:
    text = " ".join([status, *messages]).casefold()
    if "state" in text and ("limit" in text or "bound" in text):
        return "state_space_limit"
    if "expiry" in text and ("boundary" in text or "interval" in text):
        return "expiry_boundary"
    if "support" in text or "unsupported" in text:
        return "unsupported_forecast"
    return "optimizer_review_required"


def choose_simulated_price(
    policy: str,
    *,
    store_id: str,
    product: Mapping[str, Any],
    lots: list[Any],
    at: pd.Timestamp,
    features: Mapping[str, Any],
    config: Mapping[str, Any],
    project_root: Any,
    optimizer_config: str,
    seed_parts: tuple[Any, ...],
    max_state_count: int,
) -> dict[str, Any]:
    """Choose one shared SKU price for the day; optimizer actions remain review-only."""
    started = perf_counter()
    allowed = [float(v) for v in config["allowed_markdowns"]]
    eligible = [lot for lot in lots if lot.received_at <= at < lot.expiry_at and lot.saleable_qty > 0]
    if not eligible:
        return {
            "policy": policy, "markdown_fraction": 0.0, "price_inr": float(product["list_price_inr"]),
            "status": "no_sale_zero_eligible_stock", "decision_kind": "no_sale", "fallback": False,
            "review_required": policy == "optimized", "execution_seconds": perf_counter() - started,
            "remaining_hours_at_decision": None,
        }

    if policy == "baseline":
        markdown, status, remaining = _baseline_action(lots, at, config, seed_parts)
        return {
            "policy": policy, "markdown_fraction": float(markdown),
            "price_inr": round(float(product["list_price_inr"]) * (1.0 - markdown), 2),
            "status": status, "decision_kind": "baseline_rule", "fallback": False,
            "review_required": False, "execution_seconds": perf_counter() - started,
            "remaining_hours_at_decision": remaining,
        }
    if policy != "optimized":
        raise ValueError(f"unknown pricing policy {policy!r}")

    lot_context = [
        {
            "eligibility_known": True,
            "lot_id": lot.lot_id,
            "received_at": lot.received_at,
            "expiry_at": lot.expiry_at,
            "physical_units": int(lot.remaining_qty),
            "saleable_units": int(lot.saleable_qty),
            "quarantined_units": int(lot.quarantined_qty),
            "unit_cost_inr": float(lot.unit_cost_inr),
            "disposal_cost_per_unit_inr": float(lot.disposal_cost_inr),
        }
        for lot in lots
    ]
    context = {
        "store_id": store_id,
        "sku_id": str(product["sku_id"]),
        "product_name": str(product["name"]),
        "decision_ts": at,
        "list_price_inr": float(product["list_price_inr"]),
        "unit_cost_inr": float(product["unit_cost_inr"]),
        "disposal_cost_per_unit_inr": float(product["disposal_cost_inr"]),
        "current_markdown_fraction": 0.0,
        "forecast_features": dict(features),
        "lots": lot_context,
    }
    result: dict[str, Any]
    try:
        result = optimize_markdown(
            context, project_root=project_root, config_path=optimizer_config,
            max_state_count=max_state_count,
        )
        messages = [str(item) for item in result.get("forecast_support_warnings", [])]
        supported = bool(result.get("selected_first_action_supported", False))
        if result.get("recommendation_status") == "recommendation_available_for_human_review" and supported:
            markdown = float(result["recommended_markdown_fraction"])
            if not any(np.isclose(markdown, choice, atol=1e-9, rtol=0.0) for choice in allowed):
                raise ValueError("optimizer returned an action outside the frozen Unit III action set")
            return {
                "policy": policy, "markdown_fraction": markdown,
                "price_inr": round(float(product["list_price_inr"]) * (1.0 - markdown), 2),
                "status": "hypothetical_approval_applied",
                "decision_kind": "supported_optimizer_recommendation", "fallback": False,
                "review_required": True, "execution_seconds": perf_counter() - started,
                "remaining_hours_at_decision": float(result.get("remaining_shelf_life_hours", np.nan)),
                "optimizer_status": result.get("recommendation_status"),
                "optimizer_method": result.get("optimization_method"),
                "optimizer_warnings": messages,
                "projected_demand_units": result.get("expected_demand_units_recommended_first_interval"),
            }
        messages.extend(str(item) for item in result.get("planning_assumptions", []))
        status = str(result.get("recommendation_status", "review_required"))
        failure = _failure_class(status, messages)
    except Exception as exc:  # Fail closed to the existing eligible rule, with an audit row.
        status = f"optimizer_exception:{type(exc).__name__}:{exc}"
        messages = [status]
        failure = _failure_class(status, messages)

    markdown, baseline_status, remaining = _baseline_action(lots, at, config, seed_parts)
    return {
        "policy": policy, "markdown_fraction": float(markdown),
        "price_inr": round(float(product["list_price_inr"]) * (1.0 - markdown), 2),
        "status": f"fallback_{failure}:{status}", "decision_kind": failure, "fallback": True,
        "fallback_policy": "Phase 2 expiry-band rule",
        "fallback_rule_status": baseline_status, "review_required": True,
        "execution_seconds": perf_counter() - started,
        "remaining_hours_at_decision": remaining, "optimizer_warnings": messages,
    }
