from __future__ import annotations

import itertools

import numpy as np

from grocery_optimizer.optimization.dynamic_programming import solve_single_lot_dp


def test_small_dp_matches_exhaustive_action_sequence():
    actions = np.array([0.0, 0.5])
    means = np.array([[1.0, 2.0], [2.0, 1.0]])
    result = solve_single_lot_dp(
        means,
        initial_inventory=2,
        list_price_inr=10,
        markdown_actions=actions,
        disposal_cost_per_unit_inr=1,
        expires_after_period=[False, True],
    )
    prices = 10 * (1 - actions)
    path_values = []
    for path in itertools.product(range(2), repeat=2):
        stock = 2
        value = 0.0
        for period, action in enumerate(path):
            sold = min(stock, int(means[period, action]))
            stock -= sold
            value += prices[action] * sold
            if period == 1:
                value -= stock
        path_values.append(value)
    assert np.isclose(result["incremental_decision_value_inr"], max(path_values))
    assert result["values"].shape == (3, 3)
    assert result["action_table"].shape == (2, 3)
    assert result["reward_tensor"].shape == (2, 3, 2)


def test_non_expiring_horizon_uses_terminal_value_and_does_not_call_stock_waste():
    result = solve_single_lot_dp(
        np.array([[0.0]]), initial_inventory=3, list_price_inr=10,
        markdown_actions=[0.0], disposal_cost_per_unit_inr=2.0,
        expires_after_period=[False], terminal_inventory_value_per_unit_inr=4.0,
    )
    assert result["incremental_decision_value_inr"] == 12.0
    assert result["status"] == "optimized"


def test_expired_remaining_inventory_pays_disposal_cost_once():
    result = solve_single_lot_dp(
        np.array([[0.0]]), initial_inventory=2, list_price_inr=10,
        markdown_actions=[0.0], disposal_cost_per_unit_inr=1.25,
        expires_after_period=[True],
    )
    assert np.isclose(result["incremental_decision_value_inr"], -2.5)


def test_zero_inventory_and_all_unsupported_actions_are_explicit():
    empty = solve_single_lot_dp(
        np.zeros((1, 1)), initial_inventory=0, list_price_inr=10,
        markdown_actions=[0.0], disposal_cost_per_unit_inr=1,
        expires_after_period=[True],
    )
    assert empty["status"] == "no_sale"
    blocked = solve_single_lot_dp(
        np.ones((1, 1)), initial_inventory=1, list_price_inr=10,
        markdown_actions=[0.0], disposal_cost_per_unit_inr=1,
        expires_after_period=[True], support_mask=np.zeros((1, 1), dtype=bool),
    )
    assert blocked["status"] == "manual_review"
    assert blocked["recommended_markdown_fraction"] is None


def test_fractional_expected_demand_is_not_rounded_before_reference_dp():
    result = solve_single_lot_dp(
        np.array([[1.7]]), initial_inventory=2, list_price_inr=10,
        markdown_actions=[0.0], disposal_cost_per_unit_inr=1,
        expires_after_period=[True],
    )
    assert result["expected_demand"][0, 2, 0] == 1.7
    assert "floor/ceil" in result["demand_discretization"]
