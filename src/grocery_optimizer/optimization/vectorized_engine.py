"""Broadcasted economic reward calculations for the markdown DP."""
from __future__ import annotations

from typing import Any

import numpy as np

from .pricing import calculate_selling_prices


def demand_outcomes(expected_demand: np.ndarray | float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-point integer demand distribution whose mean equals a fractional forecast.

    A forecast μ becomes floor(μ) with probability 1-frac(μ), otherwise ceil(μ).
    This preserves the model mean and makes E[min(D, q)] exact for this deliberately
    simple distribution. It is a planning approximation, not a fitted demand law.
    """
    mean = np.asarray(expected_demand, dtype=np.float64)
    if not np.isfinite(mean).all() or (mean < 0).any():
        raise ValueError("expected demand must be finite and non-negative")
    lower = np.floor(mean).astype(np.int64)
    fraction = np.subtract(mean, lower)
    upper = lower + (fraction > 0).astype(np.int64)
    return lower, upper, fraction


def vectorized_action_rewards(
    expected_demand: np.ndarray,
    list_price_inr: float,
    markdown_actions: np.ndarray,
    inventory_states: np.ndarray,
    disposal_cost_per_unit_inr: float,
    *,
    expires_after_period: bool = False,
    waste_penalty_per_unit_inr: float = 0.0,
) -> np.ndarray:
    """Expected immediate reward with shape (periods, inventory states, actions).

    Demand can have shape (periods, actions) or (periods, inventory, actions).
    Inventory is broadcast across time/action dimensions. Expected sales use the
    floor/ceil distribution rather than min(E[D], q).
    """
    means = np.asarray(expected_demand, dtype=np.float64)
    q = np.asarray(inventory_states, dtype=np.float64)
    actions = np.asarray(markdown_actions, dtype=np.float64)
    if means.ndim not in (2, 3) or q.ndim != 1 or actions.ndim != 1:
        raise ValueError("expected demand must be 2D/3D; inventory and actions must be vectors")
    if means.shape[-1] != actions.size or not np.isfinite(means).all() or (means < 0).any():
        raise ValueError("expected demand must be finite and non-negative, with matching action shapes")
    if not np.isfinite(q).all() or (q < 0).any():
        raise ValueError("inventory states must be finite and non-negative")
    prices = calculate_selling_prices(list_price_inr, actions)
    low, high, probability_high = demand_outcomes(means)
    if means.ndim == 2:
        low, high, probability_high = (x[:, None, :] for x in (low, high, probability_high))
        means = means[:, None, :]
    q3 = q[None, :, None]
    p3 = prices[None, None, :]
    sales_low = np.minimum(q3, low)
    sales_high = np.minimum(q3, high)
    p_high = probability_high
    expected_sales = np.add(np.multiply(1.0 - p_high, sales_low), np.multiply(p_high, sales_high))
    revenue = np.multiply(p3, expected_sales)
    if expires_after_period:
        waste_low = np.maximum(np.subtract(q3, sales_low), 0.0)
        waste_high = np.maximum(np.subtract(q3, sales_high), 0.0)
        expected_waste = np.add(np.multiply(1.0 - p_high, waste_low), np.multiply(p_high, waste_high))
        revenue = np.subtract(revenue, np.multiply(float(disposal_cost_per_unit_inr), expected_waste))
        revenue = np.subtract(revenue, np.multiply(float(waste_penalty_per_unit_inr), expected_waste))
    return np.asarray(revenue, dtype=np.float64)


def scalar_action_rewards(
    expected_demand: np.ndarray,
    list_price_inr: float,
    markdown_actions: np.ndarray,
    inventory_states: np.ndarray,
    disposal_cost_per_unit_inr: float,
    *,
    expires_after_period: bool = False,
    waste_penalty_per_unit_inr: float = 0.0,
) -> np.ndarray:
    """Small, readable scalar reference used to verify vectorized results."""
    means = np.asarray(expected_demand, dtype=float)
    if means.ndim == 2:
        means = np.broadcast_to(means[:, None, :], (means.shape[0], len(inventory_states), means.shape[-1]))
    result = np.zeros(means.shape, dtype=np.float64)
    prices = calculate_selling_prices(list_price_inr, markdown_actions)
    for t in range(means.shape[0]):
        for q_idx, inventory in enumerate(inventory_states):
            for a_idx, price in enumerate(prices):
                mean = float(means[t, q_idx, a_idx])
                lower = int(np.floor(mean))
                fraction = mean - lower
                for demand, probability in ((lower, 1.0 - fraction), (lower + (fraction > 0), fraction)):
                    if probability <= 0:
                        continue
                    sold = min(int(inventory), int(demand))
                    waste = max(0, int(inventory) - sold) if expires_after_period else 0
                    result[t, q_idx, a_idx] += probability * (
                        float(price) * sold
                        - float(disposal_cost_per_unit_inr) * waste
                        - float(waste_penalty_per_unit_inr) * waste
                    )
    return result

