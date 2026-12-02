"""Backward-induction reference solver for one lot and a bounded demand horizon."""
from __future__ import annotations

from math import comb
from typing import Any, Sequence

import numpy as np

from .pricing import calculate_selling_prices
from .vectorized_engine import vectorized_action_rewards


def binomial_survivor_outcomes(units: int, spoilage_probability: float) -> list[tuple[int, float]]:
    """Exact count outcomes when each unsold unit independently spoils."""
    n = int(units)
    p = float(spoilage_probability)
    if n < 0 or not 0.0 <= p <= 1.0:
        raise ValueError("units must be non-negative and spoilage probability in [0, 1]")
    if n == 0 or p == 0.0:
        return [(n, 1.0)]
    if p == 1.0:
        return [(0, 1.0)]
    outcomes = []
    for survivors in range(n + 1):
        probability = comb(n, survivors) * (1.0 - p) ** survivors * p ** (n - survivors)
        if probability > 0.0:
            outcomes.append((survivors, float(probability)))
    return outcomes


def _demand_outcomes(mean: float) -> list[tuple[int, float]]:
    lower = int(np.floor(mean))
    fraction = float(mean - lower)
    if fraction <= 1e-12:
        return [(lower, 1.0)]
    return [(lower, 1.0 - fraction), (lower + 1, fraction)]


def _broadcast_cube(values: np.ndarray, periods: int, inventory_states: int, actions: int, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.shape == (periods, actions):
        array = np.broadcast_to(array[:, None, :], (periods, inventory_states, actions))
    if array.shape != (periods, inventory_states, actions):
        raise ValueError(f"{name} must have shape ({periods}, {actions}) or ({periods}, {inventory_states}, {actions})")
    return array


def solve_single_lot_dp(
    expected_demand: np.ndarray,
    *,
    initial_inventory: int,
    list_price_inr: float,
    markdown_actions: Sequence[float],
    disposal_cost_per_unit_inr: float,
    expires_after_period: Sequence[bool],
    support_mask: np.ndarray | None = None,
    minimum_selling_price_inr: float | None = None,
    spoilage_probability_per_period: float | Sequence[float] = 0.0,
    waste_penalty_per_unit_inr: float = 0.0,
    terminal_inventory_value_per_unit_inr: float = 0.0,
) -> dict[str, Any]:
    """Solve the exact finite-horizon one-lot problem by backward induction.

    State is remaining integer units; action is an allowed markdown. Fractional
    model demand is represented by its floor/ceil integer outcomes with
    probabilities that preserve its mean. This makes expected fulfilled sales
    exact for that two-point approximation. Per-unit spoilage is modeled with a
    binomial transition. Acquisition cost is sunk and is excluded from the
    recurrence. Unsold stock is disposed only on periods whose expiry boundary
    is true; a non-expiring horizon end receives the supplied continuation value.

    The value table has shape (periods + 1, inventory states). The accompanying
    vectorized immediate reward cube has shape (periods, inventory states,
    markdown actions).
    """
    if isinstance(initial_inventory, bool) or int(initial_inventory) != initial_inventory or initial_inventory < 0:
        raise ValueError("initial_inventory must be a non-negative integer")
    q0 = int(initial_inventory)
    actions = np.asarray(markdown_actions, dtype=np.float64)
    prices = calculate_selling_prices(list_price_inr, actions)
    demand = np.asarray(expected_demand, dtype=np.float64)
    if demand.ndim not in (2, 3) or demand.shape[-1] != len(actions):
        raise ValueError("expected_demand must have shape (periods, actions) or (periods, states, actions)")
    if not np.isfinite(demand).all() or (demand < 0).any():
        raise ValueError("expected_demand must be finite and non-negative")
    n_periods = int(demand.shape[0])
    n_states = q0 + 1
    demand = _broadcast_cube(demand, n_periods, n_states, len(actions), "expected_demand").astype(np.float64)
    expiry = np.asarray(expires_after_period, dtype=bool)
    if expiry.shape != (n_periods,):
        raise ValueError("expires_after_period must have one flag per period")
    mask = np.ones((n_periods, n_states, len(actions)), dtype=bool)
    if support_mask is not None:
        mask &= _broadcast_cube(np.asarray(support_mask, dtype=bool), n_periods, n_states, len(actions), "support_mask")
    if minimum_selling_price_inr is not None:
        minimum = float(minimum_selling_price_inr)
        if not np.isfinite(minimum) or minimum < 0:
            raise ValueError("minimum_selling_price_inr must be finite and non-negative")
        mask &= prices[None, None, :] >= minimum - 1e-9

    risk = np.asarray(spoilage_probability_per_period, dtype=np.float64)
    if risk.ndim == 0:
        risk = np.full(n_periods, float(risk))
    if risk.shape != (n_periods,) or not np.isfinite(risk).all() or (risk < 0).any() or (risk > 1).any():
        raise ValueError("spoilage probability must be a [0, 1] scalar or one value per period")
    disposal = float(disposal_cost_per_unit_inr)
    penalty = float(waste_penalty_per_unit_inr)
    terminal = float(terminal_inventory_value_per_unit_inr)
    for value, name in ((disposal, "disposal_cost_per_unit_inr"), (penalty, "waste_penalty_per_unit_inr"), (terminal, "terminal_inventory_value_per_unit_inr")):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")

    inventory_states = np.arange(n_states, dtype=np.int64)
    reward_cube = vectorized_action_rewards(
        demand, list_price_inr, actions, inventory_states, disposal,
        expires_after_period=bool(expiry[-1]), waste_penalty_per_unit_inr=penalty,
    )
    values = np.full((n_periods + 1, n_states), -np.inf, dtype=np.float64)
    values[n_periods] = terminal * inventory_states
    action_table = np.full((n_periods, n_states), -1, dtype=np.int64)

    for period in range(n_periods - 1, -1, -1):
        values[period, 0] = 0.0
        for q in range(1, n_states):
            action_values = np.full(len(actions), -np.inf, dtype=np.float64)
            for action_idx in range(len(actions)):
                if not mask[period, q, action_idx]:
                    continue
                total = 0.0
                feasible = True
                mean = float(demand[period, q, action_idx])
                for realized_demand, demand_probability in _demand_outcomes(mean):
                    if demand_probability <= 0.0:
                        continue
                    sold = min(q, realized_demand)
                    left = q - sold
                    revenue = prices[action_idx] * sold
                    for survivors, survival_probability in binomial_survivor_outcomes(left, risk[period]):
                        probability = demand_probability * survival_probability
                        if probability <= 0.0:
                            continue
                        spoiled = left - survivors
                        expired = survivors if expiry[period] else 0
                        waste = spoiled + expired
                        expense = disposal * waste + penalty * waste
                        if expiry[period]:
                            continuation = 0.0
                        elif period + 1 < n_periods:
                            continuation = values[period + 1, survivors]
                        else:
                            continuation = terminal * survivors
                        if not np.isfinite(continuation):
                            feasible = False
                            break
                        total += probability * (revenue - expense + continuation)
                    if not feasible:
                        break
                if feasible:
                    action_values[action_idx] = total
            feasible_actions = np.flatnonzero(np.isfinite(action_values))
            if feasible_actions.size:
                # Actions are kept in configured ascending order. np.argmax's
                # first-maximum behavior makes ties prefer the smaller markdown.
                best_idx = int(feasible_actions[np.argmax(action_values[feasible_actions])])
                action_table[period, q] = best_idx
                values[period, q] = action_values[best_idx]

    first_action = int(action_table[0, q0]) if n_periods and q0 > 0 else -1
    return {
        "values": values,
        "action_table": action_table,
        "reward_tensor": reward_cube,
        "expected_demand": demand,
        "support_mask": mask,
        "markdown_actions": actions,
        "prices_inr": prices,
        "inventory_states": inventory_states,
        "initial_inventory": q0,
        "recommended_action_index": first_action,
        "recommended_markdown_fraction": float(actions[first_action]) if first_action >= 0 else None,
        "recommended_price_inr": float(prices[first_action]) if first_action >= 0 else None,
        "incremental_decision_value_inr": float(values[0, q0]) if n_periods else float(terminal * q0),
        "status": "optimized" if first_action >= 0 else ("no_sale" if q0 == 0 else "manual_review"),
        "state_definition": "integer units remaining in the single eligible lot",
        "demand_discretization": "floor/ceil two-point outcomes preserve each fractional model mean; not a calibrated count distribution",
        "tie_break_rule": "lowest configured markdown among equal values",
    }

