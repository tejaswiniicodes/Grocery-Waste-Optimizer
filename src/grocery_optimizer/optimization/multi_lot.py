"""Bounded shared-demand DP with per-lot expiry and FEFO transitions."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import comb
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from .pricing import calculate_selling_prices


class StateSpaceLimitError(ValueError):
    """Raised when the exact lot-state DP exceeds its configured safety bound."""


@dataclass(frozen=True)
class LotBucket:
    lot_id: str
    expiry_at: pd.Timestamp
    received_at: pd.Timestamp
    saleable_units: int
    physical_units: int
    quarantined_units: int
    unit_cost_inr: float
    disposal_cost_per_unit_inr: float


def poisson_demand_outcomes(mean: float, max_fulfillable_units: int) -> list[tuple[int, float]]:
    """Poisson count outcomes, merging all demand >= stock into one exact tail.

    The result preserves the expected count distribution and computes
    E[min(D, stock)] without replacing it with min(E[D], stock). The Poisson
    variance assumption is illustrative and is not estimated from held-out test.
    """
    rate = float(mean)
    cap = int(max_fulfillable_units)
    if not np.isfinite(rate) or rate < 0 or cap < 0:
        raise ValueError("Poisson rate and inventory cap must be finite and non-negative")
    if cap == 0:
        return [(0, 1.0)]
    probability = float(np.exp(-rate))
    outcomes: list[tuple[int, float]] = []
    total = 0.0
    current = probability
    for demand in range(cap):
        if demand == 0:
            current = probability
        else:
            current *= rate / demand
        outcomes.append((demand, float(current)))
        total += current
    tail = max(0.0, 1.0 - total)
    if tail > 0.0:
        outcomes.append((cap, tail))
    # At rate=0, the recurrence above yields all probability at demand zero.
    return outcomes


def _survivor_outcomes(units: int, probability: float) -> list[tuple[int, float]]:
    if units <= 0 or probability <= 0.0:
        return [(units, 1.0)]
    if probability >= 1.0:
        return [(0, 1.0)]
    return [
        (survivors, float(comb(units, survivors) * (1.0 - probability) ** survivors * probability ** (units - survivors)))
        for survivors in range(units + 1)
    ]


def _fefo_sales(state: tuple[int, ...], demand_units: int, lots: Sequence[LotBucket], at: pd.Timestamp) -> tuple[int, ...]:
    remaining = max(0, int(demand_units))
    sold = [0] * len(lots)
    order = sorted(range(len(lots)), key=lambda i: (lots[i].expiry_at, lots[i].received_at, lots[i].lot_id))
    for index in order:
        if remaining <= 0:
            break
        if lots[index].expiry_at <= at or state[index] <= 0:
            continue
        take = min(int(state[index]), remaining)
        sold[index] = take
        remaining -= take
    return tuple(sold)


def _risk_branches(
    remaining: tuple[int, ...],
    expiring: tuple[bool, ...],
    lots: Sequence[LotBucket],
    spoilage_probability: float,
) -> list[tuple[tuple[int, ...], float, int, int, float, dict[str, int]]]:
    """Return next states and expected waste accounting for independent unit risk."""
    per_lot: list[list[tuple[int, float]]] = []
    for i, units in enumerate(remaining):
        per_lot.append(_survivor_outcomes(units, spoilage_probability))
    branches = []
    for outcomes in product(*per_lot):
        probability = float(np.prod([outcome[1] for outcome in outcomes]))
        if probability <= 0.0:
            continue
        next_state: list[int] = []
        spoiled_total = expired_total = 0
        disposal = 0.0
        spoil_by_lot: dict[str, int] = {}
        for index, (survivors, _) in enumerate(outcomes):
            spoiled = int(remaining[index] - survivors)
            expired_units = int(survivors) if expiring[index] else 0
            spoiled_total += spoiled
            expired_total += expired_units
            disposal += (spoiled + expired_units) * lots[index].disposal_cost_per_unit_inr
            if spoiled:
                spoil_by_lot[lots[index].lot_id] = spoiled
            next_state.append(0 if expiring[index] else int(survivors))
        branches.append((tuple(next_state), probability, spoiled_total, expired_total, float(disposal), spoil_by_lot))
    return branches


def solve_multi_lot_dp(
    lots: Sequence[LotBucket],
    periods: Sequence[Mapping[str, Any]],
    *,
    list_price_inr: float,
    markdown_actions: Sequence[float],
    forecast_provider: Callable[[int, tuple[int, ...], int], Mapping[str, Any]],
    spoilage_probability_per_period: float | Sequence[float] = 0.0,
    waste_penalty_per_unit_inr: float = 0.0,
    terminal_inventory_value_per_unit_inr: float = 0.0,
    minimum_selling_price_inr: float | None = None,
    max_state_count: int = 100_000,
) -> dict[str, Any]:
    """Solve one shared store/SKU pricing problem over several FEFO lots.

    The state is a tuple of saleable units by lot, not duplicated SKU demand.
    Each day's model demand is queried once for the whole SKU state/action and
    allocated FEFO across its eligible lots. A small floor/ceil demand law and
    Poisson demand law and per-unit binomial spoilage law are integrated in expectation. The state cap
    makes this exact finite-state method safe for ordinary small lot groups.
    """
    if not lots or not periods:
        raise ValueError("at least one lot and one decision period are required")
    initial = tuple(int(lot.saleable_units) for lot in lots)
    if any(unit < 0 for unit in initial):
        raise ValueError("lot saleable units cannot be negative")
    state_count = int(np.prod(np.asarray(initial, dtype=np.int64) + 1, dtype=object))
    if state_count > int(max_state_count):
        raise StateSpaceLimitError(f"{state_count} lot states exceed the configured bound {max_state_count}")
    actions = np.asarray(markdown_actions, dtype=np.float64)
    prices = calculate_selling_prices(list_price_inr, actions)
    penalty = float(waste_penalty_per_unit_inr)
    terminal = float(terminal_inventory_value_per_unit_inr)
    if not np.isfinite(penalty) or penalty < 0 or not np.isfinite(terminal) or terminal < 0:
        raise ValueError("waste penalty and terminal value must be finite and non-negative")
    risks = np.asarray(spoilage_probability_per_period, dtype=np.float64)
    if risks.ndim == 0:
        risks = np.full(len(periods), float(risks))
    if risks.shape != (len(periods),) or not np.isfinite(risks).all() or (risks < 0).any() or (risks > 1).any():
        raise ValueError("spoilage probabilities must be in [0, 1] for each period")

    value_table: list[dict[tuple[int, ...], float]] = [dict() for _ in range(len(periods) + 1)]
    action_table: list[dict[tuple[int, ...], int]] = [dict() for _ in periods]

    @lru_cache(maxsize=None)
    def value(period_index: int, state: tuple[int, ...]) -> tuple[float, int]:
        if period_index >= len(periods):
            return terminal * sum(state), -1
        start = pd.Timestamp(periods[period_index]["start"])
        if sum(state) == 0:
            value_table[period_index][state] = 0.0
            action_table[period_index][state] = -1
            return 0.0, -1
        expiring = tuple(pd.Timestamp(lot.expiry_at) <= pd.Timestamp(periods[period_index]["next_open"]) for lot in lots)
        candidates = np.full(len(actions), -np.inf, dtype=np.float64)
        for action_idx in range(len(actions)):
            forecast = forecast_provider(period_index, state, action_idx)
            if not bool(forecast.get("supported", False)):
                continue
            mean = float(forecast["expected_demand"])
            if not np.isfinite(mean) or mean < 0:
                raise ValueError("forecast provider returned invalid expected demand")
            reward = 0.0
            feasible = True
            for demand_units, demand_probability in poisson_demand_outcomes(mean, sum(state)):
                if demand_probability <= 0:
                    continue
                sold = _fefo_sales(state, demand_units, lots, start)
                remaining = tuple(state[i] - sold[i] for i in range(len(lots)))
                revenue = float(prices[action_idx]) * sum(sold)
                for next_state, risk_probability, spoiled, expired, disposal, _ in _risk_branches(
                    remaining, expiring, lots, float(risks[period_index])
                ):
                    branch_probability = demand_probability * risk_probability
                    continuation, _ = value(period_index + 1, next_state)
                    if not np.isfinite(continuation):
                        feasible = False
                        break
                    waste_units = spoiled + expired
                    reward += branch_probability * (revenue - disposal - penalty * waste_units + continuation)
                if not feasible:
                    break
            if feasible:
                candidates[action_idx] = reward
        valid = np.flatnonzero(np.isfinite(candidates))
        if valid.size:
            best = int(valid[np.argmax(candidates[valid])])
            result = float(candidates[best]), best
        else:
            result = -np.inf, -1
        value_table[period_index][state] = result[0]
        action_table[period_index][state] = result[1]
        return result

    initial_value, first_action = value(0, initial)
    if first_action < 0 or not np.isfinite(initial_value):
        return {
            "status": "manual_review",
            "reason": "No fully supported action path exists from the current eligible lot state.",
            "values": value_table,
            "action_table": action_table,
            "initial_state": initial,
            "state_count_bound": state_count,
        }

    # Propagate a probability distribution through the selected state policy to
    # report expected outcomes. The displayed future action is the action at the
    # most probable state; the full state-contingent policy remains available.
    mass: dict[tuple[int, ...], float] = {initial: 1.0}
    schedule: list[dict[str, Any]] = []
    for t, period in enumerate(periods):
        next_mass: dict[tuple[int, ...], float] = {}
        expected_demand = expected_sales = expected_revenue = 0.0
        expected_spoiled = expected_expired = expected_disposal = 0.0
        expected_sales_by_lot = {lot.lot_id: 0.0 for lot in lots}
        action_mass = np.zeros(len(actions), dtype=np.float64)
        period_expiring = tuple(pd.Timestamp(lot.expiry_at) <= pd.Timestamp(period["next_open"]) for lot in lots)
        for state, state_probability in mass.items():
            if state_probability <= 0 or sum(state) == 0:
                next_mass[state] = next_mass.get(state, 0.0) + state_probability
                continue
            action_idx = action_table[t].get(state, -1)
            if action_idx < 0:
                continue
            action_mass[action_idx] += state_probability
            forecast = forecast_provider(t, state, action_idx)
            mean = float(forecast["expected_demand"])
            expected_demand += state_probability * mean
            for demand_units, demand_probability in poisson_demand_outcomes(mean, sum(state)):
                branch = state_probability * demand_probability
                sold = _fefo_sales(state, demand_units, lots, pd.Timestamp(period["start"]))
                expected_sales += branch * sum(sold)
                expected_revenue += branch * float(prices[action_idx]) * sum(sold)
                for i, units in enumerate(sold):
                    expected_sales_by_lot[lots[i].lot_id] += branch * units
                remaining = tuple(state[i] - sold[i] for i in range(len(lots)))
                for next_state, risk_probability, spoiled, expired, disposal, spoil_by_lot in _risk_branches(
                    remaining, period_expiring, lots, float(risks[t])
                ):
                    p = branch * risk_probability
                    next_mass[next_state] = next_mass.get(next_state, 0.0) + p
                    expected_spoiled += p * spoiled
                    expected_expired += p * expired
                    expected_disposal += p * disposal
        total_mass = sum(next_mass.values())
        if total_mass > 0:
            next_mass = {state: probability / total_mass for state, probability in next_mass.items()}
        modal_state, modal_probability = max(mass.items(), key=lambda item: (item[1], tuple(-x for x in item[0])))
        modal_action_idx = action_table[t].get(modal_state, -1)
        schedule.append({
            "period": int(t),
            "decision_ts": pd.Timestamp(period["start"]).isoformat(),
            "markdown_fraction": float(actions[modal_action_idx]) if modal_action_idx >= 0 else None,
            "selling_price_inr": float(prices[modal_action_idx]) if modal_action_idx >= 0 else None,
            "modal_state_inventory_by_lot": dict(zip((lot.lot_id for lot in lots), modal_state)),
            "modal_state_probability": float(modal_probability),
            "action_probability_by_markdown": {str(float(actions[i])): float(probability) for i, probability in enumerate(action_mass) if probability > 0},
            "expected_demand_units": float(expected_demand),
            "expected_fulfilled_sales_units": float(expected_sales),
            "expected_revenue_inr": float(expected_revenue),
            "expected_spoilage_units": float(expected_spoiled),
            "expected_expiry_units": float(expected_expired),
            "expected_waste_units": float(expected_spoiled + expected_expired),
            "expected_disposal_expense_inr": float(expected_disposal),
            "expected_inventory_by_lot_after_period": {
                lot.lot_id: float(sum(prob * state[i] for state, prob in next_mass.items()))
                for i, lot in enumerate(lots)
            },
            "expected_fefo_sales_by_lot": expected_sales_by_lot,
            "projected_context_type": "decision-time lags/weather/footfall frozen; clock, stock, and within-interval lag_sales_1h recursively projected",
        })
        mass = next_mass

    policy_tables = [
        {"period": t, "values": {"|".join(map(str, state)): float(val) for state, val in table.items()},
         "actions": {"|".join(map(str, state)): int(action) for state, action in action_table[t].items()}}
        for t, table in enumerate(value_table[:-1])
    ]
    return {
        "status": "optimized",
        "incremental_decision_value_inr": float(initial_value),
        "recommended_markdown_fraction": float(actions[first_action]),
        "recommended_price_inr": float(prices[first_action]),
        "initial_state": initial,
        "state_count_bound": state_count,
        "value_table": policy_tables,
        "action_table": [row["actions"] for row in policy_tables],
        "schedule": schedule,
        "expected_revenue_inr": float(sum(row["expected_revenue_inr"] for row in schedule)),
        "expected_fulfilled_sales_units": float(sum(row["expected_fulfilled_sales_units"] for row in schedule)),
        "expected_spoilage_units": float(sum(row["expected_spoilage_units"] for row in schedule)),
        "expected_expiry_units": float(sum(row["expected_expiry_units"] for row in schedule)),
        "expected_waste_units": float(sum(row["expected_waste_units"] for row in schedule)),
        "expected_disposal_expense_inr": float(sum(row["expected_disposal_expense_inr"] for row in schedule)),
        "terminal_inventory_units": float(sum(prob * sum(state) for state, prob in mass.items())),
        "state_definition": "remaining saleable units by lot; shared store/SKU demand allocated FEFO",
        "demand_discretization": "Poisson count scenario at the model's fractional daily mean; tail demand at or above available SKU stock is merged exactly for sales; dispersion is an uncalibrated assumption",
        "tie_break_rule": "lowest configured markdown among equal values",
    }

