"""Readable scalar and Numba kernels for FEFO simulation transitions."""
from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit, prange


def fefo_allocation_python(
    physical: np.ndarray,
    quarantined: np.ndarray,
    received_ns: np.ndarray,
    expiry_ns: np.ndarray,
    at_ns: int,
    demand_units: int,
) -> tuple[np.ndarray, int, int]:
    """Reference inventory-constrained FEFO sale over lots already expiry-sorted."""
    physical = np.asarray(physical, dtype=np.int64)
    quarantined = np.asarray(quarantined, dtype=np.int64)
    received_ns = np.asarray(received_ns, dtype=np.int64)
    expiry_ns = np.asarray(expiry_ns, dtype=np.int64)
    if not (physical.shape == quarantined.shape == received_ns.shape == expiry_ns.shape):
        raise ValueError("lot arrays must have matching shapes")
    if (physical < 0).any() or (quarantined < 0).any() or (quarantined > physical).any():
        raise ValueError("physical and quarantined quantities violate inventory bounds")
    requested = int(demand_units)
    if requested < 0:
        raise ValueError("demand_units must be non-negative")
    allocations = np.zeros(physical.size, dtype=np.int64)
    remaining = requested
    for index in range(physical.size):
        if received_ns[index] <= at_ns < expiry_ns[index]:
            eligible = max(0, int(physical[index] - quarantined[index]))
            taken = min(eligible, remaining)
            allocations[index] = taken
            remaining -= taken
            if remaining == 0:
                break
    fulfilled = requested - remaining
    return allocations, int(fulfilled), int(remaining)


@njit(cache=False)
def fefo_allocation_numba(
    physical: np.ndarray,
    quarantined: np.ndarray,
    received_ns: np.ndarray,
    expiry_ns: np.ndarray,
    at_ns: int,
    demand_units: int,
) -> tuple[np.ndarray, int, int]:
    allocations = np.zeros(physical.size, dtype=np.int64)
    remaining = demand_units
    for index in range(physical.size):
        if received_ns[index] <= at_ns and at_ns < expiry_ns[index]:
            eligible = physical[index] - quarantined[index]
            if eligible < 0:
                eligible = 0
            taken = eligible if eligible < remaining else remaining
            allocations[index] = taken
            remaining -= taken
            if remaining == 0:
                break
    return allocations, demand_units - remaining, remaining


def spoilage_counts_python(
    temp_uniforms: np.ndarray,
    other_uniforms: np.ndarray,
    temp_probability: float,
    other_probability: float,
) -> tuple[int, int]:
    temp_draws = np.asarray(temp_uniforms, dtype=np.float64)
    other_draws = np.asarray(other_uniforms, dtype=np.float64)
    if temp_draws.shape != other_draws.shape:
        raise ValueError("spoilage uniform arrays must have equal length")
    if not (0.0 <= temp_probability <= 1.0 and 0.0 <= other_probability <= 1.0):
        raise ValueError("spoilage probabilities must be in [0, 1]")
    temperature = 0
    other = 0
    for index, draw in enumerate(temp_draws):
        if draw < temp_probability:
            temperature += 1
        elif other_draws[index] < other_probability:
            other += 1
    return temperature, other


@njit(cache=False)
def spoilage_counts_numba(
    temp_uniforms: np.ndarray,
    other_uniforms: np.ndarray,
    temp_probability: float,
    other_probability: float,
) -> tuple[int, int]:
    temperature = 0
    other = 0
    for index in range(temp_uniforms.size):
        if temp_uniforms[index] < temp_probability:
            temperature += 1
        elif other_uniforms[index] < other_probability:
            other += 1
    return temperature, other


@njit(cache=False)
def _batch_replicate_kernel(
    initial_by_replicate: np.ndarray,
    receipts: np.ndarray,
    expiry_step: np.ndarray,
    demand: np.ndarray,
    prices: np.ndarray,
    spoil_temp_probability: np.ndarray,
    spoil_other_probability: np.ndarray,
    temp_uniforms: np.ndarray,
    other_uniforms: np.ndarray,
) -> np.ndarray:
    """Run independent inventory paths; output axes are replicate, day, metric."""
    reps, days, hours = demand.shape
    lots = initial_by_replicate.shape[1]
    output = np.zeros((reps, days, 7), dtype=np.float64)
    for replicate in range(reps):
        stock = initial_by_replicate[replicate].copy()
        for day in range(days):
            for lot in range(lots):
                stock[lot] += receipts[replicate, day, lot]
            daily_sales = 0.0
            daily_lost = 0.0
            daily_revenue = 0.0
            daily_expiry = 0.0
            for hour in range(hours):
                absolute_step = day * hours + hour
                requested = demand[replicate, day, hour]
                left = requested
                fulfilled = 0
                for lot in range(lots):
                    if expiry_step[replicate, lot] <= absolute_step:
                        daily_expiry += stock[lot]
                        stock[lot] = 0
                    if stock[lot] > 0 and expiry_step[replicate, lot] > absolute_step:
                        take = stock[lot] if stock[lot] < left else left
                        stock[lot] -= take
                        fulfilled += take
                        left -= take
                        if left <= 0:
                            break
                daily_sales += fulfilled
                daily_lost += left
                daily_revenue += fulfilled * prices[replicate, day, hour]
            for lot in range(lots):
                current = stock[lot]
                temp_waste = 0
                other_waste = 0
                for unit in range(current):
                    if temp_uniforms[replicate, day, lot, unit] < spoil_temp_probability[replicate, day, lot]:
                        temp_waste += 1
                    elif other_uniforms[replicate, day, lot, unit] < spoil_other_probability[replicate, day, lot]:
                        other_waste += 1
                stock[lot] -= temp_waste + other_waste
                output[replicate, day, 4] += temp_waste
                output[replicate, day, 5] += other_waste
            output[replicate, day, 0] = daily_sales
            output[replicate, day, 1] = daily_lost
            output[replicate, day, 2] = daily_revenue
            output[replicate, day, 3] = daily_expiry
            output[replicate, day, 6] = np.sum(stock)
    return output


@njit(cache=False, parallel=True)
def batch_simulate_parallel(
    initial_by_replicate: np.ndarray,
    receipts: np.ndarray,
    expiry_step: np.ndarray,
    demand: np.ndarray,
    prices: np.ndarray,
    spoil_temp_probability: np.ndarray,
    spoil_other_probability: np.ndarray,
    temp_uniforms: np.ndarray,
    other_uniforms: np.ndarray,
) -> np.ndarray:
    """Parallelize independent replicas; each replica's day/hour path stays serial."""
    reps, days, hours = demand.shape
    lots = initial_by_replicate.shape[1]
    output = np.zeros((reps, days, 7), dtype=np.float64)
    for replicate in prange(reps):
        stock = initial_by_replicate[replicate].copy()
        for day in range(days):
            for lot in range(lots):
                stock[lot] += receipts[replicate, day, lot]
            daily_sales = 0.0
            daily_lost = 0.0
            daily_revenue = 0.0
            daily_expiry = 0.0
            for hour in range(hours):
                absolute_step = day * hours + hour
                requested = demand[replicate, day, hour]
                left = requested
                fulfilled = 0
                for lot in range(lots):
                    if expiry_step[replicate, lot] <= absolute_step:
                        daily_expiry += stock[lot]
                        stock[lot] = 0
                    if stock[lot] > 0 and expiry_step[replicate, lot] > absolute_step:
                        take = stock[lot] if stock[lot] < left else left
                        stock[lot] -= take
                        fulfilled += take
                        left -= take
                        if left <= 0:
                            break
                daily_sales += fulfilled
                daily_lost += left
                daily_revenue += fulfilled * prices[replicate, day, hour]
            for lot in range(lots):
                current = stock[lot]
                temp_waste = 0
                other_waste = 0
                for unit in range(current):
                    if temp_uniforms[replicate, day, lot, unit] < spoil_temp_probability[replicate, day, lot]:
                        temp_waste += 1
                    elif other_uniforms[replicate, day, lot, unit] < spoil_other_probability[replicate, day, lot]:
                        other_waste += 1
                stock[lot] -= temp_waste + other_waste
                output[replicate, day, 4] += temp_waste
                output[replicate, day, 5] += other_waste
            output[replicate, day, 0] = daily_sales
            output[replicate, day, 1] = daily_lost
            output[replicate, day, 2] = daily_revenue
            output[replicate, day, 3] = daily_expiry
            output[replicate, day, 6] = np.sum(stock)
    return output


def batch_simulate_serial(*args: Any) -> np.ndarray:
    """Call the same compiled serial path for a controlled backend comparison."""
    return _batch_replicate_kernel(*args)


def batch_simulate_python(
    initial_by_replicate: np.ndarray,
    receipts: np.ndarray,
    expiry_step: np.ndarray,
    demand: np.ndarray,
    prices: np.ndarray,
    spoil_temp_probability: np.ndarray,
    spoil_other_probability: np.ndarray,
    temp_uniforms: np.ndarray,
    other_uniforms: np.ndarray,
) -> np.ndarray:
    """Transparent scalar-Python reference for compiled backend checks."""
    reps, days, hours = demand.shape
    lots = initial_by_replicate.shape[1]
    output = np.zeros((reps, days, 7), dtype=np.float64)
    for replicate in range(reps):
        stock = np.asarray(initial_by_replicate[replicate], dtype=np.int64).copy()
        for day in range(days):
            stock += receipts[replicate, day]
            daily_sales = daily_lost = daily_revenue = daily_expiry = 0.0
            for hour in range(hours):
                step = day * hours + hour
                left = int(demand[replicate, day, hour])
                requested = left
                fulfilled = 0
                for lot in range(lots):
                    if expiry_step[replicate, lot] <= step and stock[lot] > 0:
                        daily_expiry += int(stock[lot])
                        stock[lot] = 0
                    if stock[lot] > 0 and expiry_step[replicate, lot] > step and left > 0:
                        take = min(int(stock[lot]), left)
                        stock[lot] -= take
                        fulfilled += take
                        left -= take
                daily_sales += fulfilled
                daily_lost += left
                daily_revenue += fulfilled * prices[replicate, day, hour]
                if requested < 0:
                    raise ValueError("demand cannot be negative")
            for lot in range(lots):
                temp_count = other_count = 0
                probability_t = float(spoil_temp_probability[replicate, day, lot])
                probability_o = float(spoil_other_probability[replicate, day, lot])
                for unit in range(int(stock[lot])):
                    if temp_uniforms[replicate, day, lot, unit] < probability_t:
                        temp_count += 1
                    elif other_uniforms[replicate, day, lot, unit] < probability_o:
                        other_count += 1
                stock[lot] -= temp_count + other_count
                output[replicate, day, 4] += temp_count
                output[replicate, day, 5] += other_count
            output[replicate, day, 0] = daily_sales
            output[replicate, day, 1] = daily_lost
            output[replicate, day, 2] = daily_revenue
            output[replicate, day, 3] = daily_expiry
            output[replicate, day, 6] = int(stock.sum())
    return output


def batch_simulate_numpy(
    initial_by_replicate: np.ndarray,
    receipts: np.ndarray,
    expiry_step: np.ndarray,
    demand: np.ndarray,
    prices: np.ndarray,
    spoil_temp_probability: np.ndarray,
    spoil_other_probability: np.ndarray,
    temp_uniforms: np.ndarray,
    other_uniforms: np.ndarray,
) -> np.ndarray:
    """Vectorize across independent replicates; preserve each path's time/FEFO order."""
    reps, days, hours = demand.shape
    lots = initial_by_replicate.shape[1]
    stock = np.asarray(initial_by_replicate, dtype=np.int64).copy()
    output = np.zeros((reps, days, 7), dtype=np.float64)
    replicate_ix = np.arange(reps)
    unit_ix = np.arange(temp_uniforms.shape[3])
    for day in range(days):
        stock += receipts[:, day, :]
        daily_sales = np.zeros(reps, dtype=np.float64)
        daily_lost = np.zeros(reps, dtype=np.float64)
        daily_revenue = np.zeros(reps, dtype=np.float64)
        daily_expiry = np.zeros(reps, dtype=np.float64)
        for hour in range(hours):
            step = day * hours + hour
            left = demand[:, day, hour].astype(np.int64, copy=True)
            requested = left.copy()
            fulfilled = np.zeros(reps, dtype=np.int64)
            for lot in range(lots):
                expired = (expiry_step[:, lot] <= step) & (stock[:, lot] > 0)
                daily_expiry += np.where(expired, stock[:, lot], 0)
                stock[expired, lot] = 0
                available = np.where(expiry_step[:, lot] > step, stock[:, lot], 0)
                take = np.minimum(available, left)
                stock[:, lot] -= take
                fulfilled += take
                left -= take
            daily_sales += fulfilled
            daily_lost += left
            daily_revenue += fulfilled * prices[:, day, hour]
        for lot in range(lots):
            active_units = unit_ix[None, :] < stock[:, lot, None]
            temp_mask = active_units & (temp_uniforms[:, day, lot, :] < spoil_temp_probability[:, day, lot, None])
            other_mask = active_units & ~temp_mask & (other_uniforms[:, day, lot, :] < spoil_other_probability[:, day, lot, None])
            temp_counts = temp_mask.sum(axis=1)
            other_counts = other_mask.sum(axis=1)
            stock[:, lot] -= temp_counts + other_counts
            output[:, day, 4] += temp_counts
            output[:, day, 5] += other_counts
        output[:, day, 0] = daily_sales
        output[:, day, 1] = daily_lost
        output[:, day, 2] = daily_revenue
        output[:, day, 3] = daily_expiry
        output[:, day, 6] = stock.sum(axis=1)
    return output
