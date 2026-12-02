"""Measured NumPy memory-order, stride, view/copy, and access demonstrations."""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from .vectorized_engine import scalar_action_rewards, vectorized_action_rewards


def _array_details(array: np.ndarray) -> dict[str, Any]:
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "itemsize_bytes": int(array.itemsize),
        "nbytes": int(array.nbytes),
        "strides_bytes": list(array.strides),
        "c_contiguous": bool(array.flags.c_contiguous),
        "f_contiguous": bool(array.flags.f_contiguous),
    }


def _median_access_seconds(array: np.ndarray, axis: int, *, iterations: int, repeats: int) -> float:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        checksum = 0.0
        for _ in range(iterations):
            checksum += float(np.sum(array, axis=axis).sum())
        samples.append(time.perf_counter() - start)
        if not np.isfinite(checksum):
            raise RuntimeError("memory benchmark produced a non-finite reduction")
    return float(np.median(samples))


def run_memory_layout_demo(
    expected_demand: np.ndarray,
    *,
    list_price_inr: float,
    markdown_actions: np.ndarray,
    inventory_states: np.ndarray,
    disposal_cost_per_unit_inr: float,
    repeats: int = 7,
    access_iterations: int = 100,
) -> dict[str, Any]:
    """Materialize C/F reward arrays and verify actual view/copy semantics."""
    rewards = vectorized_action_rewards(
        expected_demand, list_price_inr, markdown_actions, inventory_states,
        disposal_cost_per_unit_inr, expires_after_period=False,
    )
    c_array = np.ascontiguousarray(rewards)
    f_array = np.asfortranarray(rewards)
    if not np.array_equal(c_array, f_array):
        raise AssertionError("layout conversion changed reward values")

    basic_slice = c_array[:, :, ::2]
    transpose_view = c_array.transpose(2, 1, 0)
    explicit_copy = c_array.copy(order="C")
    c_reshape = c_array.reshape(-1, order="C")
    f_reshape_f = f_array.reshape(-1, order="F")
    f_reshape_c = f_array.reshape(-1, order="C")
    views = {
        "basic_slice": {"shape": list(basic_slice.shape), "shares_memory": bool(np.shares_memory(c_array, basic_slice)), "strides_bytes": list(basic_slice.strides)},
        "transpose": {"shape": list(transpose_view.shape), "shares_memory": bool(np.shares_memory(c_array, transpose_view)), "strides_bytes": list(transpose_view.strides)},
        "explicit_copy": {"shape": list(explicit_copy.shape), "shares_memory": bool(np.shares_memory(c_array, explicit_copy)), "strides_bytes": list(explicit_copy.strides)},
        "c_order_reshape": {"shape": list(c_reshape.shape), "shares_memory": bool(np.shares_memory(c_array, c_reshape)), "strides_bytes": list(c_reshape.strides)},
        "f_array_reshape_f_order": {"shape": list(f_reshape_f.shape), "shares_memory": bool(np.shares_memory(f_array, f_reshape_f)), "strides_bytes": list(f_reshape_f.strides)},
        "f_array_reshape_c_order": {"shape": list(f_reshape_c.shape), "shares_memory": bool(np.shares_memory(f_array, f_reshape_c)), "strides_bytes": list(f_reshape_c.strides)},
    }
    if not views["basic_slice"]["shares_memory"] or not views["transpose"]["shares_memory"]:
        raise AssertionError("basic slicing and transpose are expected to be views here")
    if views["explicit_copy"]["shares_memory"]:
        raise AssertionError("copy() must create separate storage")

    # The same reduction is measured over each layout. Which one wins depends
    # on shape, axis, CPU cache, and NumPy build; no universal claim is made.
    timing = {
        "sum_over_actions_axis_2": {
            "c_order_seconds_median": _median_access_seconds(c_array, 2, iterations=access_iterations, repeats=repeats),
            "f_order_seconds_median": _median_access_seconds(f_array, 2, iterations=access_iterations, repeats=repeats),
        },
        "sum_over_periods_axis_0": {
            "c_order_seconds_median": _median_access_seconds(c_array, 0, iterations=access_iterations, repeats=repeats),
            "f_order_seconds_median": _median_access_seconds(f_array, 0, iterations=access_iterations, repeats=repeats),
        },
    }
    return {
        "purpose": "actual DP immediate reward tensor",
        "array_shape_contract": "(periods, inventory_states, markdown_actions)",
        "c_order": _array_details(c_array),
        "f_order": _array_details(f_array),
        "memory_layouts_equal_values": True,
        "view_and_copy_checks": views,
        "reduction_access_benchmark": timing,
        "benchmark_parameters": {"repeats": int(repeats), "access_iterations": int(access_iterations)},
        "interpretation": "C and F order differ in strides and locality. These measured timings apply only to this shape, axis, machine, and run.",
        "scalar_comparison_max_abs_error": float(np.max(np.abs(
            scalar_action_rewards(expected_demand, list_price_inr, markdown_actions, inventory_states, disposal_cost_per_unit_inr) - rewards,
        ))),
        "reduction_examples": {
            "np_sum_all_rewards": float(np.sum(rewards)),
            "np_max_reward": float(np.max(rewards)),
            "np_argmax_first_inventory_action": int(np.argmax(rewards[0, -1, :])),
        },
    }

