"""Reproducible scalar, NumPy, and Numba reward-kernel benchmarks."""
from __future__ import annotations

import time
import importlib
from typing import Any

import numpy as np

from . import numba_kernels
from .numba_kernels import numpy_candidate_rewards


def scalar_reward_loop(
    prices_inr: np.ndarray,
    demands: np.ndarray,
    inventory: np.ndarray,
    disposal: np.ndarray,
) -> np.ndarray:
    """Unoptimized Python loops used as a transparent reference baseline."""
    result = np.empty_like(prices_inr, dtype=np.float64)
    for batch in range(prices_inr.shape[0]):
        for action in range(prices_inr.shape[1]):
            sold = min(float(demands[batch, action]), float(inventory[batch]))
            waste = max(float(inventory[batch]) - sold, 0.0)
            result[batch, action] = float(prices_inr[batch, action]) * sold - float(disposal[batch]) * waste
    return result


def _median_call(function: Any, repeats: int) -> tuple[float, np.ndarray]:
    timings = []
    output = None
    for _ in range(repeats):
        start = time.perf_counter()
        output = function()
        timings.append(time.perf_counter() - start)
    return float(np.median(timings)), np.asarray(output, dtype=np.float64)


def run_benchmarks(
    base_prices_inr: np.ndarray,
    base_expected_demands: np.ndarray,
    *,
    random_seed: int = 42,
    batch_sizes: tuple[int, ...] = (1, 256, 4096),
    repeats: int = 7,
    warmup_calls: int = 20,
) -> dict[str, Any]:
    """Benchmark equivalent array inputs and keep compile time separate."""
    base_prices = np.asarray(base_prices_inr, dtype=np.float64)
    base_demand = np.asarray(base_expected_demands, dtype=np.float64)
    if base_prices.ndim != 1 or base_demand.shape != base_prices.shape or base_prices.size == 0:
        raise ValueError("base prices and demands must be matching one-dimensional action arrays")
    if not np.isfinite(base_prices).all() or not np.isfinite(base_demand).all() or (base_prices < 0).any() or (base_demand < 0).any():
        raise ValueError("benchmark prices/demands must be finite and non-negative")
    rng = np.random.default_rng(int(random_seed))
    workloads: list[dict[str, Any]] = []
    # The explicit @guvectorize signature is compiled when the dispatcher is
    # defined. Reloading defines a fresh CPU kernel here so the time spent
    # registering/compiling it is measured separately from warm execution.
    compile_start = time.perf_counter()
    kernels = importlib.reload(numba_kernels)
    compile_seconds = float(time.perf_counter() - compile_start)
    kernel_call = kernels.numba_candidate_rewards
    numba_available = bool(kernels.NUMBA_AVAILABLE)

    # First invocation and warmed calls are reported separately from JIT setup.
    warm_prices = np.ascontiguousarray(base_prices[None, :])
    warm_demands = np.ascontiguousarray(base_demand[None, :])
    warm_inventory = np.array([10.0], dtype=np.float64)
    warm_disposal = np.array([1.0], dtype=np.float64)
    first_call_start = time.perf_counter()
    first = kernel_call(warm_prices, warm_demands, warm_inventory, warm_disposal)
    first_call_seconds = float(time.perf_counter() - first_call_start)
    numpy_first = numpy_candidate_rewards(warm_prices, warm_demands, warm_inventory, warm_disposal)
    if not np.allclose(first, numpy_first, atol=1e-10, rtol=1e-12):
        raise AssertionError("Numba first call disagreed with NumPy")
    for _ in range(max(1, int(warmup_calls))):
        kernel_call(warm_prices, warm_demands, warm_inventory, warm_disposal)

    for batch_size in batch_sizes:
        batch = int(batch_size)
        if batch <= 0:
            raise ValueError("batch sizes must be positive")
        # np.exp of a seeded normal log shock creates positive, reproducible
        # multiplicative uncertainty in the controlled benchmark demands.
        shocks = np.exp(rng.normal(loc=0.0, scale=0.08, size=(batch, base_demand.size)))
        prices = np.ascontiguousarray(np.broadcast_to(base_prices, (batch, base_prices.size)).copy())
        demands = np.ascontiguousarray(np.maximum(0.0, base_demand[None, :] * shocks))
        inventory = rng.integers(0, 21, size=batch).astype(np.float64)
        disposal = np.full(batch, 1.04, dtype=np.float64)
        scalar_seconds, scalar_result = _median_call(lambda: scalar_reward_loop(prices, demands, inventory, disposal), repeats)
        numpy_seconds, numpy_result = _median_call(lambda: numpy_candidate_rewards(prices, demands, inventory, disposal), repeats)
        numba_seconds, numba_result = _median_call(lambda: kernel_call(prices, demands, inventory, disposal), repeats)
        scalar_error = float(np.max(np.abs(scalar_result - numpy_result)))
        numba_error = float(np.max(np.abs(numba_result - numpy_result)))
        if scalar_error > 1e-10 or numba_error > 1e-10:
            raise AssertionError(f"benchmark backends disagree: scalar={scalar_error}, numba={numba_error}")
        workloads.append({
            "batch_rows": batch,
            "markdown_actions": int(base_prices.size),
            "candidate_evaluations": int(batch * base_prices.size),
            "array_shape": list(prices.shape),
            "input_memory_bytes": int(prices.nbytes + demands.nbytes + inventory.nbytes + disposal.nbytes),
            "scalar_python_median_seconds": scalar_seconds,
            "numpy_median_seconds": numpy_seconds,
            "numba_warm_median_seconds": numba_seconds,
            "numba_speedup_vs_scalar": float(scalar_seconds / numba_seconds) if numba_seconds > 0 else None,
            "numpy_speedup_vs_scalar": float(scalar_seconds / numpy_seconds) if numpy_seconds > 0 else None,
            "numba_speedup_vs_numpy": float(numpy_seconds / numba_seconds) if numba_seconds > 0 else None,
            "scalar_numpy_max_abs_error": scalar_error,
            "numba_numpy_max_abs_error": numba_error,
            "numba_kernel_definition_compile_seconds": compile_seconds if len(workloads) == 0 else None,
            "numba_first_call_seconds": first_call_seconds if len(workloads) == 0 else None,
            "benchmark_input_note": "Seeded controlled positive log-shock variations around the actual Phase 4 White bread candidate price/demand vectors; not store outcomes.",
        })
    return {
        "kernel": kernels.numba_kernel_info(),
        "numba_available": numba_available,
        "random_seed": int(random_seed),
        "repeats": int(repeats),
        "warmup_calls": int(warmup_calls),
        "compile_time_measured_separately": True,
        "numba_kernel_definition_compile_seconds": compile_seconds,
        "numba_first_call_seconds": first_call_seconds,
        "workloads": workloads,
        "interpretation": "Kernel definition/compilation and first dispatch are timed separately. Numba compilation is excluded from warm timings; no speedup is assumed in advance.",
    }

