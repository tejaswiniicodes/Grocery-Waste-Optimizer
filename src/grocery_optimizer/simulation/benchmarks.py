"""Reproducible scalar, NumPy, Numba serial and Numba parallel kernel benchmarks."""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from grocery_optimizer.simulation.numba_simulator import (
    batch_simulate_numpy,
    batch_simulate_parallel,
    batch_simulate_python,
    batch_simulate_serial,
)


def _median(operation: Callable[[], np.ndarray], repeats: int) -> tuple[float, np.ndarray]:
    durations: list[float] = []
    result: np.ndarray | None = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = operation()
        durations.append(time.perf_counter() - started)
    assert result is not None
    return float(statistics.median(durations)), result


def run_simulation_benchmark(config: dict[str, Any], output_path: Path) -> dict[str, Any]:
    settings = config["benchmark"]
    reps = int(config["simulation"]["numba_parallel_replicates"])
    days = int(settings["days"])
    hours = int(settings["open_hours_per_day"])
    lots = int(settings["lot_slots"])
    max_units = int(settings["max_units_per_lot"])
    repeats = int(config["simulation"]["benchmark_repeats"])
    rng = np.random.default_rng(int(settings["seed"]))
    initial = rng.integers(0, 6, size=(reps, lots), dtype=np.int64)
    receipts = rng.integers(0, 2, size=(reps, days, lots), dtype=np.int64)
    demand = rng.integers(0, 5, size=(reps, days, hours), dtype=np.int64)
    prices = rng.uniform(8.0, 120.0, size=(reps, days, hours)).astype(np.float64)
    expiry = np.empty((reps, lots), dtype=np.int64)
    for replicate in range(reps):
        for lot in range(lots):
            expiry[replicate, lot] = int((lot + 1) * days * hours / (lots + 1))
    p_temp = rng.uniform(0.0, 0.035, size=(reps, days, lots))
    p_other = rng.uniform(0.005, 0.04, size=(reps, days, lots))
    temp_uniforms = rng.random((reps, days, lots, max_units), dtype=np.float64)
    other_uniforms = rng.random((reps, days, lots, max_units), dtype=np.float64)
    args = (initial, receipts, expiry, demand, prices, p_temp, p_other, temp_uniforms, other_uniforms)
    for replicate in range(reps):
        for lot in range(lots):
            max_possible = int(initial[replicate, lot] + receipts[replicate, :, lot].sum())
            if max_possible > max_units:
                raise AssertionError("benchmark uniform capacity is below maximum possible stock")

    python_seconds, scalar = _median(lambda: batch_simulate_python(*args), repeats)
    numpy_seconds, numpy_result = _median(lambda: batch_simulate_numpy(*args), repeats)
    compile_started = time.perf_counter()
    serial_result = batch_simulate_serial(*args)
    serial_compile_seconds = time.perf_counter() - compile_started
    serial_seconds, serial_result = _median(lambda: batch_simulate_serial(*args), repeats)
    parallel_compile_started = time.perf_counter()
    parallel_result = batch_simulate_parallel(*args)
    parallel_compile_seconds = time.perf_counter() - parallel_compile_started
    parallel_seconds, parallel_result = _median(lambda: batch_simulate_parallel(*args), repeats)
    from numba import get_num_threads

    checks = {
        "numpy_matches_python": bool(np.allclose(numpy_result, scalar, rtol=0, atol=1e-12)),
        "numba_serial_matches_python": bool(np.allclose(serial_result, scalar, rtol=0, atol=1e-12)),
        "numba_parallel_matches_python": bool(np.allclose(parallel_result, scalar, rtol=0, atol=1e-12)),
    }
    measurements = [
        {"backend": "scalar_python", "median_warm_seconds": float(python_seconds), "first_call_compile_seconds": 0.0},
        {"backend": "numpy_vectorized_across_replicates", "median_warm_seconds": numpy_seconds, "first_call_compile_seconds": 0.0},
        {"backend": "numba_njit_serial", "median_warm_seconds": serial_seconds, "first_call_compile_seconds": serial_compile_seconds},
        {"backend": "numba_njit_parallel", "median_warm_seconds": parallel_seconds, "first_call_compile_seconds": parallel_compile_seconds},
    ]
    report = {
        "workload": {"replicates": reps, "days": days, "open_hours_per_day": hours, "lot_slots": lots,
                     "max_units_per_lot_uniform_capacity": max_units, "output_shape": list(scalar.shape)},
        "repeat_count": repeats,
        "numba_threads": int(get_num_threads()),
        "measurements": measurements,
        "speedups_vs_scalar_python": {
            entry["backend"]: float(python_seconds / entry["median_warm_seconds"]) if entry["median_warm_seconds"] else None
            for entry in measurements[1:]
        },
        "numerical_agreement": checks,
        "agreement_passed": all(checks.values()),
        "note": "Synthetic kernel benchmark only; does not represent model inference, DP optimization or end-to-end pricing latency.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["agreement_passed"]:
        raise AssertionError(f"simulation backend numerical mismatch: {checks}")
    return report
