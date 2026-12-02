"""CPU generalized-ufunc reward kernel with a pure NumPy fallback."""
from __future__ import annotations

from typing import Any

import numpy as np

try:
    from numba import float64, guvectorize

    @guvectorize(
        [(float64[:], float64[:], float64, float64, float64[:])],
        "(a),(a),(),()->(a)",
        nopython=True,
        target="cpu",
    )
    def _candidate_reward_gufunc(
        prices_inr: np.ndarray,
        expected_demands: np.ndarray,
        available_units: float,
        disposal_cost_per_unit_inr: float,
        output: np.ndarray,
    ) -> None:
        """Per-candidate revenue minus disposal cost for one inventory context."""
        for index in range(prices_inr.shape[0]):
            demand = expected_demands[index]
            if demand < 0.0:
                demand = 0.0
            stock = available_units
            if stock < 0.0:
                stock = 0.0
            sold = demand if demand < stock else stock
            waste = stock - sold
            if waste < 0.0:
                waste = 0.0
            output[index] = prices_inr[index] * sold - disposal_cost_per_unit_inr * waste

    NUMBA_AVAILABLE = True
    NUMBA_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - exercised only without the optional runtime
    _candidate_reward_gufunc = None
    NUMBA_AVAILABLE = False
    NUMBA_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


def numpy_candidate_rewards(
    prices_inr: np.ndarray,
    expected_demands: np.ndarray,
    available_units: np.ndarray | float,
    disposal_cost_per_unit_inr: np.ndarray | float,
) -> np.ndarray:
    """Broadcasted reference calculation; output follows candidate-array shape."""
    prices = np.asarray(prices_inr, dtype=np.float64)
    demand = np.asarray(expected_demands, dtype=np.float64)
    if prices.shape != demand.shape or prices.ndim < 1:
        raise ValueError("prices and demands must have the same shape with a candidate axis")
    if not np.isfinite(prices).all() or not np.isfinite(demand).all() or (prices < 0).any() or (demand < 0).any():
        raise ValueError("prices and demand must be finite and non-negative")
    stock = np.asarray(available_units, dtype=np.float64)
    disposal = np.asarray(disposal_cost_per_unit_inr, dtype=np.float64)
    if not np.isfinite(stock).all() or (stock < 0).any() or not np.isfinite(disposal).all() or (disposal < 0).any():
        raise ValueError("inventory and disposal costs must be finite and non-negative")
    sold = np.minimum(demand, np.expand_dims(stock, axis=-1) if stock.ndim else stock)
    waste = np.maximum((np.expand_dims(stock, axis=-1) if stock.ndim else stock) - sold, 0.0)
    disposal_full = np.expand_dims(disposal, axis=-1) if disposal.ndim else disposal
    return np.multiply(prices, sold) - np.multiply(disposal_full, waste)


def numba_candidate_rewards(
    prices_inr: np.ndarray,
    expected_demands: np.ndarray,
    available_units: np.ndarray | float,
    disposal_cost_per_unit_inr: np.ndarray | float,
) -> np.ndarray:
    """Run the @guvectorize kernel or fall back to the mathematically equal NumPy path."""
    if not NUMBA_AVAILABLE:
        return numpy_candidate_rewards(prices_inr, expected_demands, available_units, disposal_cost_per_unit_inr)
    prices = np.ascontiguousarray(prices_inr, dtype=np.float64)
    demand = np.ascontiguousarray(expected_demands, dtype=np.float64)
    if prices.shape != demand.shape:
        raise ValueError("prices and demands must have the same shape")
    stock = np.asarray(available_units, dtype=np.float64)
    disposal = np.asarray(disposal_cost_per_unit_inr, dtype=np.float64)
    return np.asarray(_candidate_reward_gufunc(prices, demand, stock, disposal), dtype=np.float64)


def numba_kernel_info() -> dict[str, Any]:
    return {
        "available": bool(NUMBA_AVAILABLE),
        "kernel": "@guvectorize CPU candidate revenue minus unit disposal expense",
        "core_signature": "(a),(a),(),()->(a)",
        "dtype_signature": "float64 prices, float64 expected demand, float64 inventory, float64 disposal cost -> float64 reward",
        "fallback": "numpy_candidate_rewards",
        "import_error": NUMBA_IMPORT_ERROR,
    }

