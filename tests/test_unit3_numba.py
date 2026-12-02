from __future__ import annotations

import numpy as np

from grocery_optimizer.optimization.numba_kernels import (
    NUMBA_AVAILABLE,
    numba_candidate_rewards,
    numba_kernel_info,
    numpy_candidate_rewards,
)


def test_guvectorize_reward_kernel_matches_numpy_reference():
    assert NUMBA_AVAILABLE
    prices = np.array([[42.0, 37.8, 33.6], [21.0, 25.2, 31.5]], dtype=np.float64)
    demand = np.array([[0.4, 1.7, 3.2], [4.0, 0.2, 2.5]], dtype=np.float64)
    inventory = np.array([2.0, 1.0])
    disposal = np.array([1.04, 0.5])
    actual = numba_candidate_rewards(prices, demand, inventory, disposal)
    expected = numpy_candidate_rewards(prices, demand, inventory, disposal)
    assert np.allclose(actual, expected, atol=1e-12, rtol=0)
    assert numba_kernel_info()["core_signature"] == "(a),(a),(),()->(a)"
    assert "@guvectorize" in numba_kernel_info()["kernel"]
