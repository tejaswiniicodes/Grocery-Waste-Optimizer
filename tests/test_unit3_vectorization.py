from __future__ import annotations

import numpy as np
import pytest

from grocery_optimizer.optimization.vectorized_engine import scalar_action_rewards, vectorized_action_rewards


def test_vectorized_broadcasting_matches_scalar_for_two_and_three_dimensional_inputs():
    actions = np.array([0.0, 0.25, 0.5])
    states = np.arange(5)
    means_2d = np.array([[0.2, 1.7, 3.5], [2.0, 2.5, 4.2]])
    vector = vectorized_action_rewards(means_2d, 20.0, actions, states, 1.0, expires_after_period=True)
    scalar = scalar_action_rewards(means_2d, 20.0, actions, states, 1.0, expires_after_period=True)
    assert vector.shape == (2, 5, 3)
    assert np.allclose(vector, scalar, atol=1e-12)
    means_3d = np.broadcast_to(means_2d[:, None, :], (2, 5, 3)).copy()
    assert np.allclose(
        vectorized_action_rewards(means_3d, 20.0, actions, states, 1.0, expires_after_period=True),
        scalar_action_rewards(means_3d, 20.0, actions, states, 1.0, expires_after_period=True),
        atol=1e-12,
    )


def test_vectorized_reward_rejects_nonfinite_or_negative_demand():
    with pytest.raises(ValueError, match="finite and non-negative"):
        vectorized_action_rewards(np.array([[float("nan")]]), 10, np.array([0.0]), np.array([1]), 1.0)
