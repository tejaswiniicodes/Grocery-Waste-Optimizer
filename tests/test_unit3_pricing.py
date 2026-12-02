from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from grocery_optimizer.optimization.pricing import ALLOWED_MARKDOWNS, calculate_selling_prices, parse_aware_timestamp


def test_configured_actions_calculate_prices_inr():
    prices = calculate_selling_prices(42.0, ALLOWED_MARKDOWNS)
    assert np.allclose(prices, [42.0, 37.8, 33.6, 31.5, 29.4, 25.2, 21.0])


@pytest.mark.parametrize("price", [0, -1, float("nan"), float("inf")])
def test_invalid_list_price_is_rejected(price):
    with pytest.raises(ValueError, match="positive"):
        calculate_selling_prices(price)


def test_unconfigured_markdown_and_duplicate_action_are_rejected():
    with pytest.raises(ValueError, match="not configured"):
        calculate_selling_prices(10, [0.15])
    with pytest.raises(ValueError, match="duplicates"):
        calculate_selling_prices(10, [0.1, 0.1])


def test_decision_timestamp_must_be_timezone_aware():
    assert parse_aware_timestamp("2026-03-05 08:00+05:30", "decision_ts").tzinfo is not None
    with pytest.raises(ValueError, match="timezone"):
        parse_aware_timestamp("2026-03-05 08:00", "decision_ts")
