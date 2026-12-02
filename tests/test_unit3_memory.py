from __future__ import annotations

import numpy as np

from grocery_optimizer.optimization.memory_layout import run_memory_layout_demo


def test_memory_layout_strides_views_copies_and_reshape_share_results():
    report = run_memory_layout_demo(
        np.array([[0.5, 1.25, 2.0]]),
        list_price_inr=10,
        markdown_actions=np.array([0.0, 0.25, 0.5]),
        inventory_states=np.arange(4),
        disposal_cost_per_unit_inr=0.4,
        repeats=2,
        access_iterations=2,
    )
    assert report["c_order"]["shape"] == [1, 4, 3]
    assert report["c_order"]["c_contiguous"] is True
    assert report["f_order"]["f_contiguous"] is True
    assert report["view_and_copy_checks"]["basic_slice"]["shares_memory"] is True
    assert report["view_and_copy_checks"]["transpose"]["shares_memory"] is True
    assert report["view_and_copy_checks"]["explicit_copy"]["shares_memory"] is False
    assert report["view_and_copy_checks"]["c_order_reshape"]["shares_memory"] is True
    assert report["scalar_comparison_max_abs_error"] == 0.0
