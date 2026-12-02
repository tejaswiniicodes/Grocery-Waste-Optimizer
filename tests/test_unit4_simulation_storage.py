from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from grocery_optimizer.simulation.numba_simulator import (
    batch_simulate_numpy,
    batch_simulate_parallel,
    batch_simulate_python,
    batch_simulate_serial,
    fefo_allocation_numba,
    fefo_allocation_python,
    spoilage_counts_numba,
    spoilage_counts_python,
)
from grocery_optimizer.simulation.random_inputs import keyed_rng
from grocery_optimizer.simulation.evaluation import compare_policies
from grocery_optimizer.storage.memmap_store import write_and_validate_memmap
from grocery_optimizer.storage.structured_arrays import lots_to_structured, structured_array_evidence, structured_to_frame


def test_keyed_random_draws_are_repeatable_and_namespaced() -> None:
    first = keyed_rng(42, "normal", "demand", "S001", "DAI001", "2026-04-01T08:00:00+05:30").poisson(2.5, size=8)
    second = keyed_rng(42, "normal", "demand", "S001", "DAI001", "2026-04-01T08:00:00+05:30").poisson(2.5, size=8)
    other = keyed_rng(42, "normal", "spoiled", "S001", "DAI001", "2026-04-01T08:00:00+05:30").poisson(2.5, size=8)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_fefo_and_spoilage_numba_match_scalar_references() -> None:
    physical = np.asarray([4, 5, 3], dtype=np.int64)
    quarantine = np.asarray([0, 1, 0], dtype=np.int64)
    received = np.asarray([10, 10, 10], dtype=np.int64)
    expiry = np.asarray([20, 30, 40], dtype=np.int64)
    reference = fefo_allocation_python(physical, quarantine, received, expiry, 15, 7)
    compiled = fefo_allocation_numba(physical, quarantine, received, expiry, 15, 7)
    assert np.array_equal(reference[0], compiled[0])
    assert reference[1:] == compiled[1:]
    temp = np.asarray([0.1, 0.4, 0.8, 0.9], dtype=np.float64)
    other = np.asarray([0.5, 0.05, 0.02, 0.9], dtype=np.float64)
    assert spoilage_counts_python(temp, other, 0.2, 0.1) == spoilage_counts_numba(temp, other, 0.2, 0.1)


def test_batch_scalar_numpy_numba_serial_and_parallel_agree() -> None:
    rng = np.random.default_rng(2404)
    reps, days, hours, lots, max_units = 3, 3, 4, 2, 16
    initial = rng.integers(0, 4, (reps, lots), dtype=np.int64)
    receipts = rng.integers(0, 2, (reps, days, lots), dtype=np.int64)
    expiry = np.full((reps, lots), days * hours + 1, dtype=np.int64)
    demand = rng.integers(0, 4, (reps, days, hours), dtype=np.int64)
    prices = rng.uniform(5.0, 50.0, (reps, days, hours))
    p_temp = np.full((reps, days, lots), 0.03)
    p_other = np.full((reps, days, lots), 0.02)
    temp = rng.random((reps, days, lots, max_units))
    other = rng.random((reps, days, lots, max_units))
    args = (initial, receipts, expiry, demand, prices, p_temp, p_other, temp, other)
    reference = batch_simulate_python(*args)
    for accelerated in (batch_simulate_numpy(*args), batch_simulate_serial(*args), batch_simulate_parallel(*args)):
        assert np.allclose(reference, accelerated, rtol=0, atol=1e-12)


def _lot_frame() -> pd.DataFrame:
    return pd.DataFrame([{
        "lot_id": "LOT_IDENTIFIER_LONGER_THAN_32_BYTES_1234567890",
        "store_id": "STORE-LONG-01", "sku_id": "DAI001",
        "received_at": pd.Timestamp("2026-04-01T05:00:00+05:30"),
        "expiry_at": pd.Timestamp("2026-04-04T05:00:00+05:30"),
        "physical_qty": 9, "saleable_qty": 7, "quarantined_qty": 2,
        "unit_cost_inr": 12.34, "temperature_exposure_degree_hours": 3.5,
    }])


def test_structured_array_preserves_strings_and_roundtrips() -> None:
    source = _lot_frame()
    records = lots_to_structured(source)
    assert records.dtype["lot_id"].itemsize >= len(source.loc[0, "lot_id"].encode("utf-8"))
    restored = structured_to_frame(records)
    assert restored.loc[0, "lot_id"] == source.loc[0, "lot_id"]
    assert int(restored.loc[0, "physical_qty"]) == 9
    assert structured_array_evidence(records)["saleable_rows"] == 1


def test_memmap_reopen_random_rows_matches_source(tmp_path: Path) -> None:
    records = lots_to_structured(_lot_frame())
    report = write_and_validate_memmap(records, tmp_path)
    assert report["random_row_validation_ok"]
    assert report["first_row_validation_ok"]
    assert report["file_size_bytes"] == records.nbytes


def test_paired_metrics_keep_absolute_differences_at_zero_waste_or_profit() -> None:
    common = {
        "scenario": "normal", "seed": 42, "stores": 1, "skus": 1, "days": 1,
        "physical_waste_units": 0, "revenue_inr": 100.0, "net_contribution_inr": -10.0,
        "lost_demand_units": 0, "stockout_frequency_rate": 0.0,
        "average_markdown_fraction": 0.0, "supported_recommendation_rate": None,
        "fallback_rate": 0.0, "average_optimization_seconds": 0.0, "closing_physical_units": 1,
    }
    base = {**common, "policy": "baseline"}
    optimized = {**common, "policy": "optimized", "physical_waste_units": 2, "net_contribution_inr": -5.0}
    paired = compare_policies({"summaries": pd.DataFrame([base, optimized]), "daily": pd.DataFrame()})["paired_by_seed"]
    row = paired.iloc[0]
    assert pd.isna(row["waste_reduction_percent"])
    assert pd.isna(row["profit_improvement_percent_of_positive_baseline"])
    assert row["optimized_minus_baseline_physical_waste_units"] == 2
    assert row["optimized_minus_baseline_net_contribution_inr"] == 5


def test_hdf5_hierarchy_dataset_attributes_and_roundtrip(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    from grocery_optimizer.storage.hdf5_store import _dataset, write_hdf5

    daily = pd.DataFrame([{"scenario": "normal", "seed": 1, "policy": "baseline", "date": "2026-04-01", "sold_units": 3, "revenue_inr": 30.0}])
    bundle = {
        "config": {"storage": {"schema_version": "unit4-v1", "chunk_rows": 256, "compression_level": 1, "timezone": "Asia/Kolkata"}},
        "start_date": "2026-04-01", "days": 1, "scenario_names": ["normal"], "seeds": [1],
        "summaries": daily, "daily": daily, "lots": _lot_frame().assign(scenario="normal", seed=1, policy="baseline"),
        "sensors": pd.DataFrame([{"scenario": "normal", "seed": 1, "store_id": "S001", "event_ts": pd.Timestamp("2026-04-01T00:00:00+05:30"), "temp_c": 4.0}]),
        "products": pd.DataFrame([{"sku_id": "DAI001", "category": "Dairy"}]),
        "stores": pd.DataFrame([{"store_id": "S001", "store_size": "small"}]),
        "decisions": daily, "demand": daily, "events": daily, "waste": daily, "hourly": daily,
    }
    result = write_hdf5(bundle, tmp_path / "fixture.h5", {"storage": bundle["config"]["storage"], "scenarios": {"normal": {}}})
    assert result["status"] == "written_and_verified"
    assert all(check["roundtrip_ok"] for check in result["checks"])
    with h5py.File(tmp_path / "fixture.h5", "r") as handle:
        assert "inventory/lots" in handle
        assert "simulation/normal/seed_1/baseline/daily" in handle
        assert "simulation/normal/seed_1/baseline/summary" in handle
        assert handle.attrs["schema_version"] == "unit4-v1"
    with h5py.File(tmp_path / "chunked.h5", "w") as handle:
        dataset = _dataset(handle, "rows", pd.DataFrame({"qty": np.arange(300, dtype=np.int64)}), 256, 1, "Asia/Kolkata")
        assert dataset.chunks == (256,)
        assert dataset.compression == "gzip"
        assert dataset.attrs["timezone"] == "Asia/Kolkata"
        assert np.array_equal(dataset[:7]["qty"], np.arange(7, dtype=np.int64))

