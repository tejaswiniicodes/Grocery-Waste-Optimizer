"""Checked conversions between tabular lot records and NumPy structured arrays."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def arrays_equal(left: np.ndarray, right: np.ndarray) -> bool:
    """Compare arrays exactly while treating NaN in the same fields as equal."""
    left = np.asarray(left)
    right = np.asarray(right)
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    if left.dtype.names:
        for name in left.dtype.names:
            a, b = left[name], right[name]
            if a.dtype.kind == "f":
                if not np.array_equal(a, b, equal_nan=True):
                    return False
            elif not np.array_equal(a, b):
                return False
        return True
    if left.dtype.kind == "f":
        return bool(np.array_equal(left, right, equal_nan=True))
    return bool(np.array_equal(left, right))


def _width(values: pd.Series, minimum: int = 1) -> int:
    lengths = [len(str(value).encode("utf-8")) for value in values.dropna()]
    return max([minimum, *lengths])


def lots_dtype(frame: pd.DataFrame) -> np.dtype:
    """Build field widths from source data to prevent silent identifier truncation."""
    required = {
        "lot_id", "store_id", "sku_id", "expiry_at", "received_at", "physical_qty",
        "saleable_qty", "quarantined_qty", "unit_cost_inr", "temperature_exposure_degree_hours",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"lot table missing fields: {sorted(missing)}")
    for name in ("physical_qty", "saleable_qty", "quarantined_qty"):
        values = pd.to_numeric(frame[name], errors="raise").fillna(0).to_numpy()
        if np.any(values < 0) or np.any(values > np.iinfo(np.int32).max) or np.any(values != np.floor(values)):
            raise OverflowError(f"{name} must fit a non-negative int32 quantity")
    return np.dtype([
        ("lot_id", f"S{_width(frame['lot_id'])}"),
        ("store_id", f"S{_width(frame['store_id'])}"),
        ("sku_id", f"S{_width(frame['sku_id'])}"),
        ("received_at_utc_ns", "<i8"),
        ("expiry_at_utc_ns", "<i8"),
        ("physical_qty", "<i4"),
        ("saleable_qty", "<i4"),
        ("quarantined_qty", "<i4"),
        ("unit_cost_inr", "<f8"),
        ("temperature_exposure_degree_hours", "<f8"),
    ])


def lots_to_structured(frame: pd.DataFrame) -> np.ndarray:
    dtype = lots_dtype(frame)
    result = np.empty(len(frame), dtype=dtype)
    for i, row in enumerate(frame.to_dict("records")):
        for name in ("lot_id", "store_id", "sku_id"):
            value = str(row[name]).encode("utf-8")
            if len(value) > dtype[name].itemsize:
                raise ValueError(f"{name} value exceeds the computed field width")
            result[name][i] = value
        for source, target in (("received_at", "received_at_utc_ns"), ("expiry_at", "expiry_at_utc_ns")):
            result[target][i] = pd.Timestamp(row[source]).value
        for name in ("physical_qty", "saleable_qty", "quarantined_qty"):
            result[name][i] = int(row[name])
        result["unit_cost_inr"][i] = float(row["unit_cost_inr"])
        result["temperature_exposure_degree_hours"][i] = float(row["temperature_exposure_degree_hours"])
    return result


def structured_to_frame(records: np.ndarray) -> pd.DataFrame:
    """Return a readable DataFrame while decoding IDs and retaining UTC ns values."""
    required = set(lots_dtype(pd.DataFrame(columns=[
        "lot_id", "store_id", "sku_id", "expiry_at", "received_at", "physical_qty",
        "saleable_qty", "quarantined_qty", "unit_cost_inr", "temperature_exposure_degree_hours",
    ])).names)
    if records.dtype.names is None or not required.issubset(records.dtype.names):
        raise ValueError("input is not a compatible Unit IV inventory structured array")
    frame = pd.DataFrame.from_records(records)
    for name in ("lot_id", "store_id", "sku_id"):
        frame[name] = frame[name].map(lambda value: bytes(value).decode("utf-8"))
    return frame


def structured_array_evidence(records: np.ndarray) -> dict[str, Any]:
    """Summarize field selection, filtering, sorting and memory in the demo."""
    if records.dtype.names is None:
        raise TypeError("structured array required")
    saleable = records[records["saleable_qty"] > 0]
    sorted_rows = np.sort(records, order="expiry_at_utc_ns")
    return {
        "shape": list(records.shape),
        "dtype": records.dtype.descr,
        "named_fields": list(records.dtype.names),
        "saleable_rows": int(len(saleable)),
        "sorted_by": "expiry_at_utc_ns",
        "first_sorted_lot_id": bytes(sorted_rows[0]["lot_id"]).decode("utf-8") if len(sorted_rows) else None,
        "memory_bytes": int(records.nbytes),
        "memory_mib": float(records.nbytes / (1024**2)),
        "fieldwise_physical_qty_sum": int(records["physical_qty"].sum()),
        "pandas_roundtrip_rows": int(len(structured_to_frame(records))),
    }
