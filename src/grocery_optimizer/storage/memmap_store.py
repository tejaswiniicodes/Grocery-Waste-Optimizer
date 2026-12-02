"""Disk-backed NumPy memmap writer and checked partial-read demonstration."""
from __future__ import annotations

import gc
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from grocery_optimizer.storage.structured_arrays import arrays_equal


def write_and_validate_memmap(
    records: np.ndarray, output_dir: Path, sample_count: int = 8,
    schema_version: str = "unit4-v1",
) -> dict[str, Any]:
    if records.ndim != 1 or records.dtype.names is None:
        raise ValueError("memmap input must be a one-dimensional structured array")
    if len(records) == 0:
        raise ValueError("memmap demonstration requires at least one lot row")
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / "inventory_lots.dat"
    metadata_path = output_dir / "inventory_lots.memmap.json"
    write_started = time.perf_counter()
    mapped = np.memmap(data_path, dtype=records.dtype, mode="w+", shape=records.shape, order="C")
    step = max(1, min(4096, len(records)))
    for start in range(0, len(records), step):
        mapped[start : start + step] = records[start : start + step]
    mapped.flush()
    del mapped
    gc.collect()
    write_seconds = time.perf_counter() - write_started
    reopened = np.memmap(data_path, dtype=records.dtype, mode="r", shape=records.shape, order="C")
    n = min(int(sample_count), len(records))
    indexes = np.linspace(0, len(records) - 1, num=n, dtype=np.int64)
    read_started = time.perf_counter()
    random_rows = reopened[indexes]
    random_read_seconds = time.perf_counter() - read_started
    partial_ok = arrays_equal(random_rows, records[indexes])
    first_field_ok = arrays_equal(reopened[0:1], records[0:1])
    metadata = {
        "format": "numpy.memmap",
        "path": data_path.name,
        "schema_version": schema_version,
        "shape": list(records.shape),
        "dtype": records.dtype.descr,
        "order": "C",
        "mode_reopened": "read-only",
        "row_chunk_size": step,
        "sample_indices": indexes.tolist(),
        "random_row_validation_ok": partial_ok,
        "first_row_validation_ok": first_field_ok,
        "file_size_bytes": int(data_path.stat().st_size),
        "source_nbytes": int(records.nbytes),
        "write_seconds": float(write_seconds),
        "random_access_read_seconds": float(random_read_seconds),
        "provenance": "Unit IV bounded synthetic simulation lots; synthetic-only records",
    }
    del reopened
    gc.collect()
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if not (partial_ok and first_field_ok):
        raise AssertionError("memmap readback did not match source structured array")
    if metadata["file_size_bytes"] != records.nbytes:
        raise AssertionError("memmap file size does not match the array's expected bytes")
    return metadata
