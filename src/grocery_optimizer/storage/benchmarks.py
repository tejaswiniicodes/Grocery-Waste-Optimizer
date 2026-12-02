"""Comparable file-size, write, full-read and partial-read storage benchmark."""
from __future__ import annotations

import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from grocery_optimizer.storage.structured_arrays import arrays_equal


def _median(operation: Callable[[], Any], repeats: int) -> tuple[float, Any]:
    timings: list[float] = []
    result: Any = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = operation()
        timings.append(time.perf_counter() - start)
    return float(statistics.median(timings)), result


def benchmark_storage(frame: pd.DataFrame, output_dir: Path, repeats: int = 5) -> dict[str, Any]:
    """Benchmark the same numeric columns; report blocked formats without claiming results."""
    numeric = frame.select_dtypes(include=[np.number]).copy()
    if numeric.empty:
        raise ValueError("storage benchmark requires numeric logical records")
    numeric = numeric.reset_index(drop=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "benchmark_daily.csv"
    parquet_path = output_dir / "benchmark_daily.parquet"
    mmap_path = output_dir / "benchmark_daily.memmap"
    hdf5_path = output_dir / "benchmark_daily.h5"
    array = numeric.to_records(index=False)
    partial_rows = min(128, len(numeric))
    results: list[dict[str, Any]] = []

    def run_format(name: str, path: Path, writer: Callable[[], Any], reader: Callable[[], Any], partial: Callable[[], Any]) -> None:
        write_seconds, _ = _median(writer, repeats)
        full_seconds, full = _median(reader, repeats)
        part_seconds, part = _median(partial, repeats)
        if isinstance(full, np.ndarray):
            integrity = arrays_equal(full, array)
        else:
            expected = numeric.to_numpy()
            actual = full.to_numpy()
            integrity = expected.shape == actual.shape and np.allclose(expected, actual, equal_nan=True)
        results.append({
            "format": name, "status": "ok", "shape": [len(numeric), len(numeric.columns)],
            "file_size_bytes": int(path.stat().st_size), "write_median_seconds": write_seconds,
            "full_read_median_seconds": full_seconds, "partial_read_median_seconds": part_seconds,
            "partial_rows_or_values": partial_rows, "integrity_ok": integrity,
            "memory_measurement": "not measured: platform-independent peak RSS was not available",
        })
        del full, part
        gc.collect()
        if not integrity:
            raise AssertionError(f"{name} readback differs from source numeric table")

    run_format(
        "CSV", csv_path,
        lambda: numeric.to_csv(csv_path, index=False),
        lambda: pd.read_csv(csv_path),
        lambda: pd.read_csv(csv_path, nrows=partial_rows),
    )
    run_format(
        "Parquet (snappy)", parquet_path,
        lambda: numeric.to_parquet(parquet_path, index=False, compression="snappy"),
        lambda: pd.read_parquet(parquet_path),
        lambda: pd.read_parquet(parquet_path, columns=[numeric.columns[0]]).head(partial_rows),
    )

    def write_memmap() -> None:
        mapped = np.memmap(mmap_path, dtype=array.dtype, mode="w+", shape=array.shape)
        chunk = max(1, min(1024, len(array)))
        for start in range(0, len(array), chunk):
            mapped[start : start + chunk] = array[start : start + chunk]
        mapped.flush()
        del mapped
    def read_memmap() -> np.ndarray:
        return np.array(np.memmap(mmap_path, dtype=array.dtype, mode="r", shape=array.shape))
    def read_memmap_partial() -> np.ndarray:
        view = np.memmap(mmap_path, dtype=array.dtype, mode="r", shape=array.shape)
        result = np.array(view[:partial_rows])
        del view
        return result
    run_format("NumPy memmap (uncompressed)", mmap_path, write_memmap, read_memmap, read_memmap_partial)

    try:
        import h5py
        def write_hdf5() -> None:
            with h5py.File(hdf5_path, "w") as handle:
                dataset = handle.create_dataset("daily_numeric", data=array, chunks=True, compression="gzip", compression_opts=1, shuffle=True)
                dataset.attrs["schema"] = "same numeric columns as CSV/Parquet/memmap"
        def read_hdf5() -> np.ndarray:
            with h5py.File(hdf5_path, "r") as handle:
                return handle["daily_numeric"][:]
        def read_hdf5_partial() -> np.ndarray:
            with h5py.File(hdf5_path, "r") as handle:
                return handle["daily_numeric"][:partial_rows]
        run_format("HDF5 (gzip level 1)", hdf5_path, write_hdf5, read_hdf5, read_hdf5_partial)
    except Exception as exc:
        results.append({
            "format": "HDF5 (gzip level 1)", "status": "blocked",
            "reason": f"{type(exc).__name__}: {exc}", "shape": [len(numeric), len(numeric.columns)],
            "file_size_bytes": None, "write_median_seconds": None,
            "full_read_median_seconds": None, "partial_read_median_seconds": None,
            "integrity_ok": None,
        })
    report = {
        "logical_data": "Numeric inventory/sales daily summary fields; identical column values for each available format",
        "rows": len(numeric), "columns": list(map(str, numeric.columns)),
        "repeats": int(repeats), "partial_rows": int(partial_rows),
        "compression": {"CSV": "none", "Parquet": "snappy", "HDF5": "gzip level 1", "memmap": "none"},
        "results": results,
    }
    (output_dir / "storage_benchmark.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report
