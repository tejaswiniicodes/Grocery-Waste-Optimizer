"""HDF5 hierarchy writer with lazy h5py import and typed table conversion."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from grocery_optimizer.storage.structured_arrays import arrays_equal


def _missing_scalar(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if np.isscalar(value):
        try:
            return bool(pd.isna(value))
        except (TypeError, ValueError):
            return False
    return False


def _text_value(value: Any) -> str:
    if _missing_scalar(value):
        return ""
    if isinstance(value, (dict, list, tuple, set)):
        return json.dumps(value, default=str, sort_keys=True)
    return value.isoformat() if isinstance(value, pd.Timestamp) else str(value)


def _frame_array(frame: pd.DataFrame) -> np.ndarray:
    """Convert a frame to a non-object structured dtype with adequate UTF-8 widths."""
    arrays: list[tuple[str, Any]] = []
    values_by_name: dict[str, list[Any]] = {}
    for name in frame.columns:
        series = frame[name]
        values = series.tolist()
        values_by_name[name] = values
        if pd.api.types.is_bool_dtype(series.dtype):
            arrays.append((str(name), "u1"))
        elif pd.api.types.is_integer_dtype(series.dtype):
            arrays.append((str(name), "<i8"))
        elif pd.api.types.is_float_dtype(series.dtype):
            arrays.append((str(name), "<f8"))
        elif pd.api.types.is_datetime64_any_dtype(series.dtype) or name.endswith("_ts") or name.endswith("_at"):
            arrays.append((str(name), "<i8"))
        else:
            strings = [_text_value(value) for value in values]
            width = max(1, *(len(value.encode("utf-8")) for value in strings))
            arrays.append((str(name), f"S{width}"))
    dtype = np.dtype(arrays)
    result = np.empty(len(frame), dtype=dtype)
    for name in frame.columns:
        target_type = dtype[str(name)]
        for index, value in enumerate(values_by_name[str(name)]):
            if target_type.kind == "S":
                text = _text_value(value)
                encoded = text.encode("utf-8")
                if len(encoded) > target_type.itemsize:
                    raise ValueError(f"string value would be truncated in {name}")
                result[str(name)][index] = encoded
            elif target_type.kind == "i" and (pd.api.types.is_datetime64_any_dtype(frame[str(name)].dtype) or str(name).endswith("_ts") or str(name).endswith("_at")):
                result[str(name)][index] = pd.Timestamp(value).value if not _missing_scalar(value) else np.iinfo(np.int64).min
            elif target_type.kind in "iu" and _missing_scalar(value):
                result[str(name)][index] = 0
            elif _missing_scalar(value):
                result[str(name)][index] = np.nan
            else:
                result[str(name)][index] = value
    return result


def _dataset(group: Any, name: str, frame: pd.DataFrame, chunk_rows: int, compression_level: int, timezone: str) -> Any:
    data = _frame_array(frame)
    options: dict[str, Any] = {}
    if len(data) >= max(32, chunk_rows):
        options.update(chunks=(min(chunk_rows, len(data)),), compression="gzip", compression_opts=compression_level, shuffle=True)
    dataset = group.create_dataset(name, data=data, **options)
    dataset.attrs["rows"] = int(len(data))
    dataset.attrs["dtype_description"] = json.dumps(data.dtype.descr)
    dataset.attrs["timestamp_representation"] = "int64 UTC epoch nanoseconds; string-form timestamps use ISO 8601"
    dataset.attrs["timezone"] = timezone
    dataset.attrs["compression"] = dataset.compression or "none"
    return dataset


def write_hdf5(bundle: dict[str, Any], output_path: Path, phase6_config: dict[str, Any]) -> dict[str, Any]:
    """Create project hierarchy, compression/chunk attributes, and verify readback."""
    try:
        import h5py
    except Exception as exc:
        raise RuntimeError(f"h5py import unavailable: {type(exc).__name__}: {exc}") from exc
    output_path.parent.mkdir(parents=True, exist_ok=True)
    settings = phase6_config["storage"]
    chunk_rows = int(settings["chunk_rows"])
    compression_level = int(settings["compression_level"])
    timezone = str(settings["timezone"])
    schema_version = str(settings["schema_version"])
    checks: list[dict[str, Any]] = []
    with h5py.File(output_path, "w") as h5:
        h5.attrs["project"] = "Project 24 - Unit IV"
        h5.attrs["schema_version"] = schema_version
        h5.attrs["timezone"] = timezone
        h5.attrs["synthetic_only"] = True
        inventory = h5.require_group("inventory")
        sensors = h5.require_group("sensors")
        sim_group = h5.require_group("simulation")
        products_group = h5.require_group("products")
        stores_group = h5.require_group("stores")
        metadata = h5.require_group("metadata")
        lot_dataset = _dataset(inventory, "lots", bundle["lots"], chunk_rows, compression_level, timezone)
        daily_dataset = _dataset(inventory, "daily", bundle["daily"], chunk_rows, compression_level, timezone)
        sensor_dataset = _dataset(sensors, "readings", bundle["sensors"], chunk_rows, compression_level, timezone)
        _dataset(products_group, "master", bundle["products"], chunk_rows, compression_level, timezone)
        _dataset(stores_group, "master", bundle["stores"], chunk_rows, compression_level, timezone)
        scenario_frames = {
            "summary": bundle["summaries"], "daily": bundle["daily"],
            "decisions": bundle["decisions"], "demand": bundle["demand"],
            "lots": bundle["lots"], "events": bundle["events"],
            "waste": bundle["waste"], "hourly": bundle["hourly"],
        }
        for scenario in bundle["scenario_names"]:
            scenario_node = sim_group.require_group(str(scenario))
            scenario_node.attrs["scenario_config_json"] = json.dumps(phase6_config["scenarios"][scenario], sort_keys=True)
            for seed in bundle["seeds"]:
                seed_node = scenario_node.require_group(f"seed_{int(seed)}")
                for policy in ("baseline", "optimized"):
                    policy_node = seed_node.require_group(policy)
                    policy_node.attrs["policy_id"] = policy
                    for table_name, frame in scenario_frames.items():
                        subset = frame
                        if not frame.empty:
                            for column, value in (("scenario", scenario), ("seed", int(seed)), ("policy", policy)):
                                if column in subset.columns:
                                    subset = subset[subset[column] == value]
                        if len(subset):
                            _dataset(policy_node, table_name, subset.reset_index(drop=True), chunk_rows, compression_level, timezone)
        meta_text = json.dumps({
            "schema_version": schema_version,
            "start_date": bundle["start_date"], "days": bundle["days"],
            "scenarios": bundle["scenario_names"], "seeds": bundle["seeds"],
            "storage_timezone": timezone,
            "model_id": "synthetic_hist_gradient (frozen Unit II)",
            "optimizer_config": "configs/unit4_optimization.yaml",
            "source": "Unit IV synthetic paired experiment; no Phase 2 records duplicated",
        }, sort_keys=True)
        metadata.create_dataset("provenance_json", data=np.bytes_(meta_text))
        metadata.attrs["format"] = "UTF-8 JSON provenance document"
        metadata.attrs["run_seeds"] = np.asarray(bundle["seeds"], dtype=np.int64)
        metadata.attrs["scenario_names"] = ",".join(bundle["scenario_names"])
        for name, source, stored in (("lots", bundle["lots"], lot_dataset), ("daily", bundle["daily"], daily_dataset), ("sensor readings", bundle["sensors"], sensor_dataset)):
            expected = _frame_array(source)
            actual = stored[:]
            matches = arrays_equal(expected, actual)
            checks.append({"dataset": name, "roundtrip_ok": bool(matches), "shape": list(actual.shape), "dtype": str(actual.dtype), "chunks": stored.chunks, "compression": stored.compression, "sample_read_rows": int(min(3, len(actual)))})
            if len(actual):
                _ = stored[: min(3, len(actual))]
        h5.flush()
    if not all(row["roundtrip_ok"] for row in checks):
        raise AssertionError("HDF5 data did not round-trip exactly")
    return {
        "status": "written_and_verified", "path": str(output_path),
        "file_size_bytes": int(output_path.stat().st_size), "schema_version": schema_version,
        "groups": ["inventory/lots", "inventory/daily", "sensors/readings", "simulation/{scenario}/seed_{seed}/{baseline,optimized}", "products/master", "stores/master", "metadata/provenance_json"],
        "checks": checks,
    }
