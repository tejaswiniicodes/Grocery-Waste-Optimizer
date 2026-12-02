"""Memory-aware schema inspection and reproducible sample generation."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import yaml


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
MANIFEST = REPORTS / "dataset_manifest.csv"
SEED = 42
TABLE_EXTENSIONS = {".csv", ".tsv", ".parquet", ".json", ".jsonl", ".xlsx", ".xls"}


def _read_config() -> dict[str, Any]:
    with (ROOT / "configs" / "datasets.yaml").open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)["datasets"]


def _file_format(path: Path) -> str:
    return path.suffix.lower().lstrip(".") or "unknown"


def _is_html(path: Path) -> bool:
    try:
        return path.open("rb").read(512).lstrip().lower().startswith((b"<!doctype html", b"<html"))
    except OSError:
        return False


def _dates_from_series(series: pd.Series) -> tuple[int, str | None, str | None]:
    parsed = pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
    invalid = int((series.notna() & parsed.isna()).sum())
    valid = parsed.dropna()
    return invalid, valid.min().isoformat() if not valid.empty else None, valid.max().isoformat() if not valid.empty else None


def inspect_parquet(path: Path, batch_size: int = 65_536) -> dict[str, Any]:
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    columns = schema.names
    missing = {name: 0 for name in columns}
    unique: dict[str, set[Any]] = defaultdict(set)
    date_stats: dict[str, dict[str, Any]] = {}
    date_columns = [c for c in columns if re.search(r"(^dt$|date|time|timestamp)", c, re.I)]
    for batch in parquet.iter_batches(batch_size=batch_size):
        for index, field in enumerate(schema):
            array = batch.column(index)
            missing[field.name] += array.null_count
            if field.name.lower() in {"product_id", "item_id", "sku_id", "store_id", "sensor_id", "city_id"}:
                unique[field.name].update(x for x in array.to_pylist() if x is not None)
            if field.name in date_columns:
                stats = date_stats.setdefault(field.name, {"invalid": 0, "min": None, "max": None})
                invalid, minimum, maximum = _dates_from_series(pd.Series(array.to_pylist()))
                stats["invalid"] += invalid
                if minimum and (stats["min"] is None or minimum < stats["min"]):
                    stats["min"] = minimum
                if maximum and (stats["max"] is None or maximum > stats["max"]):
                    stats["max"] = maximum
    return {
        "file_format": "parquet",
        "file_size_bytes": path.stat().st_size,
        "row_count": parquet.metadata.num_rows,
        "column_count": len(columns),
        "columns": [{"name": field.name, "dtype": str(field.type)} for field in schema],
        "missing_value_counts": missing,
        "unique_identifier_counts": {name: len(values) for name, values in unique.items()},
        "date_ranges_and_parse_checks": date_stats,
        "duplicate_record_count": {"value": None, "status": "not_computed_for_large_parquet"},
        "sha256": None,
    }


def inspect_delimited(path: Path, chunksize: int = 100_000) -> dict[str, Any]:
    separator = "\t" if path.suffix.lower() == ".tsv" else None
    reader = pd.read_csv(path, sep=separator, engine="python", chunksize=chunksize, encoding="utf-8-sig")
    row_count = 0
    missing: dict[str, int] = {}
    unique: dict[str, set[Any]] = defaultdict(set)
    date_stats: dict[str, dict[str, Any]] = {}
    duplicate_count = 0
    seen_rows: set[bytes] = set()
    columns: list[dict[str, str]] = []
    for chunk_number, chunk in enumerate(reader):
        if not columns:
            columns = [{"name": str(name), "dtype": str(dtype)} for name, dtype in chunk.dtypes.items()]
            missing = {str(name): 0 for name in chunk.columns}
        row_count += len(chunk)
        missing_chunk = chunk.isna().sum()
        for column, value in missing_chunk.items():
            missing[str(column)] += int(value)
        for column in chunk.columns:
            name = str(column)
            if name.lower() in {"product_id", "item_id", "sku_id", "store_id", "sensor_id", "city_id"}:
                unique[name].update(x for x in chunk[column].dropna().unique().tolist())
            if re.search(r"(^dt$|date|time|timestamp)", name, re.I):
                invalid, minimum, maximum = _dates_from_series(chunk[column])
                stats = date_stats.setdefault(name, {"invalid": 0, "min": None, "max": None})
                stats["invalid"] += invalid
                if minimum and (stats["min"] is None or minimum < stats["min"]):
                    stats["min"] = minimum
                if maximum and (stats["max"] is None or maximum > stats["max"]):
                    stats["max"] = maximum
        # Exact duplicate whole-row count for ordinary files; cap memory on very large tables.
        if path.stat().st_size <= 100 * 1024 * 1024:
            for row in chunk.itertuples(index=False, name=None):
                key = repr(tuple(None if pd.isna(v) else v for v in row)).encode("utf-8", "replace")
                if key in seen_rows:
                    duplicate_count += 1
                else:
                    seen_rows.add(key)
    duplicate_result = ({"value": duplicate_count, "status": "exact"} if path.stat().st_size <= 100 * 1024 * 1024
                        else {"value": None, "status": "not_computed_for_large_file"})
    return {
        "file_format": _file_format(path),
        "file_size_bytes": path.stat().st_size,
        "row_count": row_count,
        "column_count": len(columns),
        "columns": columns,
        "missing_value_counts": missing,
        "unique_identifier_counts": {name: len(values) for name, values in unique.items()},
        "date_ranges_and_parse_checks": date_stats,
        "duplicate_record_count": duplicate_result,
        "sha256": None,
    }


def inspect_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as stream:
        obj = json.load(stream)
    # USDA FoodKeeper is distributed as workbook-like JSON: a top-level object
    # contains named sheets. Report each sheet's actual row and field structure
    # rather than mistaking the list of sheets for the data records.
    if isinstance(obj, dict) and isinstance(obj.get("sheets"), list):
        sheets: dict[str, Any] = {}
        total_rows = 0
        for index, sheet in enumerate(obj["sheets"]):
            if not isinstance(sheet, dict):
                continue
            name = str(sheet.get("name", f"sheet_{index + 1}"))
            data = sheet.get("data", [])
            data = data if isinstance(data, list) else []
            total_rows += len(data)
            fields = sorted({str(key) for record in data[:500] if isinstance(record, dict) for key in record})
            sheets[name] = {"row_count": len(data), "columns": fields,
                            "data_row_type": type(data[0]).__name__ if data else None}
        return {
            "file_format": "json", "file_size_bytes": path.stat().st_size,
            "row_count": total_rows, "column_count": None, "columns": [],
            "missing_value_counts": {}, "unique_identifier_counts": {},
            "date_ranges_and_parse_checks": {},
            "duplicate_record_count": {"value": None, "status": "not_computed_for_nested_json"},
            "record_container": "$.sheets[*].data", "sheets": sheets, "sha256": None,
        }

    records: list[Any]
    if isinstance(obj, list):
        records = obj
    elif isinstance(obj, dict):
        list_values = [(k, v) for k, v in obj.items() if isinstance(v, list)]
        if list_values:
            key, records = max(list_values, key=lambda pair: len(pair[1]))
            selected_path = key
        else:
            records, selected_path = [obj], "$"
    else:
        records, selected_path = [], "$"
    if isinstance(obj, list):
        selected_path = "$"
    columns = sorted({str(key) for record in records[:500] if isinstance(record, dict) for key in record})
    missing = {column: sum(not isinstance(record, dict) or record.get(column) is None for record in records) for column in columns}
    return {
        "file_format": "json",
        "file_size_bytes": path.stat().st_size,
        "row_count": len(records),
        "column_count": len(columns),
        "columns": [{"name": c, "dtype": "JSON value; inspect nested records"} for c in columns],
        "missing_value_counts": missing,
        "unique_identifier_counts": {},
        "date_ranges_and_parse_checks": {},
        "duplicate_record_count": {"value": None, "status": "not_computed_for_nested_json"},
        "record_container": selected_path,
        "sha256": None,
    }


def inspect_file(path: Path) -> dict[str, Any]:
    if _is_html(path):
        raise ValueError(f"HTML/error page found where a data file was expected: {path}")
    ext = path.suffix.lower()
    if ext == ".parquet":
        return inspect_parquet(path)
    if ext in {".csv", ".tsv"}:
        return inspect_delimited(path)
    if ext == ".json":
        return inspect_json(path)
    if ext == ".jsonl":
        with path.open("r", encoding="utf-8-sig") as stream:
            count = sum(1 for line in stream if line.strip())
        return {"file_format": "jsonl", "file_size_bytes": path.stat().st_size, "row_count": count,
                "column_count": None, "columns": [], "missing_value_counts": {},
                "unique_identifier_counts": {}, "date_ranges_and_parse_checks": {},
                "duplicate_record_count": {"value": None, "status": "not_computed"}, "sha256": None}
    if ext in {".xlsx", ".xls"}:
        book = pd.ExcelFile(path, engine="xlrd" if ext == ".xls" else "openpyxl")
        sheets = {}
        total_rows = 0
        duplicate_rows = 0
        all_rows_counted = True
        for sheet in book.sheet_names:
            full_read = path.stat().st_size <= 100 * 1024 * 1024
            frame = pd.read_excel(book, sheet_name=sheet, nrows=None if full_read else 1000)
            if full_read:
                total_rows += len(frame)
                duplicate_rows += int(frame.duplicated().sum())
            else:
                all_rows_counted = False
            sheets[sheet] = {
                "row_count": len(frame) if full_read else None,
                "rows_read": len(frame),
                "schema_status": "complete" if full_read else "first 1000 rows sampled",
                "column_count": len(frame.columns),
                "columns": [{"name": str(c), "dtype": str(t), "missing": int(frame[c].isna().sum())}
                            for c, t in frame.dtypes.items()],
                "duplicate_record_count": int(frame.duplicated().sum()) if full_read else None,
            }
        return {"file_format": ext.lstrip("."), "file_size_bytes": path.stat().st_size,
                "row_count": total_rows if all_rows_counted else None,
                "column_count": None, "columns": [], "sheets": sheets, "missing_value_counts": {},
                "unique_identifier_counts": {}, "date_ranges_and_parse_checks": {},
                "duplicate_record_count": {"value": duplicate_rows if all_rows_counted else None,
                                            "status": "exact" if all_rows_counted else "not_computed_for_large_workbook"}, "sha256": None}
    if ext == ".zip":
        with zipfile.ZipFile(path) as archive:
            entries = [item for item in archive.infolist() if not item.is_dir()]
        return {"file_format": "zip", "file_size_bytes": path.stat().st_size, "row_count": None,
                "column_count": None, "columns": [], "missing_value_counts": {},
                "unique_identifier_counts": {}, "date_ranges_and_parse_checks": {},
                "duplicate_record_count": {"value": None, "status": "not_applicable"},
                "archive_member_count": len(entries), "archive_members": [e.filename for e in entries], "sha256": None}
    return {"file_format": _file_format(path), "file_size_bytes": path.stat().st_size, "row_count": None,
            "column_count": None, "columns": [], "missing_value_counts": {},
            "unique_identifier_counts": {}, "date_ranges_and_parse_checks": {},
            "duplicate_record_count": {"value": None, "status": "not_applicable_or_unsupported"}, "sha256": None}


def _sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_data() -> list[dict[str, str]]:
    if not MANIFEST.exists():
        return []
    with MANIFEST.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_manifest(rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    fields = list(rows[0])
    with MANIFEST.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _sample_freshretailnet(data_files: dict[str, Path]) -> dict[str, Any]:
    """Choose fixed store/product pairs and retain all selected dates by split."""
    train = data_files.get("train")
    if train is None:
        return {"status": "skipped", "reason": "train.parquet unavailable"}
    parquet = pq.ParquetFile(train)
    store_products: dict[int, set[int]] = defaultdict(set)
    for batch in parquet.iter_batches(batch_size=100_000, columns=["store_id", "product_id"]):
        stores = batch.column(0).to_pylist()
        products = batch.column(1).to_pylist()
        for store, product in zip(stores, products):
            if store is not None and product is not None:
                store_products[int(store)].add(int(product))
    eligible = sorted(store for store, products in store_products.items() if len(products) >= 10)
    if len(eligible) < 3:
        return {"status": "skipped", "reason": f"Only {len(eligible)} stores have at least 10 products"}
    rng = random.Random(SEED)
    selected_stores = sorted(rng.sample(eligible, min(4, len(eligible))))
    selected: dict[int, list[int]] = {}
    for store in selected_stores:
        choices = sorted(store_products[store])
        selected[store] = sorted(rng.sample(choices, min(20, len(choices))))

    sample_dir = ROOT / "data" / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    pair_filter = None
    for store, products in selected.items():
        item = (ds.field("store_id") == store) & ds.field("product_id").isin(products)
        pair_filter = item if pair_filter is None else (pair_filter | item)
    samples = {}
    for split, path in data_files.items():
        parquet_dataset = ds.dataset(path, format="parquet")
        writer = None
        target = sample_dir / f"freshretailnet_{split}_sample.parquet"
        row_count = 0
        for batch in parquet_dataset.to_batches(filter=pair_filter, batch_size=65_536):
            if writer is None:
                writer = pq.ParquetWriter(target, batch.schema)
            writer.write_batch(batch)
            row_count += batch.num_rows
        if writer:
            writer.close()
            samples[split] = {"path": target.relative_to(ROOT).as_posix(), "rows": row_count}
        elif target.exists():
            target.unlink()
            samples[split] = {"path": target.relative_to(ROOT).as_posix(), "rows": 0}
        else:
            samples[split] = {"path": None, "rows": 0}
    ids_path = sample_dir / "freshretailnet_selected_ids.json"
    ids_path.write_text(json.dumps({"seed": SEED, "strategy": "4 eligible stores; up to 20 store-product pairs per store; retain all available dates in each official split", "selected": selected, "samples": samples}, indent=2), encoding="utf-8")
    return {"status": "success", "seed": SEED, "selected_stores": selected, "samples": samples,
            "ids_file": ids_path.relative_to(ROOT).as_posix()}


def generate_samples(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    fresh_files: dict[str, Path] = {}
    for summary in summaries:
        path = ROOT / summary["local_file_path"]
        if summary["dataset_id"] == "freshretailnet" and path.suffix.lower() == ".parquet":
            if path.name in {"train.parquet", "eval.parquet"}:
                fresh_files[path.stem] = path
    fresh_result = _sample_freshretailnet(fresh_files)
    # For the smaller reference tables, use a seeded sample of actual rows. Large wide M5 CSVs
    # are sampled by taking a fixed seeded reservoir from streaming chunks; no sources are joined.
    generic_results = []
    rng = random.Random(SEED)
    for summary in summaries:
        path = ROOT / summary["local_file_path"]
        if summary["dataset_id"] == "freshretailnet" or path.suffix.lower() not in {".csv", ".tsv", ".json", ".jsonl", ".xlsx", ".xls"}:
            continue
        target_dir = ROOT / "data" / "samples" / summary["dataset_id"]
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{path.stem}_sample.csv"
        try:
            if path.suffix.lower() in {".csv", ".tsv"}:
                separator = "\t" if path.suffix.lower() == ".tsv" else None
                reader = pd.read_csv(path, sep=separator, engine="python", chunksize=50_000, encoding="utf-8-sig")
                reservoir: list[tuple[int, dict[str, Any]]] = []
                index = 0
                for chunk in reader:
                    for record in chunk.to_dict(orient="records"):
                        if index < 500:
                            reservoir.append((index, record))
                        else:
                            choice = rng.randrange(index + 1)
                            if choice < 500:
                                reservoir[choice] = (index, record)
                        index += 1
                sampled = pd.DataFrame([r for _, r in sorted(reservoir)])
                sampled.to_csv(target, index=False)
                rows = len(sampled)
            elif path.suffix.lower() == ".json":
                with path.open("r", encoding="utf-8-sig") as stream:
                    data = json.load(stream)
                if isinstance(data, list):
                    n = min(500, len(data))
                    sampled = random.Random(SEED).sample(data, n) if n else []
                    pd.json_normalize(sampled).to_csv(target, index=False)
                    rows = n
                else:
                    continue
            elif path.suffix.lower() == ".jsonl":
                lines = [line for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
                sampled = random.Random(SEED).sample(lines, min(500, len(lines)))
                target.write_text("\n".join(sampled) + "\n", encoding="utf-8")
                rows = len(sampled)
            else:
                sheet_name = "Product" if summary["dataset_id"] == "foodkeeper" else 0
                frame = pd.read_excel(path, sheet_name=sheet_name, engine="xlrd" if path.suffix.lower() == ".xls" else "openpyxl")
                frame = frame.sample(n=min(500, len(frame)), random_state=SEED).sort_index()
                frame.to_csv(target, index=False)
                rows = len(frame)
            generic_results.append({"dataset_id": summary["dataset_id"], "source_file": summary["local_file_path"],
                                    "sample_file": target.relative_to(ROOT).as_posix(), "rows": rows,
                                    "seed": SEED,
                                    "strategy": "seeded reservoir sample" if path.suffix.lower() in {".csv", ".tsv"} else "seeded row sample from the primary workbook sheet"})
        except Exception as exc:
            generic_results.append({"dataset_id": summary["dataset_id"], "source_file": summary["local_file_path"],
                                    "status": "skipped", "reason": f"{type(exc).__name__}: {exc}"})
    return {"freshretailnet": fresh_result, "other_files": generic_results}


def _write_data_dictionary(summaries: list[dict[str, Any]]) -> None:
    lines = ["# Data Dictionary", "", "Generated from local files by `scripts/inspect_data.py`. Raw files remain unchanged.", ""]
    for summary in summaries:
        lines.extend([f"## {summary['dataset_name']} — `{summary['local_file_path']}`", ""])
        if summary.get("sheets"):
            lines.append(f"- Format: `{summary['file_format']}` workbook; rows across sheets: `{summary.get('row_count')}`; columns vary by sheet ({len(summary['sheets'])} sheets)")
        else:
            lines.append(f"- Format: `{summary['file_format']}`; rows: `{summary.get('row_count')}`; columns: `{summary.get('column_count')}`")
        lines.append(f"- License: {summary['license']}; origin: `{summary['data_origin']}`")
        if summary.get("schema_status"):
            lines.append(f"- Schema status: {summary['schema_status']}")
        columns = summary.get("columns", [])
        if columns:
            lines.extend(["", "| Column | Observed type | Missing |", "|---|---|---:|"])
            for col in columns:
                lines.append(f"| `{col['name']}` | `{col['dtype']}` | {summary.get('missing_value_counts', {}).get(col['name'], 'N/A')} |")
        elif not summary.get("sheets"):
            lines.append("- Column schema: unavailable or not applicable; see the corresponding status in the analysis report.")
        else:
            lines.append("- Column names and missing counts are reported separately for each sheet below.")
        for sheet_name, sheet in summary.get("sheets", {}).items():
            lines.extend(["", f"### Sheet: `{sheet_name}` — rows: {sheet.get('row_count', 'N/A')}; columns: {sheet.get('column_count', 'N/A')}"])
            sheet_columns = sheet.get("columns", [])
            if sheet_columns and isinstance(sheet_columns[0], dict):
                lines.extend(["", "| Column | Observed type | Missing |", "|---|---|---:|"])
                for col in sheet_columns:
                    lines.append(f"| `{col['name']}` | `{col.get('dtype', 'JSON value')}` | {col.get('missing', 'N/A')} |")
            elif sheet_columns:
                lines.append("- Fields: " + ", ".join(f"`{field}`" for field in sheet_columns))
        lines.append("")
    (ROOT / "docs" / "DATA_DICTIONARY.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", action="store_true", help="generate reproducible samples from available records")
    args = parser.parse_args()
    configs = _read_config()
    manifest_rows = _manifest_data()
    summaries = []
    for row in manifest_rows:
        rel = row.get("local_file_path", "")
        if not rel:
            continue
        path = ROOT / Path(rel)
        if not path.is_file():
            summary = {"dataset_id": row["dataset_id"], "dataset_name": row["dataset_name"],
                       "source_url": row["source_url"], "local_file_path": rel, "file_format": row.get("file_format", "unknown"),
                       "file_size_bytes": None, "row_count": None, "column_count": None, "columns": [],
                       "missing_value_counts": {}, "duplicate_record_count": {"value": None, "status": "file_missing"},
                       "inspection_status": "file_missing"}
        else:
            try:
                summary = inspect_file(path)
                summary["inspection_status"] = "success"
            except Exception as exc:
                summary = {"file_format": _file_format(path), "file_size_bytes": path.stat().st_size,
                           "row_count": None, "column_count": None, "columns": [], "missing_value_counts": {},
                           "duplicate_record_count": {"value": None, "status": "inspection_failed"},
                           "inspection_status": "failed", "inspection_error": f"{type(exc).__name__}: {exc}"}
            summary.update({"dataset_id": row["dataset_id"], "dataset_name": row["dataset_name"],
                            "source_url": row["source_url"], "license": row["license"],
                            "data_origin": row["data_origin"], "local_file_path": rel,
                            "download_url": row.get("download_url"), "source_version": row.get("source_version")})
            summary["sha256"] = _sha256(path)
            row["row_count"] = "" if summary.get("row_count") is None else str(summary["row_count"])
            row["column_count"] = "" if summary.get("column_count") is None else str(summary["column_count"])
            row["file_size_bytes"] = str(path.stat().st_size)
            row["sha256"] = summary["sha256"]
        summaries.append(summary)
    REPORTS.mkdir(parents=True, exist_ok=True)
    output = REPORTS / "dataset_analysis.json"
    output.write_text(json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat(), "datasets": summaries}, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_manifest(manifest_rows)
    _write_data_dictionary(summaries)
    sample_result = generate_samples(summaries) if args.samples else None
    if sample_result is not None:
        (REPORTS / "sample_generation.json").write_text(json.dumps(sample_result, indent=2), encoding="utf-8")
    print(f"Inspected {len(summaries)} manifest files. Report: {output.relative_to(ROOT)}")
    if sample_result is not None:
        print(f"Sample report: {(REPORTS / 'sample_generation.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
