"""Run dataset-specific validation without editing raw data."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from inspect_data import ROOT, _manifest_data, _sha256


REPORTS = ROOT / "reports"
DETAILS = REPORTS / "validation_details"
FIELDS = ["dataset_id", "dataset_name", "local_file_path", "check", "result", "count", "severity", "details"]


def check_row(dataset_id: str, dataset_name: str, path: str, check: str, count: int | None,
              severity: str, details: str, result: str | None = None) -> dict[str, Any]:
    if result is None:
        result = "pass" if count == 0 else "issue" if count and count > 0 else "not_computed"
    return {"dataset_id": dataset_id, "dataset_name": dataset_name, "local_file_path": path,
            "check": check, "result": result, "count": count, "severity": severity, "details": details}


def _duplicate_keys_parquet(path: Path, keys: list[str]) -> int:
    """Count exact key duplicates using a disk-backed SQLite index, bounded memory."""
    temp = tempfile.NamedTemporaryFile(prefix="p24_keys_", suffix=".sqlite", dir=ROOT / "data" / "interim", delete=False)
    db_path = Path(temp.name)
    temp.close()
    duplicates = 0
    try:
        con = sqlite3.connect(db_path)
        con.execute("PRAGMA journal_mode=OFF")
        con.execute("PRAGMA synchronous=OFF")
        fields = ", ".join(f'"{name}" TEXT NOT NULL' for name in keys)
        key_names = ", ".join(f'"{name}"' for name in keys)
        con.execute(f"CREATE TABLE keys_seen ({fields}, PRIMARY KEY ({key_names})) WITHOUT ROWID")
        placeholders = ",".join("?" for _ in keys)
        sql = f"INSERT OR IGNORE INTO keys_seen VALUES ({placeholders})"
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=50_000, columns=keys):
            arrays = [batch.column(i).to_pylist() for i in range(len(keys))]
            values = [tuple("<NULL>" if value is None else str(value) for value in row) for row in zip(*arrays)]
            cursor = con.executemany(sql, values)
            duplicates += len(values) - max(0, cursor.rowcount)
            con.commit()
        con.close()
    finally:
        db_path.unlink(missing_ok=True)
    return duplicates


def _freshretail_checks(path: Path, row: dict[str, str]) -> list[dict[str, Any]]:
    result = []
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    names = set(schema.names)
    required = ["city_id", "store_id", "product_id", "dt", "sale_amount", "hours_sale",
                "hours_stock_status", "discount", "holiday_flag", "activity_flag", "stock_hour6_22_cnt"]
    missing_columns = sorted(set(required) - names)
    result.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"],
                            "required_primary_columns", len(missing_columns), "high",
                            f"Missing columns: {missing_columns}"))
    negative_sales = missing_ids = invalid_dates = noninteger_sales = invalid_discount = out_of_range_stock = 0
    for batch in pf.iter_batches(batch_size=65_536):
        frame = batch.to_pandas()
        if "sale_amount" in frame:
            negative_sales += int((frame["sale_amount"] < 0).sum())
            noninteger_sales += int(((frame["sale_amount"] % 1).abs() > 1e-9).sum())
        if "product_id" in frame:
            missing_ids += int(frame["product_id"].isna().sum())
        if "dt" in frame:
            invalid_dates += int(pd.to_datetime(frame["dt"], errors="coerce").isna().sum())
        if "discount" in frame:
            invalid_discount += int(((frame["discount"] < 0) | (frame["discount"] > 1.1)).sum())
        if "stock_hour6_22_cnt" in frame:
            out_of_range_stock += int(((frame["stock_hour6_22_cnt"] < 0) | (frame["stock_hour6_22_cnt"] > 16)).sum())
    result.extend([
        check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "negative_sale_amount", negative_sales, "high", "sale_amount is normalized; negative values are still invalid"),
        check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "missing_product_identifier", missing_ids, "high", "Counts null product_id values"),
        check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "invalid_dates", invalid_dates, "high", "dt must parse as YYYY-MM-DD"),
        check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "normalized_noninteger_sales", noninteger_sales, "info", "Non-integer normalized values are expected; do not cast to unit counts", "pass"),
        check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "discount_outside_expected_ratio_range", invalid_discount, "medium", "Dataset card defines discount as a price ratio (1.0 full price); observed value limit checked against 1.1"),
        check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "stockout_hours_outside_0_16", out_of_range_stock, "medium", "stock_hour6_22_cnt counts out-of-stock hours from 06:00 through 22:00"),
    ])
    duplicate_keys = _duplicate_keys_parquet(path, [key for key in ["city_id", "store_id", "product_id", "dt"] if key in names])
    result.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"],
                            "duplicate_city_store_product_date_keys", duplicate_keys, "high", "Exact disk-backed duplicate count"))
    return result


def _inventory_checks(path: Path, row: dict[str, str]) -> list[dict[str, Any]]:
    output = []
    try:
        frame = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    except Exception as exc:
        return [check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "read_inventory_table", None, "high", str(exc), "failed")]
    columns = {str(c).lower(): c for c in frame.columns}
    stock_cols = [c for c in frame.columns if any(term in str(c).lower() for term in ("stock", "quantity", "qty", "sales", "volume"))]
    for column in stock_cols:
        values = pd.to_numeric(frame[column], errors="coerce")
        count = int((values < 0).sum())
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], f"negative_numeric_values:{column}", count, "high", "Potential negative inventory/sales quantity"))
    product_col = next((columns[k] for k in columns if any(term in k for term in ("product_id", "item_id", "sku"))), None)
    if product_col:
        missing = int(frame[product_col].isna().sum())
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "missing_product_identifier", missing, "high", f"Identifier column: {product_col}"))
        date_col = next((c for c in frame.columns if any(term in str(c).lower() for term in ("date", "time", "timestamp"))), None)
        if date_col:
            key = [product_col, date_col]
            output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"],
                                    "duplicate_item_date_keys", int(frame.duplicated(key).sum()), "medium",
                                    f"Repeated item IDs are expected across dates; checked composite key {key}"))
        else:
            output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"],
                                    "duplicate_product_identifiers", int(frame[product_col].duplicated().sum()), "medium",
                                    "Checked at the source table's product-master grain"))
    date_cols = [c for c in frame.columns if any(term in str(c).lower() for term in ("date", "time", "timestamp"))]
    parsed_dates: dict[str, pd.Series] = {}
    for date_col in date_cols:
        parsed = pd.to_datetime(frame[date_col], errors="coerce", format="mixed")
        parsed_dates[date_col] = parsed
        invalid = int((frame[date_col].notna() & parsed.isna()).sum())
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"],
                                f"invalid_dates:{date_col}", invalid, "medium", "Invalid non-empty date values are reported; source values remain unchanged"))
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"],
                                f"missing_dates:{date_col}", int(frame[date_col].isna().sum()), "medium", "Missing dates are reported; source values remain unchanged"))
    receipt = next((columns[k] for k in columns if "received" in k or "receipt" in k), None)
    expiry = next((columns[k] for k in columns if "expir" in k or "expiry" in k), None)
    if receipt and expiry:
        received = parsed_dates.get(receipt, pd.to_datetime(frame[receipt], errors="coerce", format="mixed"))
        expires = parsed_dates.get(expiry, pd.to_datetime(frame[expiry], errors="coerce", format="mixed"))
        invalid = int((received.notna() & expires.notna() & (expires < received)).sum())
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "expiry_before_receipt", invalid, "high", f"Compared {expiry} with {receipt}; invalid date rows are not modified"))
    price_col = next((c for c in frame.columns if "price" in str(c).lower()), None)
    if price_col:
        # Accept common currency formatting for validation only. This does not
        # write a normalized value back to the source file.
        price_text = frame[price_col].astype("string").str.replace(r"[^0-9+-.]", "", regex=True)
        prices = pd.to_numeric(price_text, errors="coerce")
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "invalid_unit_price", int((prices.isna() | (prices <= 0)).sum()), "medium", f"Checked {price_col} for missing/nonpositive values"))
    return output or [check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "inventory_schema_checks", None, "info", "No recognizable inventory fields were available")]


def _temperature_checks(path: Path, row: dict[str, str]) -> list[dict[str, Any]]:
    if path.suffix.lower() in {".csv", ".tsv"}:
        frame = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    elif path.suffix.lower() == ".xlsx":
        book = pd.ExcelFile(path)
        frames = [pd.read_excel(book, sheet_name=sheet) for sheet in book.sheet_names]
        frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    else:
        return [check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "temperature_schema", None, "info", "Unsupported temperature file format")]
    output = []
    temp_cols = [c for c in frame.columns if "temp" in str(c).lower()]
    time_col = next((c for c in frame.columns if any(term in str(c).lower() for term in ("time", "date", "timestamp"))), None)
    sensor_col = next((c for c in frame.columns if "sensor" in str(c).lower()), None)
    for temp_col in temp_cols:
        temps = pd.to_numeric(frame[temp_col], errors="coerce")
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], f"missing_temperature_values:{temp_col}", int(temps.isna().sum()), "medium", "Unit is source-defined and not inferred"))
        suspicious = int(((temps < -40) | (temps > 80)).sum())
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], f"suspicious_temperature_outside_-40_to_80:{temp_col}", suspicious, "medium", "Broad screening range only; not a food-safety threshold"))
    if time_col:
        times = pd.to_datetime(frame[time_col], errors="coerce", utc=True)
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "invalid_timestamps", int(times.isna().sum()), "high", f"Timestamp column {time_col}"))
        key_cols = [c for c in [sensor_col, time_col] if c]
        duplicates = int(frame.duplicated(key_cols).sum()) if key_cols else None
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "duplicate_sensor_observations", duplicates, "medium", f"Duplicate key fields: {key_cols}"))
        if sensor_col:
            ordered = pd.DataFrame({"sensor": frame[sensor_col], "time": times}).dropna().sort_values(["sensor", "time"])
            intervals = ordered.groupby("sensor")["time"].diff().dropna().dt.total_seconds() / 60
            output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "observation_interval_minutes", None, "info", f"Observed min={intervals.min() if not intervals.empty else 'N/A'}, median={intervals.median() if not intervals.empty else 'N/A'}, max={intervals.max() if not intervals.empty else 'N/A'}"))
    else:
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "raw_timestamps_available", None, "info", "No timestamp column in this file; source records are case/position temperature summaries"))
    if not sensor_col:
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "sensor_id_available", None, "info", "No sensor identifier column in this file"))
    moisture_cols = [c for c in frame.columns if any(term in str(c).lower() for term in ("moist", "humid"))]
    if moisture_cols:
        missing_moisture = sum(int(frame[c].isna().sum()) for c in moisture_cols)
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"],
                                "missing_moisture_summary_values", missing_moisture, "medium",
                                f"Missing cells across source moisture/humidity summary columns: {moisture_cols}"))
    if not temp_cols:
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "temperature_schema", None, "info", "No temperature columns detected"))
    return output or [check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "temperature_schema", None, "info", "No temperature/timestamp columns detected")]


def _fao_checks(path: Path, row: dict[str, str]) -> list[dict[str, Any]]:
    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    columns = {str(c).strip().lower(): c for c in frame.columns}
    output = []
    measurements = [columns[name] for name in columns if any(term in name for term in ("loss_quantity", "loss_percentage", "waste_quantity", "waste_percentage"))]
    for column in measurements:
        values = pd.to_numeric(frame[column], errors="coerce")
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"],
                                f"negative_measurements:{column}", int((values < 0).sum()), "medium",
                                "Negative aggregate loss/waste measurements are flagged; raw records are not changed"))
    unit_columns = [columns[name] for name in columns if any(term in name for term in ("unit", "uom", "measurement_unit"))]
    if unit_columns:
        missing_units = sum(int(frame[column].isna().sum()) for column in unit_columns)
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"],
                                "missing_measurement_units", missing_units, "medium", f"Unit columns: {unit_columns}"))
    else:
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"],
                                "measurement_unit_column_available", None, "info",
                                "No explicit measurement-unit column; source study metadata and loss_quantity definitions must be consulted"))
    output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"],
                            "aggregation_not_transactional", None, "info",
                            "FAO observations are aggregated study records, not lot-level retail waste transactions"))
    return output


def _foodkeeper_checks(path: Path, row: dict[str, str]) -> list[dict[str, Any]]:
    output = [check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"],
                        "reference_shelf_life_scope", None, "info",
                        "General storage guidance only; not batch expiry dates or guaranteed food-safety thresholds")]
    if path.suffix.lower() != ".xls":
        return output
    product = pd.read_excel(path, sheet_name="Product", engine="xlrd")
    category = pd.read_excel(path, sheet_name="Category", engine="xlrd")
    if "ID" in product.columns:
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"],
                                "missing_foodkeeper_product_id", int(product["ID"].isna().sum()), "high", "Product sheet ID column"))
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"],
                                "duplicate_foodkeeper_product_id", int(product["ID"].duplicated().sum()), "medium", "Product sheet IDs checked at product grain"))
    if "Name" in product.columns:
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"],
                                "missing_foodkeeper_product_name", int(product["Name"].isna().sum()), "high", "Product sheet Name column"))
    if "Category_ID" in product.columns and "ID" in category.columns:
        category_ids = set(category["ID"].dropna().tolist())
        unmatched = int((product["Category_ID"].notna() & ~product["Category_ID"].isin(category_ids)).sum())
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"],
                                "unmatched_foodkeeper_category_id", unmatched, "medium", "Compared Product.Category_ID with Category.ID"))
    duration_cols = [c for c in product.columns if str(c).lower().endswith(("_min", "_max"))]
    negative_durations = 0
    populated_duration_cells = 0
    for column in duration_cols:
        values = pd.to_numeric(product[column], errors="coerce")
        populated_duration_cells += int(values.notna().sum())
        negative_durations += int((values < 0).sum())
    output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"],
                            "negative_storage_durations", negative_durations, "medium",
                            "Checked numeric minimum/maximum duration columns across pantry, refrigerated, frozen, and after-opening guidance"))
    output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"],
                            "storage_duration_coverage", populated_duration_cells, "info",
                            f"Non-empty numeric duration cells across {len(duration_cols)} duration fields; sparse guidance varies by product",
                            "pass"))
    return output


def validate_file(row: dict[str, str]) -> list[dict[str, Any]]:
    path = ROOT / row["local_file_path"]
    if not path.is_file():
        return [check_row(row["dataset_id"], row["dataset_name"], row.get("local_file_path", ""), "file_exists", None, "high", "No local file is recorded for this dataset", "blocked_or_unavailable")]
    output = []
    try:
        if path.suffix.lower() == ".parquet" and row["dataset_id"] == "freshretailnet":
            output.extend(_freshretail_checks(path, row))
        elif row["dataset_id"] in {"grocery_inventory", "kaufland", "m5_forecasting"} and path.suffix.lower() == ".csv":
            output.extend(_inventory_checks(path, row))
        elif row["dataset_id"] == "cold_chain":
            output.extend(_temperature_checks(path, row))
        elif row["dataset_id"] == "fao_food_waste":
            if path.suffix.lower() == ".csv":
                output.extend(_fao_checks(path, row))
            else:
                output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "aggregation_not_transactional", None, "info", "FAO database measures aggregated study observations; not lot-level retail waste records"))
        elif row["dataset_id"] == "foodkeeper":
            output.extend(_foodkeeper_checks(path, row))
    except Exception as exc:
        output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "file_validation", None, "high", f"{type(exc).__name__}: {exc}", "failed"))
    output.append(check_row(row["dataset_id"], row["dataset_name"], row["local_file_path"], "sha256_present", 0 if _sha256(path) else 1, "info", "SHA-256 calculated from local bytes"))
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", help="validate only the given dataset ID")
    args = parser.parse_args()
    DETAILS.mkdir(parents=True, exist_ok=True)
    manifest = _manifest_data()
    rows = [r for r in manifest if not args.dataset or r["dataset_id"] == args.dataset]
    results = [check for row in rows for check in validate_file(row)]
    REPORTS.mkdir(parents=True, exist_ok=True)
    with (REPORTS / "dataset_validation.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for item in results:
        by_dataset.setdefault(item["dataset_id"], []).append(item)
    for dataset_id, items in by_dataset.items():
        (DETAILS / f"{dataset_id}.json").write_text(json.dumps({"dataset_id": dataset_id, "checks": items}, indent=2), encoding="utf-8")
    issue_count = sum(item["result"] in {"issue", "failed", "blocked_or_unavailable"} for item in results)
    print(f"Validation checks: {len(results)}; issues/blocked checks: {issue_count}")
    print(f"Report: {(REPORTS / 'dataset_validation.csv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
