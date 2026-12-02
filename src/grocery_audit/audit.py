"""Reusable checks for grocery inventory, sales and synthetic source tables.

These helpers report data consistency; they do not certify food safety.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd


def validate_inventory_conservation(events: pd.DataFrame, ledger: Any, lot_master: pd.DataFrame) -> pd.DataFrame:
    """Reuse the tested Unit I ledger reconciliation and add an explicit pass flag."""
    from grocery_optimizer.unit1.ledger import reconcile_lots_and_stores

    result = reconcile_lots_and_stores(events, ledger, lot_master)
    result["conservation_ok"] = result["conservation_difference"].eq(0)
    return result


def detect_invalid_quantities(frame: pd.DataFrame, quantity_columns: Sequence[str]) -> pd.DataFrame:
    """Return rows with missing, non-finite, non-integer, zero, or negative quantities."""
    missing_columns = set(quantity_columns) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Quantity columns not found: {sorted(missing_columns)}")
    invalid = pd.Series(False, index=frame.index)
    for column in quantity_columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        invalid |= values.isna() | ~values.map(lambda x: bool(pd.notna(x) and abs(float(x)) < float("inf"))) | values.le(0) | values.mod(1).ne(0)
    return frame.loc[invalid].copy()


def reconcile_sales(
    pos: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    keys: Sequence[str] = ("store_id", "sku_id"),
    quantity_column: str = "qty_sold",
) -> pd.DataFrame:
    """Compare POS totals with an independent table at matching keys."""
    keys = list(keys)
    if set(keys + [quantity_column]) - set(pos.columns):
        raise ValueError("POS rows are missing reconciliation columns")
    expected_quantity = "expected_quantity"
    if expected_quantity not in expected and quantity_column in expected:
        expected = expected.rename(columns={quantity_column: expected_quantity})
    if set(keys + [expected_quantity]) - set(expected.columns):
        raise ValueError(f"Expected totals must contain {keys + [expected_quantity]}")
    actual = pos.groupby(keys, as_index=False, dropna=False)[quantity_column].sum().rename(columns={quantity_column: "actual_quantity"})
    reference = expected[keys + [expected_quantity]].copy()
    if actual.duplicated(keys).any() or reference.duplicated(keys).any():
        raise ValueError("Sales reconciliation requires unique aggregate keys")
    result = actual.merge(reference, on=keys, how="outer", validate="one_to_one", indicator=True)
    result[["actual_quantity", expected_quantity]] = result[["actual_quantity", expected_quantity]].fillna(0)
    result["quantity_difference"] = result["actual_quantity"] - result[expected_quantity]
    result["reconciled"] = result["quantity_difference"].eq(0) & result["_merge"].eq("both")
    return result.drop(columns="_merge")


def audit_expiry_and_quarantine(lots: pd.DataFrame, waste_events: pd.DataFrame) -> dict[str, Any]:
    """Check lot date order, event references, expiry timing and quarantine flags."""
    required_lots = {"lot_id", "received_at", "expiry_at"}
    required_events = {"lot_id", "event_ts", "waste_type", "waste_qty", "quarantine_disposal"}
    if required_lots - set(lots.columns) or required_events - set(waste_events.columns):
        raise ValueError("Lot or waste table is missing columns required for expiry/quarantine audit")
    lot_view = lots[["lot_id", "received_at", "expiry_at"]].copy()
    lot_view["received_at"] = pd.to_datetime(lot_view.received_at, utc=True, errors="coerce")
    lot_view["expiry_at"] = pd.to_datetime(lot_view.expiry_at, utc=True, errors="coerce")
    invalid_lot_window = lot_view.received_at.isna() | lot_view.expiry_at.isna() | lot_view.expiry_at.le(lot_view.received_at)
    expiry_lookup = lot_view.set_index("lot_id").expiry_at.to_dict()
    events = waste_events.copy()
    events["event_ts_parsed"] = pd.to_datetime(events.event_ts, utc=True, errors="coerce")
    events["expiry_at_parsed"] = events.lot_id.map(expiry_lookup)
    orphan = ~events.lot_id.isin(set(lot_view.lot_id))
    expiry_event = events.waste_type.astype(str).str.lower().eq("expired")
    expiry_before = expiry_event & events.event_ts_parsed.notna() & events.expiry_at_parsed.notna() & events.event_ts_parsed.lt(events.expiry_at_parsed)
    invalid_quantities = detect_invalid_quantities(events, ["waste_qty"])
    flagged = events.quarantine_disposal.fillna(False).astype(bool)
    summary = {
        "lot_rows": int(len(lots)), "waste_event_rows": int(len(events)),
        "invalid_lot_lifecycle_rows": int(invalid_lot_window.sum()),
        "duplicate_lot_ids": int(lot_view.lot_id.duplicated(keep=False).sum()),
        "orphan_waste_events": int(orphan.sum()),
        "expiry_events": int(expiry_event.sum()), "expiry_before_expiry_at": int(expiry_before.sum()),
        "invalid_waste_quantity_rows": int(len(invalid_quantities)),
        "quarantine_disposal_events": int(flagged.sum()),
        "quarantine_disposal_units": int(events.loc[flagged, "waste_qty"].sum()),
        "probabilistic_spoilage_is_separate_from_expiry_and_quarantine": True,
    }
    summary["audit_passed"] = all(summary[key] == 0 for key in (
        "invalid_lot_lifecycle_rows", "duplicate_lot_ids", "orphan_waste_events",
        "expiry_before_expiry_at", "invalid_waste_quantity_rows",
    ))
    return summary


def run_data_integrity_checks(tables: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """Summarize required columns, null keys, duplicate IDs and source provenance."""
    specifications = {
        "pos": ("event_id", ("event_id", "event_ts", "store_id", "sku_id", "qty_sold")),
        "sensors": ("event_id", ("event_id", "event_ts", "store_id", "storage_zone", "temp_c")),
        "products": ("sku_id", ("sku_id", "category", "storage_zone", "temp_limit_c")),
        "lots": ("lot_id", ("lot_id", "store_id", "sku_id", "received_at", "expiry_at", "initial_qty")),
        "waste_events": ("event_id", ("event_id", "lot_id", "event_ts", "waste_qty")),
    }
    results: dict[str, Any] = {}
    failures: list[str] = []
    for name, (identifier, required) in specifications.items():
        if name not in tables:
            failures.append(f"{name}:table_missing")
            continue
        frame = tables[name]
        missing_columns = sorted(set(required) - set(frame.columns))
        null_rows = int(frame[list(set(required) - {identifier})].isna().any(axis=1).sum()) if not missing_columns else None
        duplicate_rows = int(frame[identifier].duplicated(keep=False).sum()) if identifier in frame else None
        origin_ok = bool("origin" not in frame or frame.origin.dropna().astype(str).eq("synthetic").all())
        results[name] = {
            "rows": int(len(frame)), "required_columns_missing": missing_columns,
            "null_required_rows": null_rows, "duplicate_identifier_rows": duplicate_rows,
            "synthetic_origin_only": origin_ok,
        }
        if missing_columns or (null_rows or 0) or (duplicate_rows or 0) or not origin_ok:
            failures.append(name)
    return {"tables": results, "failures": failures, "all_passed": not failures}


__all__ = [
    "audit_expiry_and_quarantine", "detect_invalid_quantities", "reconcile_sales",
    "run_data_integrity_checks", "validate_inventory_conservation",
]
