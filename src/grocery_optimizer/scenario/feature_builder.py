"""Create lot-level forward labels without copying SKU targets across lots."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pandas as pd


TARGET_COLUMNS = ["demand_target", "spoilage_target", "expired_target", "quarantine_disposal_target"]


def split_lengths(days: int, config: dict[str, Any]) -> dict[str, int]:
    configured = config.get("split_days", {})
    if days == int(config.get("simulation_days", 90)) and sum(int(v) for v in configured.values()) == days:
        return {name: int(configured[name]) for name in ("train", "validation", "test")}
    if days <= 0:
        raise ValueError("Simulation days must be positive.")
    if days == 1:
        return {"train": 1, "validation": 0, "test": 0}
    if days == 2:
        return {"train": 1, "validation": 0, "test": 1}
    train = round(days * 0.70)
    validation = round(days * 0.15)
    test = days - train - validation
    if test <= 0:
        train, validation, test = days - 2, 1, 1
    return {"train": train, "validation": validation, "test": test}


def split_ranges(start: pd.Timestamp, lengths: dict[str, int]) -> list[dict[str, Any]]:
    ranges = []
    cursor = start
    for name in ("train", "validation", "test"):
        count = int(lengths.get(name, 0))
        if count <= 0:
            continue
        end = cursor + pd.Timedelta(days=count)
        ranges.append({"split": name, "start_ts": cursor, "end_ts": end, "days": count})
        cursor = end
    return ranges


def split_for_timestamp(timestamp: pd.Timestamp, ranges: list[dict[str, Any]]) -> dict[str, Any] | None:
    for item in ranges:
        if item["start_ts"] <= timestamp < item["end_ts"]:
            return item
    return None


def build_lot_feature_tables(
    snapshots: list[dict[str, Any]], lot_events: pd.DataFrame, waste_events: pd.DataFrame,
    split_ranges_: list[dict[str, Any]], horizon_hours: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Build inference rows for every snapshot and labels only within its split."""
    sales_by_lot: dict[str, list[tuple[pd.Timestamp, int]]] = {}
    if not lot_events.empty:
        for row in lot_events.loc[lot_events["event_type"] == "SALE"].itertuples(index=False):
            sales_by_lot.setdefault(str(row.lot_id), []).append((row.event_ts, int(row.qty)))
    waste_by_lot: dict[str, list[tuple[pd.Timestamp, int, str, bool]]] = {}
    if not waste_events.empty:
        for row in waste_events.itertuples(index=False):
            waste_by_lot.setdefault(str(row.lot_id), []).append((
                row.event_ts, int(row.waste_qty), str(row.waste_type), bool(row.quarantine_disposal)
            ))

    inference_rows: list[dict[str, Any]] = []
    labeled_rows: list[dict[str, Any]] = []
    excluded = {"split_boundary_or_end": 0, "no_split": 0}
    horizon = pd.Timedelta(hours=horizon_hours)
    for snapshot in snapshots:
        row = dict(snapshot)
        decision_ts = row["decision_ts"]
        split = split_for_timestamp(decision_ts, split_ranges_)
        if split is None:
            excluded["no_split"] += 1
            continue
        row["split"] = split["split"]
        inference_rows.append(dict(row))
        target_end = decision_ts + horizon
        if target_end > split["end_ts"]:
            excluded["split_boundary_or_end"] += 1
            continue
        lot_id = str(row["lot_id"])
        row["demand_target"] = sum(qty for stamp, qty in sales_by_lot.get(lot_id, []) if decision_ts <= stamp < target_end)
        row["spoilage_target"] = sum(
            qty for stamp, qty, kind, is_quarantine_disposal in waste_by_lot.get(lot_id, [])
            if decision_ts <= stamp < target_end
            and kind in {"temperature_related", "other_spoilage"}
            and not is_quarantine_disposal
        )
        row["expired_target"] = sum(
            qty for stamp, qty, kind, _ in waste_by_lot.get(lot_id, [])
            if decision_ts <= stamp < target_end and kind == "expired"
        )
        row["quarantine_disposal_target"] = sum(
            qty for stamp, qty, _, is_quarantine_disposal in waste_by_lot.get(lot_id, [])
            if decision_ts <= stamp < target_end and is_quarantine_disposal
        )
        row["target_window_hours"] = horizon_hours
        labeled_rows.append(row)
    inference = pd.DataFrame(inference_rows)
    labeled = pd.DataFrame(labeled_rows)
    return labeled, inference, excluded

