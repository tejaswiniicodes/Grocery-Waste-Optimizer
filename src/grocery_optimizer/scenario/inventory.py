"""Lot state and a deterministic, auditable FEFO inventory event ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass
class LotState:
    store_id: str
    sku_id: str
    lot_id: str
    received_at: pd.Timestamp
    expiry_at: pd.Timestamp
    initial_qty: int
    storage_zone: str
    unit_cost_inr: float
    disposal_cost_inr: float
    batch_shelf_life_days: int
    remaining_qty: int
    quarantined_qty: int = 0
    temp_exposure: float = 0.0
    quarantine_at: pd.Timestamp | None = None

    @property
    def saleable_qty(self) -> int:
        return max(0, self.remaining_qty - self.quarantined_qty)


class InventoryLedger:
    """Owns physical quantity, eligibility, FEFO allocation and event ordering."""

    def __init__(self) -> None:
        self.lots: dict[str, LotState] = {}
        self.by_store_sku: dict[tuple[str, str], list[str]] = {}
        self.by_store_zone: dict[tuple[str, str], list[str]] = {}
        self.lot_records: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.waste: list[dict[str, Any]] = []

    def _event(
        self, lot: LotState, event_ts: pd.Timestamp, event_type: str, qty: int,
        physical_before: int, physical_after: int, related_pos_event_id: str | None = None,
        **extra: Any,
    ) -> None:
        sequence = len(self.events) + 1
        saleable_before = int(extra.pop("saleable_before", max(0, physical_before - lot.quarantined_qty)))
        saleable_after = int(extra.pop("saleable_after", max(0, physical_after - lot.quarantined_qty)))
        self.events.append({
            "lot_id": lot.lot_id,
            "store_id": lot.store_id,
            "event_ts": event_ts,
            "event_type": event_type,
            "qty": int(qty),
            "origin": "synthetic",
            "event_id": f"LE{sequence:010d}",
            "sku_id": lot.sku_id,
            "stock_before": int(physical_before),
            "stock_after": int(physical_after),
            "related_pos_event_id": related_pos_event_id,
            "event_sequence": sequence,
            "saleable_before": saleable_before,
            "saleable_after": saleable_after,
            **extra,
        })

    def receive(
        self, store_id: str, sku_id: str, lot_id: str, received_at: pd.Timestamp,
        expiry_at: pd.Timestamp, qty: int, storage_zone: str, unit_cost_inr: float,
        disposal_cost_inr: float, batch_shelf_life_days: int,
    ) -> LotState:
        if qty <= 0:
            raise ValueError("Receipt quantity must be positive.")
        if expiry_at <= received_at:
            raise ValueError("Expiry must be later than receipt.")
        if lot_id in self.lots:
            raise ValueError(f"Duplicate lot_id: {lot_id}")
        lot = LotState(
            store_id=store_id, sku_id=sku_id, lot_id=lot_id, received_at=received_at,
            expiry_at=expiry_at, initial_qty=int(qty), storage_zone=storage_zone,
            unit_cost_inr=float(unit_cost_inr), disposal_cost_inr=float(disposal_cost_inr),
            batch_shelf_life_days=int(batch_shelf_life_days),
            remaining_qty=int(qty),
        )
        self.lots[lot_id] = lot
        self.by_store_sku.setdefault((store_id, sku_id), []).append(lot_id)
        self.by_store_zone.setdefault((store_id, storage_zone), []).append(lot_id)
        self.lot_records.append({
            "store_id": store_id, "sku_id": sku_id, "lot_id": lot_id,
            "received_at": received_at, "expiry_at": expiry_at,
            "initial_qty": int(qty), "storage_zone": storage_zone,
            "unit_cost_inr": float(unit_cost_inr),
            "disposal_cost_inr": float(disposal_cost_inr),
            "batch_shelf_life_days": int(batch_shelf_life_days), "origin": "synthetic",
        })
        self._event(lot, received_at, "RECEIPT", qty, 0, qty)
        return lot

    def eligible_lots(self, store_id: str, sku_id: str, at: pd.Timestamp) -> list[LotState]:
        lots = [
            self.lots[lot_id]
            for lot_id in self.by_store_sku.get((store_id, sku_id), [])
            if self.lots[lot_id].received_at <= at
            and self.lots[lot_id].expiry_at > at
            and self.lots[lot_id].saleable_qty > 0
        ]
        return sorted(lots, key=lambda lot: (lot.expiry_at, lot.received_at, lot.lot_id))

    def saleable_units(self, store_id: str, sku_id: str, at: pd.Timestamp) -> int:
        return sum(lot.saleable_qty for lot in self.eligible_lots(store_id, sku_id, at))

    def physical_units(self, store_id: str, sku_id: str) -> int:
        return sum(self.lots[lot_id].remaining_qty for lot_id in self.by_store_sku.get((store_id, sku_id), []))

    def quarantine(self, lot: LotState, at: pd.Timestamp, reason: str) -> int:
        if lot.remaining_qty <= 0 or lot.quarantined_qty >= lot.remaining_qty:
            return 0
        qty = lot.saleable_qty
        if qty <= 0:
            return 0
        before = lot.remaining_qty
        saleable_before = lot.saleable_qty
        lot.quarantined_qty += qty
        lot.quarantine_at = at
        self._event(
            lot, at, "QUARANTINE", qty, before, before,
            saleable_before=saleable_before, saleable_after=lot.saleable_qty,
            quarantine_reason=reason,
        )
        return qty

    def _remove(self, lot: LotState, at: pd.Timestamp, qty: int, event_type: str, **extra: Any) -> int:
        if qty <= 0:
            return 0
        qty = min(int(qty), lot.remaining_qty)
        before = lot.remaining_qty
        saleable_before = lot.saleable_qty
        if event_type == "DISPOSAL":
            qty = min(qty, lot.quarantined_qty)
            lot.quarantined_qty -= qty
        elif event_type in {"SALE", "SPOILAGE"}:
            qty = min(qty, lot.saleable_qty)
        else:
            if qty >= lot.remaining_qty:
                lot.quarantined_qty = 0
            else:
                lot.quarantined_qty = min(lot.quarantined_qty, lot.remaining_qty - qty)
        lot.remaining_qty -= qty
        self._event(
            lot, at, event_type, qty, before, lot.remaining_qty,
            saleable_before=saleable_before, saleable_after=lot.saleable_qty, **extra,
        )
        return qty

    def expire(self, lot: LotState, at: pd.Timestamp) -> int:
        qty = lot.remaining_qty
        removed = self._remove(lot, at, qty, "EXPIRY")
        if removed:
            self._waste_record(lot, at, "expired", removed, quarantine_disposal=False)
        return removed

    def dispose_quarantined(self, lot: LotState, at: pd.Timestamp) -> int:
        qty = lot.quarantined_qty
        removed = self._remove(lot, at, qty, "DISPOSAL", quarantine_disposal=True)
        if removed:
            self._waste_record(lot, at, "temperature_related", removed, quarantine_disposal=True)
        return removed

    def spoil(self, lot: LotState, at: pd.Timestamp, qty: int, waste_type: str) -> int:
        removed = self._remove(lot, at, qty, "SPOILAGE", waste_type=waste_type)
        if removed:
            self._waste_record(lot, at, waste_type, removed, quarantine_disposal=False)
        return removed

    def sell(self, store_id: str, sku_id: str, at: pd.Timestamp, qty: int, pos_event_id: str) -> list[dict[str, Any]]:
        """Allocate requested units in FEFO order; return lot allocations."""
        if qty <= 0:
            return []
        remaining = int(qty)
        allocations = []
        for lot in self.eligible_lots(store_id, sku_id, at):
            if remaining <= 0:
                break
            take = min(remaining, lot.saleable_qty)
            removed = self._remove(
                lot, at, take, "SALE", related_pos_event_id=pos_event_id,
            )
            if removed:
                allocations.append({
                    "event_id": pos_event_id,
                    "lot_id": lot.lot_id,
                    "store_id": store_id,
                    "sku_id": sku_id,
                    "allocated_qty": removed,
                    "event_ts": at,
                    "origin": "synthetic",
                })
                remaining -= removed
        if remaining:
            raise ValueError(f"Attempted to sell {qty} units with {remaining} units unavailable.")
        return allocations

    def _waste_record(self, lot: LotState, at: pd.Timestamp, waste_type: str, qty: int, quarantine_disposal: bool) -> None:
        self.waste.append({
            "event_id": f"WE{len(self.waste) + 1:010d}",
            "event_ts": at,
            "store_id": lot.store_id,
            "sku_id": lot.sku_id,
            "lot_id": lot.lot_id,
            "waste_type": waste_type,
            "waste_qty": int(qty),
            "temperature_exposure": round(float(lot.temp_exposure), 3),
            "disposal_cost_inr": round(float(qty) * lot.disposal_cost_inr, 2),
            "quarantine_disposal": bool(quarantine_disposal),
            "origin": "synthetic",
        })
