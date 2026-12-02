"""Batch inventory ledger, replay, FEFO, and physical conservation checks."""
from __future__ import annotations
from datetime import datetime
from typing import Any
import pandas as pd
from .exceptions import DuplicateLotError, ExpiredProductError, GroceryUnitError, InsufficientStockError, InvalidInventoryError
from .models import InventoryLot, Product


class BatchLedger:
    """Own Product and InventoryLot instances and apply inventory movements."""
    def __init__(self) -> None:
        self.products: dict[str, Product] = {}; self.lots: dict[str, InventoryLot] = {}; self.event_log: list[dict[str, Any]] = []
    def register_product(self, product: Product) -> None:
        if product.sku_id in self.products: raise InvalidInventoryError(f"duplicate product SKU: {product.sku_id}")
        self.products[product.sku_id] = product
    def register_lot(self, lot: InventoryLot) -> None:
        if lot.lot_id in self.lots: raise DuplicateLotError(f"duplicate lot ID: {lot.lot_id}")
        self.products.setdefault(lot.product.sku_id, lot.product); self.lots[lot.lot_id] = lot
    def get_lot(self, lot_id: str) -> InventoryLot:
        if lot_id not in self.lots: raise InvalidInventoryError(f"unknown lot ID: {lot_id}")
        return self.lots[lot_id]
    def receive(self, lot_id: str, qty: int, at: datetime) -> None: self.get_lot(lot_id).receive(qty, at)

    def sell_fefo(self, store_id: str, sku_id: str, qty: int, at: datetime) -> list[dict[str, Any]]:
        if isinstance(qty, bool) or int(qty) != qty or qty <= 0: raise InvalidInventoryError("sale qty must be a positive integer")
        candidates = [lot for lot in self.lots.values() if lot.store_id == store_id and lot.product.sku_id == sku_id
                      and lot.available_qty > 0 and not lot.is_expired(at)]
        candidates.sort(key=lambda lot: (lot.expiry_at, lot.received_at, lot.lot_id))
        available = sum(lot.available_qty for lot in candidates)
        if available < qty:
            expired_qty = sum(lot.available_qty for lot in self.lots.values()
                              if lot.store_id == store_id and lot.product.sku_id == sku_id and lot.is_expired(at))
            if available == 0 and expired_qty: raise ExpiredProductError(f"no unexpired saleable {sku_id} at {store_id}")
            raise InsufficientStockError(f"{store_id}/{sku_id} has {available} saleable units; requested {qty}")
        remaining, allocations = int(qty), []
        for lot in candidates:
            take = min(remaining, lot.available_qty)
            if take:
                lot.sell(take, at); allocations.append({"lot_id": lot.lot_id, "allocated_qty": take}); remaining -= take
            if not remaining: break
        return allocations

    def apply_event(self, event: dict[str, Any]) -> None:
        kind, at, lot = str(event["event_type"]).upper(), event["event_ts"], self.get_lot(str(event["lot_id"]))
        qty = int(event["qty"])
        if kind == "RECEIPT": lot.receive(qty, at)
        elif kind == "SALE": lot.sell(qty, at)
        elif kind in {"SPOILAGE", "EXPIRY", "DISPOSAL"}: lot.remove_waste(qty, kind, at)
        elif kind == "QUARANTINE": lot.quarantine(at, qty)
        else: raise InvalidInventoryError(f"unsupported lot event type {kind!r}")

    def replay(self, events: pd.DataFrame, snapshot_requests: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Replay in (event_ts,event_sequence) order; snapshots at t precede events at t."""
        ordered = events.sort_values(["event_ts", "event_sequence"], kind="stable")
        timeline: list[tuple[pd.Timestamp, int, int, str, dict[str, Any]]] = [
            (pd.Timestamp(r["event_ts"]), 1, int(r["event_sequence"]), "event", r) for r in ordered.to_dict("records")
        ]
        if snapshot_requests is not None:
            timeline.extend((pd.Timestamp(r["decision_ts"]), 0, i, "snapshot", r)
                            for i, r in enumerate(snapshot_requests.to_dict("records")))
        timeline.sort(key=lambda item: (item[0], item[1], item[2]))
        event_audit, snapshots = [], []
        for timestamp, _, _, action, row in timeline:
            if action == "snapshot":
                snapshots.append(self.get_lot(str(row["lot_id"])).snapshot(timestamp)); continue
            lot = self.get_lot(str(row["lot_id"]))
            physical_before, saleable_before, error = lot.physical_qty, lot.available_qty, None
            try: self.apply_event(row)
            except GroceryUnitError as exc: error = f"{type(exc).__name__}: {exc}"
            checks = {}
            for name, observed, calculated in (
                ("stock_before", row.get("stock_before"), physical_before),
                ("stock_after", row.get("stock_after"), lot.physical_qty),
                ("saleable_before", row.get("saleable_before"), saleable_before),
                ("saleable_after", row.get("saleable_after"), lot.available_qty),
            ):
                checks[name] = None if pd.isna(observed) else int(observed) == calculated
            mismatches = [name for name, ok in checks.items() if ok is False]
            event_audit.append({
                "event_id": row.get("event_id"), "event_ts": timestamp, "event_sequence": row.get("event_sequence"),
                "event_type": row.get("event_type"), "lot_id": row.get("lot_id"), "store_id": row.get("store_id"),
                "sku_id": row.get("sku_id"), "qty": row.get("qty"),
                "calculated_stock_before": physical_before, "calculated_stock_after": lot.physical_qty,
                "calculated_saleable_before": saleable_before, "calculated_saleable_after": lot.available_qty,
                "stock_before_ok": checks["stock_before"], "stock_after_ok": checks["stock_after"],
                "saleable_before_ok": checks["saleable_before"], "saleable_after_ok": checks["saleable_after"],
                "mismatch_fields": ";".join(mismatches), "rejected_reason": error,
                "origin": row.get("origin", "synthetic"),
            })
        return pd.DataFrame(event_audit), pd.DataFrame(snapshots)


def reconcile_lots_and_stores(events: pd.DataFrame, ledger: BatchLedger, lot_master: pd.DataFrame) -> pd.DataFrame:
    movement = events.pivot_table(index="lot_id", columns="event_type", values="qty", aggfunc="sum", fill_value=0).reset_index()
    for name in ("RECEIPT", "SALE", "SPOILAGE", "EXPIRY", "DISPOSAL"):
        if name not in movement: movement[name] = 0
    closing = pd.DataFrame([{"lot_id": x.lot_id, "closing_qty": x.physical_qty,
                             "closing_quarantined_qty": x.quarantined_qty} for x in ledger.lots.values()])
    lots = (lot_master[["lot_id", "store_id", "sku_id"]].merge(movement, on="lot_id", how="left", validate="one_to_one")
            .merge(closing, on="lot_id", how="left", validate="one_to_one")
            .fillna({c: 0 for c in ("RECEIPT", "SALE", "SPOILAGE", "EXPIRY", "DISPOSAL")})
            .assign(opening_qty=0, conservation_difference=lambda d: d.opening_qty + d.RECEIPT - d.SALE - d.SPOILAGE - d.EXPIRY - d.DISPOSAL - d.closing_qty))
    store = (lots.groupby("store_id", as_index=False).agg(
        opening_qty=("opening_qty", "sum"), receipts=("RECEIPT", "sum"), sales=("SALE", "sum"),
        spoilage=("SPOILAGE", "sum"), expiry=("EXPIRY", "sum"), disposal=("DISPOSAL", "sum"),
        closing_qty=("closing_qty", "sum"), closing_quarantined_qty=("closing_quarantined_qty", "sum"),
        conservation_difference=("conservation_difference", "sum")).assign(grain="store"))
    lots = lots.rename(columns={"RECEIPT": "receipts", "SALE": "sales", "SPOILAGE": "spoilage", "EXPIRY": "expiry", "DISPOSAL": "disposal"}).assign(grain="lot")
    store["lot_id"], store["sku_id"] = "", ""
    cols = ["grain", "store_id", "sku_id", "lot_id", "opening_qty", "receipts", "sales", "spoilage", "expiry", "disposal", "closing_qty", "closing_quarantined_qty", "conservation_difference"]
    return pd.concat([lots[cols], store[cols]], ignore_index=True)
