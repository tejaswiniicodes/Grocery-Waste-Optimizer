from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from grocery_optimizer.unit1.exceptions import DuplicateLotError, InsufficientStockError
from grocery_optimizer.unit1.ledger import BatchLedger, reconcile_lots_and_stores
from grocery_optimizer.unit1.models import InventoryLot, Product


@pytest.fixture
def setup_ledger():
    at = datetime(2026, 1, 1, 8, tzinfo=ZoneInfo("Asia/Kolkata"))
    product = Product("SKU", "Milk", "Dairy", "each", 10, 5, 3, 5, "chiller")
    ledger = BatchLedger()
    ledger.register_product(product)
    early = InventoryLot("L1", "S1", product, at, at + timedelta(days=1))
    later = InventoryLot("L2", "S1", product, at, at + timedelta(days=2))
    ledger.register_lot(early)
    ledger.register_lot(later)
    early.receive(2, at)
    later.receive(4, at)
    return at, product, ledger, early, later


def test_fefo_allocates_earliest_expiry_first(setup_ledger):
    at, _, ledger, early, later = setup_ledger
    allocations = ledger.sell_fefo("S1", "SKU", 3, at + timedelta(hours=1))
    assert allocations == [{"lot_id": "L1", "allocated_qty": 2}, {"lot_id": "L2", "allocated_qty": 1}]
    assert (early.physical_qty, later.physical_qty) == (0, 3)


def test_insufficient_fefo_sale_does_not_partially_mutate(setup_ledger):
    at, _, ledger, early, later = setup_ledger
    with pytest.raises(InsufficientStockError):
        ledger.sell_fefo("S1", "SKU", 7, at + timedelta(hours=1))
    assert (early.physical_qty, later.physical_qty) == (2, 4)


def test_duplicate_lots_are_rejected(setup_ledger):
    at, product, ledger, _, _ = setup_ledger
    with pytest.raises(DuplicateLotError):
        ledger.register_lot(InventoryLot("L1", "S1", product, at, at + timedelta(days=1)))


def test_replay_checks_source_balances_and_conserves_physical_stock(setup_ledger):
    at, product, ledger, _, _ = setup_ledger
    events = pd.DataFrame([
        {"event_id": "e1", "event_ts": at, "event_sequence": 1, "event_type": "RECEIPT", "lot_id": "L1", "store_id": "S1", "sku_id": "SKU", "qty": 2, "stock_before": 0, "stock_after": 2, "saleable_before": 0, "saleable_after": 2, "origin": "fixture"},
        {"event_id": "e2", "event_ts": at + timedelta(hours=1), "event_sequence": 2, "event_type": "SALE", "lot_id": "L1", "store_id": "S1", "sku_id": "SKU", "qty": 1, "stock_before": 2, "stock_after": 1, "saleable_before": 2, "saleable_after": 1, "origin": "fixture"},
        {"event_id": "e3", "event_ts": at + timedelta(hours=2), "event_sequence": 3, "event_type": "SPOILAGE", "lot_id": "L1", "store_id": "S1", "sku_id": "SKU", "qty": 1, "stock_before": 1, "stock_after": 0, "saleable_before": 1, "saleable_after": 0, "origin": "fixture"},
    ])
    # Replay uses a fresh object whose quantity starts at zero.
    replay_ledger = BatchLedger()
    replay_ledger.register_product(product)
    replay_ledger.register_lot(InventoryLot("L1", "S1", product, at, at + timedelta(days=1)))
    audit, snapshots = replay_ledger.replay(events, pd.DataFrame([{"lot_id": "L1", "decision_ts": at + timedelta(hours=1), "store_id": "S1", "sku_id": "SKU"}]))
    assert audit.mismatch_fields.eq("").all()
    assert snapshots.stock_qty.tolist() == [2]  # snapshot at event time precedes that event
    balance = reconcile_lots_and_stores(events, replay_ledger, pd.DataFrame([{"lot_id": "L1", "store_id": "S1", "sku_id": "SKU"}]))
    assert balance.conservation_difference.eq(0).all()
