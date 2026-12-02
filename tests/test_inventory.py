from __future__ import annotations

import pandas as pd

from grocery_optimizer.scenario.inventory import InventoryLedger


def test_quarantine_preserves_physical_inventory_until_disposal():
    ledger = InventoryLedger()
    received = pd.Timestamp("2026-01-01 05:00", tz="Asia/Kolkata")
    expiry = received + pd.Timedelta(days=4)
    lot = ledger.receive("S001", "DAI001", "L00000001", received, expiry, 10, "dairy_chiller", 20.0, 1.0, 4)
    quarantined = ledger.quarantine(lot, received + pd.Timedelta(hours=2), "test exposure")
    assert quarantined == 10
    assert lot.remaining_qty == 10
    assert lot.saleable_qty == 0
    removed = ledger.dispose_quarantined(lot, received + pd.Timedelta(hours=8))
    assert removed == 10
    assert lot.remaining_qty == 0
    assert sum(row["qty"] for row in ledger.events if row["event_type"] in {"SALE", "SPOILAGE", "EXPIRY", "DISPOSAL"}) == 10
