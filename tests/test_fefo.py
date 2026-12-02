from __future__ import annotations

import pandas as pd

from grocery_optimizer.scenario.inventory import InventoryLedger


def test_sales_allocate_to_earliest_eligible_expiry_first():
    ledger = InventoryLedger()
    start = pd.Timestamp("2026-01-01 05:00", tz="Asia/Kolkata")
    ledger.receive("S001", "DAI001", "L_LATE", start, start + pd.Timedelta(days=5), 8, "dairy_chiller", 10, 0.4, 5)
    ledger.receive("S001", "DAI001", "L_EARLY", start + pd.Timedelta(hours=1), start + pd.Timedelta(days=2), 3, "dairy_chiller", 10, 0.4, 2)
    allocations = ledger.sell("S001", "DAI001", start + pd.Timedelta(hours=2), 5, "POS0001")
    assert [(row["lot_id"], row["allocated_qty"]) for row in allocations] == [("L_EARLY", 3), ("L_LATE", 2)]
    assert ledger.lots["L_EARLY"].remaining_qty == 0
    assert ledger.lots["L_LATE"].remaining_qty == 6
