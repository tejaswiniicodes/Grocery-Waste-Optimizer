from datetime import timedelta

import pytest

from grocery_optimizer.unit1.exceptions import (
    ExpiredProductError, InsufficientStockError, InvalidInventoryError, QuarantinedLotError, SpoilageThresholdError,
)
from grocery_optimizer.unit1.models import InventoryLot, Product


@pytest.fixture
def product():
    return Product("DAI001", "Milk", "Dairy", "500 ml", 32, 22, 3, 5, "dairy_chiller", 1)


@pytest.fixture
def now():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime(2026, 1, 1, 8, tzinfo=ZoneInfo("Asia/Kolkata"))


def test_product_validation_and_immutable(product):
    with pytest.raises(InvalidInventoryError):
        Product("", "Milk", "Dairy", "each", 10, 5, 2, 5, "chiller")
    with pytest.raises((AttributeError, TypeError)):
        product.name = "Changed"


def test_lot_requires_aware_timestamps(product, now):
    with pytest.raises(InvalidInventoryError):
        InventoryLot("L1", "S1", product, now.replace(tzinfo=None), now + timedelta(days=2))


def test_expiry_must_follow_receipt(product, now):
    with pytest.raises(InvalidInventoryError, match="later than received_at"):
        InventoryLot("L1", "S1", product, now, now)


def test_expiry_is_time_dependent_and_sale_is_rejected(product, now):
    lot = InventoryLot("L1", "S1", product, now, now + timedelta(days=1))
    lot.receive(3, now)
    assert lot.remaining_shelf_life(now) == 24
    assert lot.is_saleable(now + timedelta(hours=23))
    with pytest.raises(ExpiredProductError):
        lot.sell(1, now + timedelta(days=1))
    assert lot.physical_qty == 3


def test_negative_or_zero_receipts_are_rejected(product, now):
    lot = InventoryLot("L1", "S1", product, now, now + timedelta(days=1))
    for qty in (0, -1):
        with pytest.raises(InvalidInventoryError):
            lot.receive(qty, now)
    with pytest.raises(InsufficientStockError):
        lot.sell(1, now)


def test_quarantine_blocks_sale_and_disposal_removes_physical_stock(product, now):
    lot = InventoryLot("L1", "S1", product, now, now + timedelta(days=2))
    lot.receive(2, now)
    lot.quarantine(now, 2)
    with pytest.raises(QuarantinedLotError):
        lot.sell(1, now)
    assert (lot.physical_qty, lot.quarantined_qty) == (2, 2)
    lot.remove_waste(2, "DISPOSAL", now + timedelta(hours=6))
    assert (lot.physical_qty, lot.quarantined_qty) == (0, 0)


def test_temperature_threshold_exception_carries_audit_context(product, now):
    lot = InventoryLot("L1", "S1", product, now, now + timedelta(days=2))
    lot.update_temperature(4, now, 20)
    lot.update_temperature(12, now + timedelta(hours=1), 20)
    lot.update_temperature(12, now + timedelta(hours=2), 20)
    with pytest.raises(SpoilageThresholdError) as caught:
        lot.update_temperature(12, now + timedelta(hours=3), 20)
    exc = caught.value
    assert exc.store_id == "S1" and exc.sku_id == "DAI001" and exc.lot_id == "L1"
    assert exc.observed_temp_c == 12 and exc.exposure_degree_hours == 21
    assert exc.threshold_degree_hours == 20 and exc.timestamp == now + timedelta(hours=3)
