"""Domain exceptions for the Unit I inventory implementation."""
from __future__ import annotations
from datetime import datetime
from typing import Any


class GroceryUnitError(Exception):
    """Base class for expected data and inventory failures."""


class DataValidationError(GroceryUnitError):
    """A tabular input does not satisfy its declared data contract."""


class InventoryError(GroceryUnitError):
    """Base class for inventory state and movement errors."""


class InvalidInventoryError(InventoryError):
    """A quantity, date, or state transition is invalid."""


class DuplicateLotError(InvalidInventoryError):
    """A lot identifier has already been registered."""


class InsufficientStockError(InventoryError):
    """A sale exceeds the currently saleable quantity."""


class ExpiredProductError(InventoryError):
    """A sale or use was attempted at or after the lot expiry timestamp."""


class QuarantinedLotError(InventoryError):
    """A sale was attempted against quarantined inventory."""


class InvalidTemperatureError(InventoryError):
    """A temperature reading or exposure interval is invalid."""


class SpoilageThresholdError(InvalidTemperatureError):
    """A lot crossed the configured exposure threshold, with audit context."""

    def __init__(self, *, store_id: str, sku_id: str, lot_id: str,
                 observed_temp_c: float, exposure_degree_hours: float,
                 threshold_degree_hours: float, timestamp: datetime, reason: str) -> None:
        self.store_id, self.sku_id, self.lot_id = store_id, sku_id, lot_id
        self.observed_temp_c = float(observed_temp_c)
        self.exposure_degree_hours = float(exposure_degree_hours)
        self.threshold_degree_hours = float(threshold_degree_hours)
        self.timestamp, self.reason = timestamp, reason
        super().__init__(
            f"Lot {lot_id} ({store_id}/{sku_id}) reached {exposure_degree_hours:.3f} degree-hours "
            f"at {timestamp}; threshold={threshold_degree_hours:.3f}, "
            f"temperature={observed_temp_c:.2f} C: {reason}"
        )

    def to_record(self, *, origin: str = "observed_replay") -> dict[str, Any]:
        return {
            "event_type": "SPOILAGE_THRESHOLD_BREACH", "store_id": self.store_id,
            "sku_id": self.sku_id, "lot_id": self.lot_id,
            "timestamp": self.timestamp.isoformat(), "observed_temp_c": self.observed_temp_c,
            "exposure_degree_hours": self.exposure_degree_hours,
            "threshold_degree_hours": self.threshold_degree_hours,
            "reason": self.reason, "origin": origin,
        }
