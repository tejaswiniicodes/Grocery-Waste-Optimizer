"""Inventory domain models used by Unit I replay and controlled examples."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
import math
from typing import Any
from .exceptions import (ExpiredProductError, InsufficientStockError, InvalidInventoryError,
                         InvalidTemperatureError, QuarantinedLotError, SpoilageThresholdError)


def _as_aware_datetime(value: datetime | str, field_name: str) -> datetime:
    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(parsed, datetime) or parsed.tzinfo is None or parsed.utcoffset() is None:
        raise InvalidInventoryError(f"{field_name} must be a timezone-aware datetime")
    return parsed


def _positive_integer(value: int, field_name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or int(value) != value or value < (0 if allow_zero else 1):
        raise InvalidInventoryError(f"{field_name} must be a {'non-negative' if allow_zero else 'positive'} integer")
    return int(value)


@dataclass(frozen=True, slots=True)
class Product:
    """Product master attributes; each InventoryLot composes a Product."""
    sku_id: str
    name: str
    category: str
    unit: str
    list_price_inr: float
    unit_cost_inr: float
    shelf_life_days: int
    temp_limit_c: float
    storage_zone: str
    disposal_cost_inr: float = 0.0

    def __post_init__(self) -> None:
        for name in ("sku_id", "name", "category", "unit", "storage_zone"):
            if not str(getattr(self, name)).strip():
                raise InvalidInventoryError(f"Product.{name} cannot be empty")
        for name in ("list_price_inr", "unit_cost_inr", "temp_limit_c", "disposal_cost_inr"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or (name != "temp_limit_c" and value < 0):
                raise InvalidInventoryError(f"Product.{name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        if _positive_integer(self.shelf_life_days, "shelf_life_days") != self.shelf_life_days:
            raise InvalidInventoryError("shelf_life_days must be a positive integer")


@dataclass(slots=True)
class InventoryLot:
    """A timezone-aware lot with private physical and quarantined quantities."""
    lot_id: str
    store_id: str
    product: Product
    received_at: datetime
    expiry_at: datetime
    _physical_qty: int = field(default=0, repr=False)
    _quarantined_qty: int = field(default=0, repr=False)
    _temp_exposure_degree_hours: float = field(default=0.0, repr=False)
    _last_temp_at: datetime | None = field(default=None, repr=False)
    _last_temp_c: float | None = field(default=None, repr=False)
    _threshold_crossed: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        if not self.lot_id or not self.store_id:
            raise InvalidInventoryError("lot_id and store_id are required")
        self.received_at = _as_aware_datetime(self.received_at, "received_at")
        self.expiry_at = _as_aware_datetime(self.expiry_at, "expiry_at")
        if self.expiry_at <= self.received_at:
            raise InvalidInventoryError("expiry_at must be later than received_at")
        self._physical_qty = _positive_integer(self._physical_qty, "physical_qty", allow_zero=True)
        self._quarantined_qty = _positive_integer(self._quarantined_qty, "quarantined_qty", allow_zero=True)
        if self._quarantined_qty > self._physical_qty:
            raise InvalidInventoryError("quarantined_qty cannot exceed physical_qty")

    @property
    def physical_qty(self) -> int: return self._physical_qty
    @property
    def quarantined_qty(self) -> int: return self._quarantined_qty
    @property
    def available_qty(self) -> int: return self._physical_qty - self._quarantined_qty
    @property
    def temp_exposure_degree_hours(self) -> float: return self._temp_exposure_degree_hours
    @property
    def threshold_crossed(self) -> bool: return self._threshold_crossed

    def is_expired(self, at: datetime | str) -> bool:
        return _as_aware_datetime(at, "at") >= self.expiry_at

    def is_saleable(self, at: datetime | str) -> bool:
        return self.available_qty > 0 and not self.is_expired(at)

    def remaining_shelf_life(self, at: datetime | str) -> float:
        return (self.expiry_at - _as_aware_datetime(at, "at")).total_seconds() / 3600.0

    def receive(self, qty: int, at: datetime | str) -> None:
        moment, quantity = _as_aware_datetime(at, "at"), _positive_integer(qty, "receipt qty")
        if moment < self.received_at: raise InvalidInventoryError("receipt cannot precede received_at")
        if moment >= self.expiry_at: raise ExpiredProductError(f"cannot receive expired lot {self.lot_id}")
        self._physical_qty += quantity

    def sell(self, qty: int, at: datetime | str) -> None:
        moment, quantity = _as_aware_datetime(at, "at"), _positive_integer(qty, "sale qty")
        if moment < self.received_at: raise InvalidInventoryError("sale cannot precede receipt")
        if moment >= self.expiry_at: raise ExpiredProductError(f"lot {self.lot_id} expired at {self.expiry_at}")
        if self._quarantined_qty and self.available_qty == 0:
            raise QuarantinedLotError(f"lot {self.lot_id} has {self._quarantined_qty} quarantined units")
        if quantity > self.available_qty:
            raise InsufficientStockError(f"lot {self.lot_id} has {self.available_qty} saleable units; requested {quantity}")
        self._physical_qty -= quantity

    def quarantine(self, at: datetime | str, qty: int | None = None) -> int:
        _as_aware_datetime(at, "at")
        quantity = self.available_qty if qty is None else _positive_integer(qty, "quarantine qty")
        if quantity > self.available_qty:
            raise InsufficientStockError(f"lot {self.lot_id} has {self.available_qty} available units to quarantine")
        self._quarantined_qty += quantity
        return quantity

    def remove_waste(self, qty: int, kind: str, at: datetime | str) -> None:
        moment, quantity, kind = _as_aware_datetime(at, "at"), _positive_integer(qty, "waste qty"), kind.upper()
        if kind == "DISPOSAL":
            if quantity > self._quarantined_qty:
                raise InsufficientStockError(f"lot {self.lot_id} has insufficient quarantined stock to dispose")
            self._quarantined_qty -= quantity
        elif kind in {"SPOILAGE", "EXPIRY"}:
            if quantity > self.available_qty:
                raise InsufficientStockError(f"lot {self.lot_id} has insufficient saleable stock for {kind}")
            if kind == "EXPIRY" and moment < self.expiry_at:
                raise InvalidInventoryError(f"expiry removal for {self.lot_id} precedes expiry_at")
        else:
            raise InvalidInventoryError(f"unsupported waste movement: {kind}")
        self._physical_qty -= quantity

    def update_temperature(self, temperature_c: float, at: datetime | str, threshold_degree_hours: float) -> float:
        """Count one degree-hour interval per hourly sensor reading (scenario convention)."""
        moment, temp, threshold = _as_aware_datetime(at, "at"), float(temperature_c), float(threshold_degree_hours)
        if not math.isfinite(temp) or not math.isfinite(threshold) or threshold <= 0:
            raise InvalidTemperatureError("temperature and positive exposure threshold must be finite")
        if self._last_temp_at is not None and moment < self._last_temp_at:
            raise InvalidTemperatureError("temperature readings must be chronological")
        if self._last_temp_at is not None and moment == self._last_temp_at:
            hours = 0.0
        else:
            # The Phase 2 sensor stream is hourly and adds the current reading's
            # excess at each timestamp, including the first reading after receipt.
            hours = 1.0
        self._temp_exposure_degree_hours += max(0.0, temp - self.product.temp_limit_c) * hours
        self._last_temp_at, self._last_temp_c = moment, temp
        if self._temp_exposure_degree_hours >= threshold and not self._threshold_crossed:
            self._threshold_crossed = True
            raise SpoilageThresholdError(
                store_id=self.store_id, sku_id=self.product.sku_id, lot_id=self.lot_id,
                observed_temp_c=temp, exposure_degree_hours=self._temp_exposure_degree_hours,
                threshold_degree_hours=threshold, timestamp=moment,
                reason=f"temperature exceeded product limit {self.product.temp_limit_c:.2f} C; exposure threshold crossed",
            )
        return self._temp_exposure_degree_hours

    def snapshot(self, at: datetime | str) -> dict[str, Any]:
        moment = _as_aware_datetime(at, "at")
        return {
            "store_id": self.store_id, "sku_id": self.product.sku_id, "lot_id": self.lot_id,
            "decision_ts": moment, "stock_qty": self.available_qty,
            "quarantined_qty": self.quarantined_qty, "physical_qty": self.physical_qty,
            "remaining_hours": self.remaining_shelf_life(moment), "expired_flag": self.is_expired(moment),
            "temp_exposure_degree_hours": self.temp_exposure_degree_hours, "origin": "synthetic",
        }
