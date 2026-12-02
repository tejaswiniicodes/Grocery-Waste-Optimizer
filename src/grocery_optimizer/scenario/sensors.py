"""Hourly synthetic cold-chain readings with autocorrelation and recovery."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Any

import numpy as np
import pandas as pd


ZONE_ORDER = ["dairy_chiller", "produce_cooler", "bakery_display", "ambient_backroom"]


def generate_sensors(stores: pd.DataFrame, start_date: date, days: int, config: dict[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    settings = config["sensor_assumptions"]
    zone_settings = settings["zones"]
    timezone = config["timezone"]
    start_hour = int(config["operating_hours"]["opening_hour"])
    start_datetime = datetime.combine(start_date, time(0))
    rows = []
    for store_index, store in stores.reset_index(drop=True).iterrows():
        store_id = str(store["store_id"])
        for zone_index, storage_zone in enumerate(ZONE_ORDER, start=1):
            baseline = float(zone_settings[storage_zone]["normal_temp_c"])
            humidity_base = float(zone_settings[storage_zone]["humidity_pct"])
            event_left = 0
            event_delta = 0.0
            recovery_delta = 0.0
            residual = 0.0
            event_kind = "normal"
            sensor_id = f"{store_id}_T{zone_index:02d}"
            for offset in range(days * 24):
                current_date = start_datetime + timedelta(hours=offset)
                hour = current_date.hour
                if event_left <= 0 and recovery_delta < 0.15:
                    if rng.random() < float(settings["extended_excursion_probability_per_hour"]):
                        low, high = settings["extended_excursion_hours"]
                        event_left = int(rng.integers(int(low), int(high) + 1))
                        event_delta = float(rng.uniform(*settings["excursion_delta_temp_c"])) + 1.0
                        event_kind = "extended_excursion"
                    elif rng.random() < float(settings["excursion_start_probability_per_hour"]):
                        low, high = settings["short_excursion_hours"]
                        event_left = int(rng.integers(int(low), int(high) + 1))
                        event_delta = float(rng.uniform(*settings["excursion_delta_temp_c"]))
                        event_kind = "short_excursion"
                if event_left > 0:
                    applied_delta = event_delta
                    event_left -= 1
                    if event_left == 0:
                        recovery_delta = event_delta * 0.7
                elif recovery_delta > 0.15:
                    applied_delta = recovery_delta
                    recovery_delta *= 0.56
                    event_kind = "recovery"
                else:
                    applied_delta = 0.0
                    event_kind = "normal"
                residual = 0.72 * residual + float(rng.normal(0, 0.35))
                daily_cycle = 0.25 * np.sin(2 * np.pi * (hour - start_hour) / 24)
                temp = baseline + (store_index - 1) * 0.15 + daily_cycle + applied_delta + residual
                humidity = float(np.clip(humidity_base + rng.normal(0, 3.0) + (8.0 if event_kind != "normal" else 0.0), 15, 100))
                stamp = pd.Timestamp(datetime.combine(current_date.date(), time(hour)), tz=timezone)
                rows.append({
                    "event_id": f"SE_{store_id}_{zone_index:02d}_{offset:05d}",
                    "event_ts": stamp,
                    "store_id": store_id,
                    "storage_zone": storage_zone,
                    "temp_c": round(float(temp), 2),
                    "sensor_id": sensor_id,
                    "humidity_pct": round(humidity, 2),
                    "event_type": event_kind,
                    "origin": "synthetic",
                })
    return pd.DataFrame(rows)
