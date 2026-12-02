"""Hourly store visits driven by store size, calendar and weather assumptions."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Any

import numpy as np
import pandas as pd


def _hour_shape(hour: int) -> float:
    morning = np.exp(-0.5 * ((hour - 9.5) / 1.7) ** 2)
    afternoon = 0.30 * np.exp(-0.5 * ((hour - 14.0) / 2.2) ** 2)
    evening = 1.05 * np.exp(-0.5 * ((hour - 18.5) / 2.0) ** 2)
    return float(0.25 + morning + afternoon + evening)


def expected_hourly_footfall(store: dict[str, Any], current_date: date, hour: int,
                             weather_row: dict[str, Any], config: dict[str, Any]) -> float:
    opening = int(config["operating_hours"]["opening_hour"])
    closing = int(config["operating_hours"]["closing_hour"])
    if not opening <= hour < closing:
        return 0.0
    assumptions = config["store_assumptions"]
    calendar = config["demand_assumptions"]
    base = float(assumptions["footfall_per_open_hour"][store["store_size"]])
    weekend = 1.22 if current_date.weekday() >= 5 else 1.0
    holiday = float(calendar["synthetic_holiday_multiplier"]) if current_date.isoformat() in set(calendar.get("synthetic_holiday_dates", [])) else 1.0
    rain = float(np.clip(np.exp(-0.018 * float(weather_row["rain_mm"])), 0.45, 1.0))
    return base * _hour_shape(hour) * weekend * holiday * rain


def generate_footfall(
    stores: pd.DataFrame, weather: pd.DataFrame, start_date: date, days: int,
    config: dict[str, Any], rng: np.random.Generator,
) -> pd.DataFrame:
    zone = config["timezone"]
    hours = config["operating_hours"]
    opening, closing = int(hours["opening_hour"]), int(hours["closing_hour"])
    foot_cfg = config["store_assumptions"]
    demand_cfg = config["demand_assumptions"]
    holidays = set(demand_cfg.get("synthetic_holiday_dates", []))
    weather_map = weather.set_index(["store_id", "date"]).to_dict("index")
    rows = []
    for store in stores.to_dict("records"):
        store_id = str(store["store_id"])
        base_per_hour = float(foot_cfg["footfall_per_open_hour"][store["store_size"]])
        for day_offset in range(days):
            current_date = start_date + timedelta(days=day_offset)
            weather_row = weather_map[(store_id, current_date.isoformat())]
            for hour in range(24):
                local_ts = pd.Timestamp(datetime.combine(current_date, time(hour)), tz=zone)
                count = 0
                if opening <= hour < closing:
                    mean = expected_hourly_footfall(store, current_date, hour, weather_row, config)
                    count = int(rng.poisson(max(mean, 0.1)))
                rows.append({
                    "store_id": store_id,
                    "hour_ts": local_ts,
                    "customer_count": count,
                    "origin": "synthetic",
                })
    return pd.DataFrame(rows)
