"""Correlated daily weather for a fictional city; never observed weather."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd


def generate_weather(stores: pd.DataFrame, start_date: date, days: int, config: dict[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    assumptions = config["weather_assumptions"]
    rain_probability = float(assumptions["rain_probability_per_day"])
    mean_temp = float(assumptions["annual_mean_temp_c"])
    amplitude = float(assumptions["annual_temp_amplitude_c"])
    shared_anomaly = 0.0
    store_anomalies = {store_id: 0.0 for store_id in stores["store_id"]}
    rows = []
    for day_offset in range(days):
        current_date = start_date + timedelta(days=day_offset)
        seasonal = mean_temp + amplitude * np.sin(2 * np.pi * (current_date.timetuple().tm_yday - 105) / 365.25)
        shared_anomaly = 0.82 * shared_anomaly + rng.normal(0.0, 1.15)
        day_rain_chance = min(0.8, rain_probability * (1.0 + max(0.0, seasonal - mean_temp) / 12.0))
        shared_rain = rng.gamma(1.5, 4.0) if rng.random() < day_rain_chance else 0.0
        shared_humidity = float(np.clip(56 + shared_rain * 1.8 + rng.normal(0, 5), 25, 98))
        for index, store in stores.reset_index(drop=True).iterrows():
            store_id = str(store["store_id"])
            store_anomalies[store_id] = 0.72 * store_anomalies[store_id] + rng.normal(0.0, 0.55)
            temperature = float(np.clip(seasonal + shared_anomaly + store_anomalies[store_id] + (index - 1) * 0.15, 12, 42))
            local_rain = max(0.0, shared_rain + rng.normal(0.0, 0.8)) if shared_rain else 0.0
            humidity = float(np.clip(shared_humidity + rng.normal(0.0, 2.3), 0, 100))
            rows.append({
                "store_id": store_id,
                "date": current_date.isoformat(),
                "ambient_temp_c": round(temperature, 2),
                "rain_mm": round(local_rain, 2),
                "humidity": round(humidity, 2),
                "origin": "synthetic",
            })
    return pd.DataFrame(rows)
