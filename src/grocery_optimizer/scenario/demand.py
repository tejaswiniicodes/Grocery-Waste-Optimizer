"""Documented stochastic count demand with transparent synthetic effects."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np


def normalized_profile(calibration: dict[str, Any], opening_hour: int, closing_hour: int) -> dict[int, float]:
    profile = calibration.get("hourly_profile", {})
    values = {hour: max(0.0, float(profile.get(hour, profile.get(str(hour), 0.0)))) for hour in range(opening_hour, closing_hour)}
    total = sum(values.values())
    if total <= 0:
        values = {hour: 1.0 for hour in range(opening_hour, closing_hour)}
        total = float(len(values))
    return {hour: value / total for hour, value in values.items()}


def expected_demand(
    product: dict[str, Any], store: dict[str, Any], hour: int, current_date: date,
    footfall: int, expected_footfall: float, ambient_temp_c: float, rain_mm: float,
    markdown_fraction: float, profile: dict[int, float], config: dict[str, Any],
) -> tuple[float, dict[str, float]]:
    assumptions = config["demand_assumptions"]
    price_ratio = max(0.01, 1.0 - markdown_fraction)
    price_response = price_ratio ** (-float(product["price_elasticity"]))
    raw_footfall_ratio = max(0.05, footfall / max(expected_footfall, 1.0))
    footfall_effect = float(np.clip(
        raw_footfall_ratio ** float(assumptions["footfall_elasticity"]),
        *[float(value) for value in assumptions["footfall_effect_bounds"]],
    ))
    weekend_effect = float(assumptions["weekend_multiplier"]) if current_date.weekday() >= 5 else 1.0
    holiday_effect = float(assumptions["synthetic_holiday_multiplier"]) if current_date.isoformat() in set(assumptions.get("synthetic_holiday_dates", [])) else 1.0
    amplitude = float(assumptions["annual_seasonality_amplitude"])
    seasonal_effect = 1.0 + amplitude * np.sin(2 * np.pi * (current_date.timetuple().tm_yday - 90) / 365.25)
    temperature_effect = float(np.clip(
        1.0 + float(assumptions["temperature_sensitivity_per_c"]) * (ambient_temp_c - 27.0), 0.75, 1.25
    ))
    rain_effect = float(np.clip(np.exp(-float(assumptions["rain_sensitivity_per_mm"]) * rain_mm), 0.55, 1.0))
    store_effect = float(store["demand_multiplier"])
    base_hour = float(product["base_daily_demand"]) * store_effect * profile.get(hour, 0.0)
    expected = max(0.0, base_hour * weekend_effect * holiday_effect * seasonal_effect * footfall_effect * temperature_effect * rain_effect * price_response)
    return expected, {
        "base_hour_demand": base_hour,
        "footfall_effect": footfall_effect,
        "weather_effect": temperature_effect * rain_effect,
        "calendar_effect": weekend_effect * holiday_effect * seasonal_effect,
        "price_response": price_response,
    }
