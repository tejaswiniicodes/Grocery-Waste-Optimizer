"""Run the daily replenishment, hourly demand, FEFO sale and waste simulation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from grocery_optimizer.scenario.calibration import build_calibration
from grocery_optimizer.scenario.catalog import build_catalog
from grocery_optimizer.scenario.demand import expected_demand, normalized_profile
from grocery_optimizer.scenario.feature_builder import build_lot_feature_tables, split_lengths, split_ranges
from grocery_optimizer.scenario.footfall import expected_hourly_footfall, generate_footfall
from grocery_optimizer.scenario.inventory import InventoryLedger, LotState
from grocery_optimizer.scenario.sensors import ZONE_ORDER, generate_sensors
from grocery_optimizer.scenario.weather import generate_weather


@dataclass
class SimulationResult:
    tables: dict[str, pd.DataFrame]
    sensor_events: pd.DataFrame
    calibration: dict[str, Any]
    config: dict[str, Any]
    split_report: dict[str, Any]
    final_inventory: dict[str, int]


def _markdown(
    lots: list[LotState], at: pd.Timestamp, allowed: list[float], assumptions: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[float, str, float | None]:
    eligible = [lot for lot in lots if lot.received_at <= at < lot.expiry_at and lot.saleable_qty > 0]
    if not eligible:
        return 0.0, "no_eligible_stock_full_price", None
    remaining_hours = min((lot.expiry_at - at).total_seconds() / 3600 for lot in eligible)
    randomized = rng.random() < float(assumptions["randomized_eligible_probability"])
    available = sorted(set(float(value) for value in assumptions.get("eligible_markdowns", [])) & set(float(value) for value in allowed))
    if remaining_hours > 72:
        if randomized and available:
            return float(rng.choice(available[:2])), "limited_randomized_eligible", remaining_hours
        return 0.0, "full_price", remaining_hours
    if remaining_hours > 48:
        values = [value for value in [0.0, 0.10, 0.20] if value in allowed]
        return float(rng.choice(values)), "expiry_band_48_72h", remaining_hours
    if remaining_hours > 24:
        values = [value for value in [0.10, 0.20, 0.25] if value in allowed]
        return float(rng.choice(values)), "expiry_band_24_48h", remaining_hours
    values = [value for value in [0.25, 0.30, 0.40, 0.50] if value in allowed]
    return float(rng.choice(values)), "expiry_band_under_24h", remaining_hours


def _rolling_sum(values: list[int], lookback: int) -> int:
    return int(sum(values[-lookback:])) if values else 0


def simulate_scenario(
    config: dict[str, Any], project_root: Path, days: int | None = None,
    seed: int | None = None, calibration: dict[str, Any] | None = None,
) -> SimulationResult:
    """Generate deterministic synthetic source tables and a chronological simulation."""
    days = int(days if days is not None else config["simulation_days"])
    seed = int(seed if seed is not None else config["random_seed"])
    if days < 1:
        raise ValueError("days must be at least one")
    rng = np.random.default_rng(seed)
    effective_config = dict(config)
    effective_config["random_seed"] = seed
    effective_config["simulation_days"] = days
    date_start = date.fromisoformat(str(config["simulation_start_date"]))
    timezone = str(config["timezone"])
    opening = int(config["operating_hours"]["opening_hour"])
    closing = int(config["operating_hours"]["closing_hour"])
    if not 0 <= opening < closing <= 24:
        raise ValueError("Operating hours must satisfy 0 <= opening < closing <= 24.")
    if int(config.get("sensor_interval_minutes", 60)) != 60 or int(config.get("footfall_interval_minutes", 60)) != 60:
        raise ValueError("Phase 2 currently implements the blueprint's hourly sensor and footfall intervals.")
    if int(config.get("sensors_per_store", 4)) != len(ZONE_ORDER):
        raise ValueError(f"The configured sensors_per_store must equal the {len(ZONE_ORDER)} modeled storage zones.")

    products, stores, catalog_notes = build_catalog(config, project_root)
    calibration = calibration or build_calibration(project_root, config)
    profile = normalized_profile(calibration, opening, closing)
    weather = generate_weather(stores, date_start, days, config, rng)
    footfall = generate_footfall(stores, weather, date_start, days, config, rng)
    sensors = generate_sensors(stores, date_start, days, config, rng)
    weather_map = weather.set_index(["store_id", "date"]).to_dict("index")
    footfall_map = {(row.store_id, row.hour_ts): int(row.customer_count) for row in footfall.itertuples(index=False)}
    sensor_map = {(row.store_id, row.storage_zone, row.event_ts): row for row in sensors.itertuples(index=False)}
    products_by_id = {str(row["sku_id"]): row for row in products.to_dict("records")}
    stores_by_id = {str(row["store_id"]): row for row in stores.to_dict("records")}
    keys = [(store_id, sku_id) for store_id in stores_by_id for sku_id in products_by_id]

    ledger = InventoryLedger()
    lot_counter = 0
    pos_rows: list[dict[str, Any]] = []
    allocation_rows: list[dict[str, Any]] = []
    demand_rows: list[dict[str, Any]] = []
    demand_feature_rows: list[dict[str, Any]] = []
    markdown_rows: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []
    hourly_sales: dict[tuple[str, str], list[int]] = {key: [] for key in keys}
    footfall_history: dict[str, list[int]] = {store_id: [] for store_id in stores_by_id}
    current_markdowns: dict[tuple[str, str], float] = {key: 0.0 for key in keys}
    current_prices: dict[tuple[str, str], float] = {
        (store_id, sku_id): float(product["list_price_inr"])
        for store_id in stores_by_id for sku_id, product in products_by_id.items()
    }
    split_lengths_ = split_lengths(days, config)
    start_ts = pd.Timestamp(date_start, tz=timezone)
    ranges = split_ranges(start_ts, split_lengths_)
    replenishment = config["replenishment_assumptions"]
    sensor_cfg = config["sensor_assumptions"]
    spoil_cfg = config["spoilage_assumptions"]
    allowed_markdowns = [float(value) for value in config["allowed_markdowns"]]

    for hour_index in range(days * 24):
        ts = start_ts + pd.Timedelta(hours=hour_index)
        current_date = ts.date()
        day_index = hour_index // 24
        hour = ts.hour
        date_key = current_date.isoformat()

        for store_id, store in stores_by_id.items():
            weather_row = weather_map[(store_id, date_key)]

            # Reorder at a fixed daily review time using current eligible inventory only.
            # The order is based on expected base demand and never on future realized demand.
            if hour == int(replenishment["review_hour"]):
                for sku_id, product in products_by_id.items():
                    available = ledger.saleable_units(store_id, sku_id, ts)
                    expected_daily = float(product["base_daily_demand"]) * float(store["demand_multiplier"])
                    target = max(1, int(np.ceil(expected_daily * float(replenishment["target_coverage_days"]))))
                    low, high = [float(value) for value in replenishment["order_quantity_jitter"]]
                    jittered_target = max(1, int(round(target * float(rng.uniform(low, high)))))
                    order_qty = max(0, jittered_target - available)
                    if order_qty:
                        life_low, life_high = [int(value) for value in replenishment["batch_shelf_life_jitter_days"]]
                        shelf_life = max(1, int(product["shelf_life_days"]) + int(rng.integers(life_low, life_high + 1)))
                        lot_counter += 1
                        ledger.receive(
                            store_id=store_id, sku_id=sku_id, lot_id=f"L{lot_counter:08d}",
                            received_at=ts, expiry_at=ts + pd.Timedelta(days=shelf_life),
                            qty=order_qty, storage_zone=str(product["storage_zone"]),
                            unit_cost_inr=float(product["unit_cost_inr"]),
                            disposal_cost_inr=float(product["disposal_cost_inr"]),
                            batch_shelf_life_days=shelf_life,
                        )

            # Sensor observations are consumed only at their timestamp. Exposure is
            # cumulative excess temperature in degree-hours, a demo feature only.
            for storage_zone in ZONE_ORDER:
                reading = sensor_map[(store_id, storage_zone, ts)]
                for lot_id in ledger.by_store_zone.get((store_id, storage_zone), []):
                    lot = ledger.lots[lot_id]
                    if lot.remaining_qty <= 0:
                        continue
                    if float(reading.temp_c) > float(products_by_id[lot.sku_id]["temp_limit_c"]):
                        lot.temp_exposure += float(reading.temp_c) - float(products_by_id[lot.sku_id]["temp_limit_c"])

            # Expiry is processed once at the first timestamp at or after expiry.
            for (lot_store, _), lot_ids in ledger.by_store_sku.items():
                if lot_store != store_id:
                    continue
                for lot_id in lot_ids:
                    lot = ledger.lots[lot_id]
                    if lot.remaining_qty > 0 and lot.expiry_at <= ts:
                        ledger.expire(lot, ts)

            for storage_zone in ZONE_ORDER:
                for lot_id in ledger.by_store_zone.get((store_id, storage_zone), []):
                    lot = ledger.lots[lot_id]
                    if lot.remaining_qty <= 0 or lot.expiry_at <= ts:
                        continue
                    limit = float(sensor_cfg["quarantine_exposure_degree_hours"])
                    if lot.quarantined_qty == 0 and lot.temp_exposure >= limit:
                        ledger.quarantine(lot, ts, "configured cumulative exposure rule")
                    if lot.quarantine_at is not None and lot.quarantined_qty > 0:
                        hold = pd.Timedelta(hours=int(sensor_cfg["quarantine_hold_hours"]))
                        if lot.quarantine_at + hold <= ts:
                            ledger.dispose_quarantined(lot, ts)

            # SKU/store markdowns and lot decision features are fixed at opening,
            # before today's demand, spoilage, or closing inventory is known.
            if hour == opening:
                for sku_id, product in products_by_id.items():
                    sku_lots = [ledger.lots[lot_id] for lot_id in ledger.by_store_sku.get((store_id, sku_id), [])]
                    markdown, policy_name, remaining_hours = _markdown(
                        sku_lots, ts, allowed_markdowns, config["markdown_assumptions"], rng
                    )
                    price = round(float(product["list_price_inr"]) * (1.0 - markdown), 2)
                    current_markdowns[(store_id, sku_id)] = markdown
                    current_prices[(store_id, sku_id)] = price
                    markdown_rows.append({
                        "store_id": store_id, "sku_id": sku_id, "decision_ts": ts,
                        "list_price_inr": float(product["list_price_inr"]),
                        "markdown_fraction": markdown, "selling_price_inr": price,
                        "policy_name": policy_name, "remaining_hours_at_decision": remaining_hours,
                        "origin": "synthetic",
                    })
                    eligible_total = ledger.saleable_units(store_id, sku_id, ts)
                    last24 = _rolling_sum(hourly_sales[(store_id, sku_id)], 24)
                    last168 = _rolling_sum(hourly_sales[(store_id, sku_id)], 168)
                    lagged_footfall = _rolling_sum(footfall_history[store_id], 24)
                    yesterday = (current_date - timedelta(days=1)).isoformat()
                    lagged_weather = weather_map.get((store_id, yesterday))
                    for lot in sku_lots:
                        if lot.remaining_qty <= 0:
                            continue
                        remaining = max(0.0, (lot.expiry_at - ts).total_seconds() / 3600)
                        snapshots.append({
                            "store_id": store_id,
                            "sku_id": sku_id,
                            "category": str(product["category"]),
                            "lot_id": lot.lot_id,
                            "decision_ts": ts,
                            "remaining_hours": remaining,
                            "stock_qty": int(lot.saleable_qty),
                            "quarantined_qty": int(lot.quarantined_qty),
                            "physical_qty": int(lot.remaining_qty),
                            "markdown_fraction": markdown,
                            "list_price_inr": float(product["list_price_inr"]),
                            "selling_price_inr": price,
                            "unit_cost_inr": float(product["unit_cost_inr"]),
                            "lag_sales": last24,
                            "lag_sales_1d": last24,
                            "lag_sales_7d": last168 / 7.0,
                            "rolling_mean_sales_7d": last168 / 7.0,
                            "temp_exposure": round(float(lot.temp_exposure), 3),
                            "footfall_lag": lagged_footfall,
                            "lagged_footfall": lagged_footfall,
                            "stockout_flag": int(eligible_total <= 0),
                            "eligible_units_at_risk": int(lot.saleable_qty),
                            "product_age_hours": max(0.0, (ts - lot.received_at).total_seconds() / 3600),
                            "day_of_week": current_date.weekday(),
                            "weekend_flag": int(current_date.weekday() >= 5),
                            "lagged_ambient_temp_c": float(lagged_weather["ambient_temp_c"]) if lagged_weather else 26.0,
                            "lagged_rain_mm": float(lagged_weather["rain_mm"]) if lagged_weather else 0.0,
                            "decision_policy": policy_name,
                            "origin": "synthetic",
                        })

            # Demand features are materialized before outcomes. Current footfall and
            # current-day weather influence the simulator but are not model inputs.
            is_open = opening <= hour < closing
            for sku_id, product in products_by_id.items():
                key = (store_id, sku_id)
                customer_count = footfall_map[(store_id, ts)]
                expected_visitors = expected_hourly_footfall(store, current_date, hour, weather_row, config)
                markdown = current_markdowns[key]
                price = current_prices[key]
                pre_stock = ledger.saleable_units(store_id, sku_id, ts)
                quarantined = sum(
                    ledger.lots[lot_id].quarantined_qty
                    for lot_id in ledger.by_store_sku.get(key, [])
                )
                hist = hourly_sales[key]
                lag_weather = weather_map.get((store_id, (current_date - timedelta(days=1)).isoformat()))
                remaining_times = [
                    (ledger.lots[lot_id].expiry_at - ts).total_seconds() / 3600
                    for lot_id in ledger.by_store_sku.get(key, [])
                    if ledger.lots[lot_id].saleable_qty > 0 and ledger.lots[lot_id].expiry_at > ts
                ]
                split = next((item["split"] for item in ranges if item["start_ts"] <= ts < item["end_ts"]), "unassigned")
                demand_feature = {
                    "store_id": store_id,
                    "sku_id": sku_id,
                    "decision_ts": ts,
                    "split": split,
                    "lag_sales_1h": int(hist[-1]) if hist else 0,
                    "lag_sales_24h": _rolling_sum(hist, 24),
                    "rolling_mean_sales_7d": _rolling_sum(hist, 168) / 168.0,
                    "stock_qty": pre_stock,
                    "quarantined_qty": quarantined,
                    "remaining_hours_min": min(remaining_times) if remaining_times else pd.NA,
                    "markdown_fraction": markdown,
                    "selling_price_inr": price,
                    "lag_footfall_1h": int(footfall_history[store_id][-1]) if footfall_history[store_id] else 0,
                    "lag_footfall_24h": _rolling_sum(footfall_history[store_id], 24),
                    "lagged_ambient_temp_c": float(lag_weather["ambient_temp_c"]) if lag_weather else 26.0,
                    "lagged_rain_mm": float(lag_weather["rain_mm"]) if lag_weather else 0.0,
                    "lagged_weather_available": int(lag_weather is not None),
                    "origin": "synthetic",
                }
                expected = 0.0
                components = {"base_hour_demand": 0.0, "footfall_effect": 1.0, "weather_effect": 1.0, "calendar_effect": 1.0, "price_response": 1.0}
                if is_open:
                    expected, components = expected_demand(
                        product, store, hour, current_date, customer_count, expected_visitors,
                        float(weather_row["ambient_temp_c"]), float(weather_row["rain_mm"]),
                        markdown, profile, config,
                    )
                latent = int(rng.poisson(expected)) if expected > 0 else 0
                sold = min(latent, pre_stock)
                lost = latent - sold
                pos_event_id = None
                if sold > 0:
                    pos_event_id = f"POS{len(pos_rows) + 1:010d}"
                    transaction_id = f"TX_{store_id}_{ts.strftime('%Y%m%d%H')}_{sku_id}"
                    pos_rows.append({
                        "event_id": pos_event_id,
                        "event_ts": ts,
                        "store_id": store_id,
                        "sku_id": sku_id,
                        "qty_sold": sold,
                        "price_inr": price,
                        "transaction_id": transaction_id,
                        "markdown_fraction": markdown,
                        "revenue_inr": round(sold * price, 2),
                        "origin": "synthetic",
                    })
                    allocation_rows.extend(ledger.sell(store_id, sku_id, ts, sold, pos_event_id))
                demand_rows.append({
                    "store_id": store_id,
                    "sku_id": sku_id,
                    "interval_ts": ts,
                    "base_demand": components["base_hour_demand"],
                    "footfall_context": customer_count,
                    "weather_context_temp_c": float(weather_row["ambient_temp_c"]),
                    "weather_context_rain_mm": float(weather_row["rain_mm"]),
                    "markdown_fraction": markdown,
                    "expected_demand": expected,
                    "demand_units": latent,
                    "sales_units": sold,
                    "lost_demand_units": lost,
                    "stockout_flag": int(lost > 0),
                    "available_stock_before": pre_stock,
                    "price_inr": price,
                    "origin": "synthetic",
                })
                demand_feature.update({
                    "demand_target": latent,
                    "sales_target": sold,
                    "lost_demand_target": lost,
                    "stockout_target": int(lost > 0),
                    "target_window_hours": 1,
                })
                demand_feature_rows.append(demand_feature)
                hist.append(sold)
            footfall_history[store_id].append(customer_count)

            # At close, draw two disjoint probabilistic pre-expiry spoilage outcomes.
            if hour == 23:
                for sku_id, product in products_by_id.items():
                    for lot_id in ledger.by_store_sku.get((store_id, sku_id), []):
                        lot = ledger.lots[lot_id]
                        if lot.saleable_qty <= 0 or lot.expiry_at <= ts:
                            continue
                        age_fraction = float(np.clip(
                            (ts - lot.received_at).total_seconds() / max(1.0, (lot.expiry_at - lot.received_at).total_seconds()),
                            0.0, 1.0,
                        ))
                        age_multiplier = 0.5 + age_fraction
                        exposure_multiplier = 1.0 + min(2.0, lot.temp_exposure / float(spoil_cfg["exposure_scale_degree_hours"]))
                        daily_probability = min(
                            float(spoil_cfg["maximum_daily_probability"]),
                            float(spoil_cfg["base_daily_probability"]) * age_multiplier * exposure_multiplier,
                        )
                        temp_share = min(0.75, lot.temp_exposure / (lot.temp_exposure + 45.0)) if lot.temp_exposure > 0 else 0.0
                        temp_probability = daily_probability * temp_share
                        other_probability = daily_probability * (1.0 - temp_share)
                        temp_qty = int(rng.binomial(lot.saleable_qty, temp_probability))
                        after_temp = lot.saleable_qty - temp_qty
                        other_qty = int(rng.binomial(after_temp, other_probability)) if after_temp else 0
                        if temp_qty:
                            ledger.spoil(lot, ts, temp_qty, "temperature_related")
                        if other_qty:
                            ledger.spoil(lot, ts, other_qty, "other_spoilage")

    lot_events = pd.DataFrame(ledger.events, columns=[
        "lot_id", "store_id", "event_ts", "event_type", "qty", "origin", "event_id", "sku_id",
        "stock_before", "stock_after", "related_pos_event_id", "event_sequence",
        "saleable_before", "saleable_after", "quarantine_reason", "waste_type", "quarantine_disposal",
    ])
    waste_events = pd.DataFrame(ledger.waste, columns=[
        "event_id", "event_ts", "store_id", "sku_id", "lot_id", "waste_type", "waste_qty",
        "temperature_exposure", "disposal_cost_inr", "quarantine_disposal", "origin",
    ])
    lot_snapshots, inference_snapshots, excluded = build_lot_feature_tables(
        snapshots, lot_events, waste_events, ranges, horizon_hours=24,
    )
    demand_features = pd.DataFrame(demand_feature_rows)
    demand_inference = demand_features.drop(
        columns=["demand_target", "sales_target", "lost_demand_target", "stockout_target", "target_window_hours"],
        errors="ignore",
    )
    products["foodkeeper_reference_days"] = products["foodkeeper_reference_days"].astype("Float64")
    tables = {
        "products.csv": products,
        "stores.csv": stores,
        "lots.csv": pd.DataFrame(ledger.lot_records),
        "weather.csv": weather,
        "footfall.csv": footfall,
        "markdown_history.csv": pd.DataFrame(markdown_rows),
        "demand_truth.parquet": pd.DataFrame(demand_rows),
        "pos.csv": pd.DataFrame(pos_rows, columns=[
            "event_id", "event_ts", "store_id", "sku_id", "qty_sold", "price_inr",
            "transaction_id", "markdown_fraction", "revenue_inr", "origin",
        ]),
        "sales_allocations.csv": pd.DataFrame(allocation_rows, columns=[
            "event_id", "lot_id", "store_id", "sku_id", "allocated_qty", "event_ts", "origin",
        ]),
        "waste_events.csv": waste_events,
        "lot_events.parquet": lot_events,
        "features.parquet": lot_snapshots,
        "features_inference.parquet": inference_snapshots,
        "demand_features.parquet": demand_features,
        "demand_inference_features.parquet": demand_inference,
    }
    split_report = {
        "units": "simulation days from simulation_start_date; chronological, no random split",
        "boundaries": [
            {"split": item["split"], "start_ts": item["start_ts"].isoformat(), "end_ts_exclusive": item["end_ts"].isoformat(), "days": item["days"]}
            for item in ranges
        ],
        "feature_target_horizon_hours": 24,
        "excluded_lot_feature_rows": excluded,
        "lot_feature_rows_by_split": lot_snapshots["split"].value_counts().to_dict() if not lot_snapshots.empty else {},
        "inference_lot_feature_rows_by_split": inference_snapshots["split"].value_counts().to_dict() if not inference_snapshots.empty else {},
        "demand_feature_rows_by_split": demand_features["split"].value_counts().to_dict() if not demand_features.empty else {},
        "boundary_rule": "A labeled row is retained only when its full 24-hour (lot) or 1-hour (demand) target window ends within its assigned split. Earlier history is permitted as it was known at decision time.",
        "spanning_lots": "A lot keeps its physical state across split boundaries. Each decision row receives the split containing its decision timestamp; target windows crossing a boundary are omitted from labeled lot features.",
    }
    final_inventory = {
        "physical_units": sum(lot.remaining_qty for lot in ledger.lots.values()),
        "saleable_units": sum(lot.saleable_qty for lot in ledger.lots.values()),
        "quarantined_units": sum(lot.quarantined_qty for lot in ledger.lots.values()),
        "lot_count": len(ledger.lots),
        "by_lot": {lot_id: lot.remaining_qty for lot_id, lot in ledger.lots.items()},
    }
    metadata = {
        **calibration,
        **catalog_notes,
        "simulation_assumptions": config,
        "random_seed": seed,
        "days": days,
    }
    return SimulationResult(
        tables=tables,
        sensor_events=sensors,
        calibration=metadata,
        config=effective_config,
        split_report=split_report,
        final_inventory=final_inventory,
    )
