"""Paired, bounded synthetic inventory simulation for Project 24 Unit IV."""
from __future__ import annotations

from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import yaml

from grocery_optimizer.scenario.catalog import build_catalog
from grocery_optimizer.scenario.demand import expected_demand, normalized_profile
from grocery_optimizer.scenario.footfall import expected_hourly_footfall, generate_footfall
from grocery_optimizer.scenario.inventory import InventoryLedger
from grocery_optimizer.scenario.sensors import ZONE_ORDER, generate_sensors
from grocery_optimizer.scenario.weather import generate_weather
from grocery_optimizer.simulation.numba_simulator import fefo_allocation_numba, spoilage_counts_numba
from grocery_optimizer.simulation.policies import choose_simulated_price
from grocery_optimizer.simulation.random_inputs import keyed_rng


SCENARIO_LABELS = {
    "normal": "Normal operating conditions",
    "overstock": "Overstock coverage increased 1.5x",
    "low_demand": "Underlying demand reduced to 0.7x",
    "short_shelf_life": "Batch shelf life reduced to 0.6x",
    "cold_chain_disruption": "Temperature excursion probabilities increased 2x",
}
POLICIES = ("baseline", "optimized")


def load_phase6_config(project_root: Path) -> dict[str, Any]:
    path = project_root / "configs/simulation.yaml"
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or "simulation" not in config or "scenarios" not in config:
        raise ValueError(f"Invalid Unit IV configuration: {path}")
    return config


def _profile(project_root: Path, config: dict[str, Any]) -> dict[int, float]:
    """Use the saved training-only relative profile without rescanning 4.5M rows."""
    report = project_root / "reports/calibration_parameters.json"
    if report.is_file():
        import json

        document = json.loads(report.read_text(encoding="utf-8"))
        row = next((r for r in document.get("parameters", []) if r.get("parameter") == "relative_hourly_demand_profile"), None)
        if row and isinstance(row.get("value"), dict):
            return normalized_profile({"hourly_profile": row["value"]},
                                      int(config["operating_hours"]["opening_hour"]),
                                      int(config["operating_hours"]["closing_hour"]))
    # The already implemented Phase 2 helper uses the explicit fallback profile.
    from grocery_optimizer.scenario.calibration import fallback_profile

    return fallback_profile(int(config["operating_hours"]["opening_hour"]),
                            int(config["operating_hours"]["closing_hour"]))


def _make_world(
    project_root: Path,
    base_config: dict[str, Any],
    scenario_name: str,
    scenario: dict[str, Any],
    seed: int,
    start: date,
    days: int,
    store_ids: list[str],
    sku_ids: list[str],
) -> dict[str, Any]:
    world_config = deepcopy(base_config)
    world_config["simulation_start_date"] = start.isoformat()
    world_config["simulation_days"] = days
    world_config["random_seed"] = seed
    if scenario_name == "cold_chain_disruption":
        multiplier = float(scenario.get("temperature_excursion_multiplier", 1.0))
        sensors = world_config["sensor_assumptions"]
        for key in ("excursion_start_probability_per_hour", "extended_excursion_probability_per_hour"):
            sensors[key] = min(1.0, float(sensors[key]) * multiplier)
    products, stores, _ = build_catalog(world_config, project_root)
    products = products[products["sku_id"].isin(sku_ids)].copy().reset_index(drop=True)
    stores = stores[stores["store_id"].isin(store_ids)].copy().reset_index(drop=True)
    if list(products["sku_id"]) != [sku for sku in sku_ids if sku in set(products["sku_id"])]:
        products = products.set_index("sku_id").loc[sku_ids].reset_index()
    if products.empty or stores.empty:
        raise ValueError("Predeclared Unit IV store/SKU scope did not match the catalog")
    weather = generate_weather(stores, start, days, world_config, keyed_rng(seed, scenario_name, "weather"))
    footfall = generate_footfall(stores, weather, start, days, world_config, keyed_rng(seed, scenario_name, "footfall"))
    sensors = generate_sensors(stores, start, days, world_config, keyed_rng(seed, scenario_name, "sensors"))
    return {
        "config": world_config,
        "scenario": deepcopy(scenario),
        "weather": weather,
        "footfall": footfall,
        "sensors": sensors,
        "products": products,
        "stores": stores,
        "weather_map": weather.set_index(["store_id", "date"]).to_dict("index"),
        "footfall_map": {(str(r.store_id), r.hour_ts): int(r.customer_count) for r in footfall.itertuples(index=False)},
        "sensor_map": {(str(r.store_id), str(r.storage_zone), r.event_ts): r for r in sensors.itertuples(index=False)},
    }


def _feature_context(
    store_id: str,
    sku_id: str,
    product: dict[str, Any],
    lots: list[Any],
    at: pd.Timestamp,
    sales_history: list[int],
    footfall_history: list[int],
    prior_weather: dict[str, Any] | None,
) -> dict[str, Any]:
    saleable = sum(int(lot.saleable_qty) for lot in lots if lot.expiry_at > at)
    quarantined = sum(int(lot.quarantined_qty) for lot in lots if lot.remaining_qty > 0)
    previous_footfall = footfall_history[-1] if footfall_history else 0
    features = {
        "category": str(product["category"]),
        "store_id": store_id,
        "sku_id": sku_id,
        "lag_sales_1h": int(sales_history[-1]) if sales_history else 0,
        "lag_sales_24h": int(sum(sales_history[-24:])),
        "rolling_mean_sales_7d": float(sum(sales_history[-168:])) / 168.0,
        "stock_qty": int(saleable),
        "quarantined_qty": int(quarantined),
        "lag_footfall_1h": int(previous_footfall),
        "lag_footfall_24h": int(sum(footfall_history[-24:])),
        "lagged_ambient_temp_c": float(prior_weather["ambient_temp_c"]) if prior_weather else 26.0,
        "lagged_rain_mm": float(prior_weather["rain_mm"]) if prior_weather else 0.0,
        "hour": int(at.hour),
        "day_of_week": int(at.dayofweek),
    }
    return features


def _draw_demand(
    expected: float,
    seed: int,
    scenario: str,
    store_id: str,
    sku_id: str,
    at: pd.Timestamp,
) -> int:
    # The same decision-independent keyed Poisson stream is recreated for both
    # policies at each corresponding hour, while the rate depends on the price.
    # This allows different realized demand instead of replaying identical sales.
    rng = keyed_rng(seed, scenario, "price_responsive_poisson", store_id, sku_id, at.isoformat())
    return int(rng.poisson(max(0.0, expected)))


def _run_policy(
    policy: str,
    *,
    project_root: Path,
    phase_config: dict[str, Any],
    phase6: dict[str, Any],
    world: dict[str, Any],
    scenario_name: str,
    seed: int,
    start: date,
    days: int,
    optimizer_config: str,
) -> dict[str, Any]:
    config = world["config"]
    scenario = world["scenario"]
    products_by_id = {str(row["sku_id"]): row for row in world["products"].to_dict("records")}
    stores_by_id = {str(row["store_id"]): row for row in world["stores"].to_dict("records")}
    keys = [(store, sku) for store in stores_by_id for sku in products_by_id]
    ledger = InventoryLedger()
    hourly_sales = {key: [] for key in keys}
    footfall_history = {store: [] for store in stores_by_id}
    active_price = {key: float(products_by_id[key[1]]["list_price_inr"]) for key in keys}
    active_markdown = {key: 0.0 for key in keys}
    daily: list[dict[str, Any]] = []
    demand_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    hour_outcomes: list[dict[str, Any]] = []
    received_by_day: dict[tuple[str, str, str], int] = {}
    daily_closings: dict[tuple[str, str, str], dict[str, float | int]] = {}
    opening_hour = int(config["operating_hours"]["opening_hour"])
    closing_hour = int(config["operating_hours"]["closing_hour"])
    replenishment = config["replenishment_assumptions"]
    sensors_cfg = config["sensor_assumptions"]
    spoil_cfg = config["spoilage_assumptions"]
    profile = _profile(project_root, phase_config)
    allowed = [float(v) for v in config["allowed_markdowns"]]
    horizon_mult = float(scenario.get("replenishment_multiplier", 1.0))
    demand_mult = float(scenario.get("demand_multiplier", 1.0))  # simulator truth only
    shelf_mult = float(scenario.get("shelf_life_multiplier", 1.0))
    max_states = int(phase6["simulation"]["max_optimizer_states"])
    decisions_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    day_start_stats: dict[tuple[str, str, str], dict[str, float]] = {}

    for hour_index in range(days * 24):
        ts = pd.Timestamp(start, tz=str(config["timezone"])) + pd.Timedelta(hours=hour_index)
        current_date = ts.date()
        date_key = current_date.isoformat()
        hour = ts.hour
        for store_id, store in stores_by_id.items():
            weather_row = world["weather_map"][(store_id, date_key)]
            if hour == 0:
                for sku_id, product in products_by_id.items():
                    sku_lots = [ledger.lots[lot_id] for lot_id in ledger.by_store_sku.get((store_id, sku_id), [])]
                    day_start_stats[(store_id, sku_id, date_key)] = {
                        "opening_physical": float(sum(lot.remaining_qty for lot in sku_lots)),
                        "opening_value": sum(lot.remaining_qty * lot.unit_cost_inr for lot in sku_lots),
                        "demand": 0.0, "sold": 0.0, "lost": 0.0, "revenue": 0.0,
                        "stockout_hours": 0.0,
                    }
            if hour == int(replenishment["review_hour"]):
                for sku_id, product in products_by_id.items():
                    available = ledger.saleable_units(store_id, sku_id, ts)
                    expected_daily = float(product["base_daily_demand"]) * float(store["demand_multiplier"])
                    target = max(1, int(np.ceil(expected_daily * float(replenishment["target_coverage_days"]) * horizon_mult)))
                    jitter_low, jitter_high = map(float, replenishment["order_quantity_jitter"])
                    jitter = float(keyed_rng(seed, scenario_name, "order_jitter", store_id, sku_id, date_key).uniform(jitter_low, jitter_high))
                    order_qty = max(0, max(1, int(round(target * jitter))) - available)
                    received_by_day[(store_id, sku_id, date_key)] = order_qty
                    if order_qty:
                        life_low, life_high = map(int, replenishment["batch_shelf_life_jitter_days"])
                        shelf_base = max(1, int(round(float(product["shelf_life_days"]) * shelf_mult)))
                        shelf_noise = int(keyed_rng(seed, scenario_name, "shelf_life_jitter", store_id, sku_id, date_key).integers(life_low, life_high + 1))
                        shelf_days = max(1, shelf_base + shelf_noise)
                        lot_id = f"{store_id}_{sku_id}_{date_key.replace('-', '')}"
                        ledger.receive(
                            store_id, sku_id, lot_id, ts, ts + pd.Timedelta(days=shelf_days), order_qty,
                            str(product["storage_zone"]), float(product["unit_cost_inr"]),
                            float(product["disposal_cost_inr"]), shelf_days,
                        )
            # Shared sensor input, policy-specific exposure and inventory consequences.
            for zone in ZONE_ORDER:
                reading = world["sensor_map"][(store_id, zone, ts)]
                for lot_id in ledger.by_store_zone.get((store_id, zone), []):
                    lot = ledger.lots[lot_id]
                    if lot.remaining_qty > 0 and float(reading.temp_c) > float(products_by_id[lot.sku_id]["temp_limit_c"]):
                        lot.temp_exposure += float(reading.temp_c) - float(products_by_id[lot.sku_id]["temp_limit_c"])
            for (lot_store, _), lot_ids in ledger.by_store_sku.items():
                if lot_store != store_id:
                    continue
                for lot_id in lot_ids:
                    lot = ledger.lots[lot_id]
                    if lot.remaining_qty > 0 and lot.expiry_at <= ts:
                        ledger.expire(lot, ts)
            for zone in ZONE_ORDER:
                for lot_id in ledger.by_store_zone.get((store_id, zone), []):
                    lot = ledger.lots[lot_id]
                    if lot.remaining_qty <= 0 or lot.expiry_at <= ts:
                        continue
                    if lot.quarantined_qty == 0 and lot.temp_exposure >= float(sensors_cfg["quarantine_exposure_degree_hours"]):
                        ledger.quarantine(lot, ts, "configured cumulative exposure rule")
                    if lot.quarantine_at is not None and lot.quarantined_qty > 0:
                        hold = pd.Timedelta(hours=int(sensors_cfg["quarantine_hold_hours"]))
                        if lot.quarantine_at + hold <= ts:
                            ledger.dispose_quarantined(lot, ts)

            if hour == opening_hour:
                prior_date = (current_date - timedelta(days=1)).isoformat()
                prior_weather = world["weather_map"].get((store_id, prior_date))
                for sku_id, product in products_by_id.items():
                    sku_lots = [ledger.lots[lot_id] for lot_id in ledger.by_store_sku.get((store_id, sku_id), [])]
                    features = _feature_context(store_id, sku_id, product, sku_lots, ts,
                                                hourly_sales[(store_id, sku_id)], footfall_history[store_id], prior_weather)
                    chosen = choose_simulated_price(
                        policy, store_id=store_id, product=product, lots=sku_lots, at=ts,
                        features=features, config=config, project_root=project_root,
                        optimizer_config=optimizer_config,
                        seed_parts=(seed, scenario_name, "baseline_markdown", store_id, sku_id, ts.isoformat()),
                        max_state_count=max_states,
                    )
                    active_price[(store_id, sku_id)] = float(chosen["price_inr"])
                    active_markdown[(store_id, sku_id)] = float(chosen["markdown_fraction"])
                    row = {
                        "scenario": scenario_name, "seed": seed, "policy": policy,
                        "store_id": store_id, "sku_id": sku_id, "decision_ts": ts,
                        "list_price_inr": float(product["list_price_inr"]),
                        "markdown_fraction": float(chosen["markdown_fraction"]),
                        "selling_price_inr": float(chosen["price_inr"]),
                        **{k: v for k, v in chosen.items() if k not in {"policy", "markdown_fraction", "price_inr"}},
                    }
                    decision_rows.append(row)
                    decisions_by_key[(store_id, sku_id, date_key)] = row
                    day_start_stats.setdefault((store_id, sku_id, date_key), {
                        "opening_physical": float(ledger.physical_units(store_id, sku_id)),
                        "opening_value": sum(lot.remaining_qty * lot.unit_cost_inr for lot in sku_lots),
                        "demand": 0.0, "sold": 0.0, "lost": 0.0, "revenue": 0.0,
                        "stockout_hours": 0.0,
                    })

            is_open = opening_hour <= hour < closing_hour
            for sku_id, product in products_by_id.items():
                key = (store_id, sku_id)
                customer_count = int(world["footfall_map"][(store_id, ts)])
                expected_visitors = expected_hourly_footfall(store, current_date, hour, weather_row, config)
                scenario_lambda = 0.0
                if is_open:
                    scenario_lambda, demand_components = expected_demand(
                        product, store, hour, current_date, customer_count, expected_visitors,
                        float(weather_row["ambient_temp_c"]), float(weather_row["rain_mm"]),
                        active_markdown[key], profile, config,
                    )
                    scenario_lambda *= demand_mult
                    latent = _draw_demand(scenario_lambda, seed, scenario_name, store_id, sku_id, ts)
                    lot_ids = sorted(
                        ledger.by_store_sku.get(key, []),
                        key=lambda lid: (ledger.lots[lid].expiry_at, ledger.lots[lid].received_at, lid),
                    )
                    physical = np.asarray([ledger.lots[lid].remaining_qty for lid in lot_ids], dtype=np.int64)
                    quarantined = np.asarray([ledger.lots[lid].quarantined_qty for lid in lot_ids], dtype=np.int64)
                    received_ns = np.asarray([ledger.lots[lid].received_at.value for lid in lot_ids], dtype=np.int64)
                    expiry_ns = np.asarray([ledger.lots[lid].expiry_at.value for lid in lot_ids], dtype=np.int64)
                    if lot_ids:
                        allocations, fulfilled, lost = fefo_allocation_numba(physical, quarantined, received_ns, expiry_ns, ts.value, latent)
                    else:
                        allocations, fulfilled, lost = np.zeros(0, dtype=np.int64), 0, latent
                    pos_id = f"P4_{scenario_name}_{seed}_{policy}_{store_id}_{sku_id}_{ts.strftime('%Y%m%d%H')}"
                    applied = ledger.sell(store_id, sku_id, ts, fulfilled, pos_id)
                    expected_alloc = {lot_ids[i]: int(qty) for i, qty in enumerate(allocations) if qty}
                    actual_alloc = {str(item["lot_id"]): int(item["allocated_qty"]) for item in applied}
                    if expected_alloc != actual_alloc:
                        raise AssertionError(f"Numba FEFO and ledger disagree: {expected_alloc} != {actual_alloc}")
                    price = active_price[key]
                    revenue = fulfilled * price
                    stat_key = (store_id, sku_id, date_key)
                    stat = day_start_stats[stat_key]
                    stat["demand"] += latent
                    stat["sold"] += fulfilled
                    stat["lost"] += lost
                    stat["revenue"] += revenue
                    stat["stockout_hours"] += int(lost > 0)
                    demand_rows.append({
                        "scenario": scenario_name, "seed": seed, "policy": policy,
                        "store_id": store_id, "sku_id": sku_id, "event_ts": ts,
                        "latent_demand": latent, "expected_demand_units": scenario_lambda,
                        "fulfilled_sales": fulfilled, "lost_demand": lost,
                        "available_stock_before": int(physical.sum() - quarantined.sum()),
                        "markdown_fraction": active_markdown[key], "selling_price_inr": price,
                        "revenue_inr": revenue, "current_weather_temp_c_truth": float(weather_row["ambient_temp_c"]),
                        "current_footfall_truth": customer_count,
                        "demand_effect_price_response": demand_components["price_response"],
                    })
                    hour_outcomes.append({
                        "scenario": scenario_name, "seed": seed, "policy": policy,
                        "store_id": store_id, "sku_id": sku_id, "event_ts": ts,
                        "latent_demand": latent, "fulfilled_sales": fulfilled,
                        "lost_demand": lost, "stockout": int(lost > 0),
                        "revenue_inr": revenue,
                    })
                    hourly_sales[key].append(int(fulfilled))
                else:
                    hourly_sales[key].append(0)
                if sku_id == next(iter(products_by_id)):
                    footfall_history[store_id].append(customer_count)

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
                        age_mult = 0.5 + age_fraction
                        exposure_mult = 1.0 + min(2.0, lot.temp_exposure / float(spoil_cfg["exposure_scale_degree_hours"]))
                        daily_prob = min(float(spoil_cfg["maximum_daily_probability"]),
                                         float(spoil_cfg["base_daily_probability"]) * age_mult * exposure_mult)
                        temp_share = min(0.75, lot.temp_exposure / (lot.temp_exposure + 45.0)) if lot.temp_exposure > 0 else 0.0
                        temp_prob = daily_prob * temp_share
                        other_prob = daily_prob * (1.0 - temp_share)
                        n_units = int(lot.saleable_qty)
                        rng_t = keyed_rng(seed, scenario_name, "temp_spoilage_uniforms", store_id, sku_id, lot_id, ts.isoformat())
                        rng_o = keyed_rng(seed, scenario_name, "other_spoilage_uniforms", store_id, sku_id, lot_id, ts.isoformat())
                        temp_u = rng_t.random(n_units)
                        other_u = rng_o.random(n_units)
                        temp_qty, other_qty = spoilage_counts_numba(temp_u, other_u, temp_prob, other_prob)
                        if temp_qty:
                            ledger.spoil(lot, ts, int(temp_qty), "temperature_related")
                        if other_qty:
                            ledger.spoil(lot, ts, int(other_qty), "other_spoilage")
                for sku_id in products_by_id:
                    closing_lots = [ledger.lots[lot_id] for lot_id in ledger.by_store_sku.get((store_id, sku_id), [])]
                    closing_physical = sum(lot.remaining_qty for lot in closing_lots)
                    closing_saleable = sum(lot.saleable_qty for lot in closing_lots if lot.expiry_at > ts)
                    closing_quarantined = sum(lot.quarantined_qty for lot in closing_lots)
                    closing_value = sum(lot.remaining_qty * lot.unit_cost_inr for lot in closing_lots)
                    remaining_value_hours = sum(
                        lot.saleable_qty * max(0.0, (lot.expiry_at - ts).total_seconds() / 3600)
                        for lot in closing_lots if lot.expiry_at > ts
                    )
                    daily_closings[(store_id, sku_id, date_key)] = {
                        "physical": closing_physical, "saleable": closing_saleable,
                        "quarantined": closing_quarantined, "value": closing_value,
                        "average_shelf_life_hours": remaining_value_hours / closing_saleable if closing_saleable else np.nan,
                    }

    waste_df = pd.DataFrame(ledger.waste)
    if waste_df.empty:
        waste_df = pd.DataFrame(columns=["event_id", "event_ts", "store_id", "sku_id", "lot_id", "waste_type", "waste_qty", "temperature_exposure", "disposal_cost_inr", "quarantine_disposal", "origin"])
    events_df = pd.DataFrame(ledger.events)
    for store_id, sku_id in keys:
        product = products_by_id[sku_id]
        for offset in range(days):
            current_date = start + timedelta(days=offset)
            date_key = current_date.isoformat()
            stat_key = (store_id, sku_id, date_key)
            stat = day_start_stats.get(stat_key)
            if stat is None:
                # No open interval is not expected for configured hours; retain an auditable empty row.
                stat = {"opening_physical": 0.0, "opening_value": 0.0, "demand": 0.0, "sold": 0.0, "lost": 0.0, "revenue": 0.0, "stockout_hours": 0.0}
            mask = (waste_df["store_id"] == store_id) & (waste_df["sku_id"] == sku_id) & (pd.to_datetime(waste_df["event_ts"]).dt.date == current_date) if not waste_df.empty else pd.Series([], dtype=bool)
            day_waste = waste_df.loc[mask] if not waste_df.empty else waste_df
            expired = int(day_waste.loc[day_waste["waste_type"] == "expired", "waste_qty"].sum()) if len(day_waste) else 0
            temp = int(day_waste.loc[day_waste["waste_type"] == "temperature_related", "waste_qty"].sum()) if len(day_waste) else 0
            other = int(day_waste.loc[day_waste["waste_type"] == "other_spoilage", "waste_qty"].sum()) if len(day_waste) else 0
            q_disposal = int(day_waste.loc[day_waste["quarantine_disposal"].astype(bool), "waste_qty"].sum()) if len(day_waste) else 0
            lot_ids = ledger.by_store_sku.get((store_id, sku_id), [])
            closing = daily_closings.get((store_id, sku_id, date_key), {"physical": 0, "saleable": 0, "quarantined": 0, "value": 0.0, "average_shelf_life_hours": np.nan})
            physical_close = int(closing["physical"])
            saleable_close = int(closing["saleable"])
            quarantined_close = int(closing["quarantined"])
            received = int(received_by_day.get((store_id, sku_id, date_key), 0))
            closing_value = float(closing["value"])
            shelf_life_avg = float(closing["average_shelf_life_hours"])
            decision = decisions_by_key.get((store_id, sku_id, date_key), {})
            acquisitions = received * float(product["unit_cost_inr"])
            sold_cost = stat["sold"] * float(product["unit_cost_inr"])
            disposal_cost = float(day_waste["disposal_cost_inr"].sum()) if len(day_waste) else 0.0
            net_day = float(stat["revenue"] - acquisitions - float(stat.get("opening_value", 0.0)) + closing_value - disposal_cost)
            daily.append({
                "scenario": scenario_name, "scenario_label": SCENARIO_LABELS.get(scenario_name, scenario_name),
                "seed": seed, "policy": policy, "store_id": store_id, "sku_id": sku_id,
                "category": str(product["category"]), "date": date_key,
                "received_units": received, "latent_demand_units": int(stat["demand"]),
                "sold_units": int(stat["sold"]), "lost_demand_units": int(stat["lost"]),
                "revenue_inr": round(float(stat["revenue"]), 2),
                "acquisition_cost_inr": round(acquisitions, 2), "cogs_sold_inr": round(sold_cost, 2),
                "wasted_acquisition_cost_inr": round((expired + temp + other) * float(product["unit_cost_inr"]), 2),
                "disposal_expense_inr": round(disposal_cost, 2),
                "closing_inventory_value_inr": round(closing_value, 2),
                "net_contribution_inr": round(net_day, 2),
                "closing_physical_units": int(physical_close), "closing_saleable_units": int(saleable_close),
                "closing_quarantined_units": int(quarantined_close), "stockout_hours": int(stat["stockout_hours"]),
                "expired_units": expired, "temperature_related_waste_units": temp,
                "other_spoilage_units": other, "quarantine_disposal_units": q_disposal,
                "physical_waste_units": expired + temp + other,
                "average_remaining_shelf_life_hours": shelf_life_avg,
                "markdown_fraction": float(decision.get("markdown_fraction", 0.0)),
                "selling_price_inr": float(decision.get("selling_price_inr", product["list_price_inr"])),
                "decision_status": decision.get("status", "no_decision"),
            })

    lot_rows = []
    sales_by_lot: dict[str, int] = {}
    waste_by_lot: dict[str, int] = {}
    if not events_df.empty:
        for row in events_df.itertuples(index=False):
            if row.event_type == "SALE":
                sales_by_lot[row.lot_id] = sales_by_lot.get(row.lot_id, 0) + int(row.qty)
            elif row.event_type in {"EXPIRY", "DISPOSAL", "SPOILAGE"}:
                waste_by_lot[row.lot_id] = waste_by_lot.get(row.lot_id, 0) + int(row.qty)
    conservation_differences = []
    for lot in ledger.lots.values():
        sold = sales_by_lot.get(lot.lot_id, 0)
        wasted = waste_by_lot.get(lot.lot_id, 0)
        difference = lot.initial_qty - sold - wasted - lot.remaining_qty
        conservation_differences.append(difference)
        lot_rows.append({
            "scenario": scenario_name, "seed": seed, "policy": policy,
            "store_id": lot.store_id, "sku_id": lot.sku_id, "lot_id": lot.lot_id,
            "received_at": lot.received_at, "expiry_at": lot.expiry_at,
            "initial_qty": lot.initial_qty, "physical_qty": lot.remaining_qty,
            "saleable_qty": lot.saleable_qty, "quarantined_qty": lot.quarantined_qty,
            "unit_cost_inr": lot.unit_cost_inr, "disposal_cost_per_unit_inr": lot.disposal_cost_inr,
            "batch_shelf_life_days": lot.batch_shelf_life_days,
            "temperature_exposure_degree_hours": lot.temp_exposure,
            "sold_units": sold, "wasted_units": wasted,
            "conservation_difference": difference,
        })
        if lot.remaining_qty < 0 or lot.quarantined_qty < 0 or lot.quarantined_qty > lot.remaining_qty:
            raise AssertionError(f"lot bounds violated for {lot.lot_id}")
    if any(value != 0 for value in conservation_differences):
        raise AssertionError(f"inventory conservation failed: {set(conservation_differences)}")

    daily_df = pd.DataFrame(daily)
    total = {
        "scenario": scenario_name, "scenario_label": SCENARIO_LABELS.get(scenario_name, scenario_name),
        "seed": seed, "policy": policy,
        "stores": int(daily_df["store_id"].nunique()) if not daily_df.empty else 0,
        "skus": int(daily_df["sku_id"].nunique()) if not daily_df.empty else 0,
        "days": int(days), "received_units": int(daily_df["received_units"].sum()),
        "sold_units": int(daily_df["sold_units"].sum()), "latent_demand_units": int(daily_df["latent_demand_units"].sum()),
        "lost_demand_units": int(daily_df["lost_demand_units"].sum()),
        "revenue_inr": round(float(daily_df["revenue_inr"].sum()), 2),
        "acquisition_cost_inr": round(float(daily_df["acquisition_cost_inr"].sum()), 2),
        "cogs_sold_inr": round(float(daily_df["cogs_sold_inr"].sum()), 2),
        "wasted_acquisition_cost_inr": round(float(daily_df["wasted_acquisition_cost_inr"].sum()), 2),
        "disposal_expense_inr": round(float(daily_df["disposal_expense_inr"].sum()), 2),
        "closing_inventory_value_inr": round(float(daily_df.sort_values("date").groupby(["store_id", "sku_id"])["closing_inventory_value_inr"].last().sum()), 2) if not daily_df.empty else 0.0,
        "closing_physical_units": int(daily_df.sort_values("date").groupby(["store_id", "sku_id"])["closing_physical_units"].last().sum()) if not daily_df.empty else 0,
        "closing_saleable_units": int(daily_df.sort_values("date").groupby(["store_id", "sku_id"])["closing_saleable_units"].last().sum()) if not daily_df.empty else 0,
        "closing_quarantined_units": int(daily_df.sort_values("date").groupby(["store_id", "sku_id"])["closing_quarantined_units"].last().sum()) if not daily_df.empty else 0,
        "expired_units": int(daily_df["expired_units"].sum()),
        "temperature_related_waste_units": int(daily_df["temperature_related_waste_units"].sum()),
        "other_spoilage_units": int(daily_df["other_spoilage_units"].sum()),
        "quarantine_disposal_units": int(daily_df["quarantine_disposal_units"].sum()),
        "physical_waste_units": int(daily_df["physical_waste_units"].sum()),
        "stockout_hours": int(daily_df["stockout_hours"].sum()),
        "stockout_frequency_rate": float(daily_df["stockout_hours"].sum() / max(1, days * (closing_hour - opening_hour) * len(keys))),
        "sell_through_rate": float(daily_df["sold_units"].sum() / max(1, daily_df["received_units"].sum())),
        "waste_rate": float(daily_df["physical_waste_units"].sum() / max(1, daily_df["received_units"].sum())),
        "average_remaining_shelf_life_hours": float(daily_df["average_remaining_shelf_life_hours"].mean()),
        "net_contribution_inr": round(float(daily_df["revenue_inr"].sum() - daily_df["acquisition_cost_inr"].sum() + daily_df.sort_values("date").groupby(["store_id", "sku_id"])["closing_inventory_value_inr"].last().sum() - daily_df["disposal_expense_inr"].sum()), 2),
        "gross_margin_rate": float((daily_df["revenue_inr"].sum() - daily_df["cogs_sold_inr"].sum()) / daily_df["revenue_inr"].sum()) if daily_df["revenue_inr"].sum() > 0 else None,
        "average_markdown_fraction": float(pd.DataFrame(decision_rows)["markdown_fraction"].mean()) if decision_rows else 0.0,
        "revenue_per_sold_unit_inr": float(daily_df["revenue_inr"].sum() / daily_df["sold_units"].sum()) if daily_df["sold_units"].sum() else None,
        "conservation_ok": all(value == 0 for value in conservation_differences),
        "lot_count": len(lot_rows),
        "optimization_decisions": len(decision_rows),
        "successful_recommendations": sum(row.get("decision_kind") == "supported_optimizer_recommendation" for row in decision_rows),
        "fallback_decisions": sum(bool(row.get("fallback")) for row in decision_rows),
        "blocked_recommendations": sum(row.get("decision_kind") in {"unsupported_forecast", "state_space_limit", "expiry_boundary", "optimizer_review_required"} for row in decision_rows),
        "blocked_recommendation_rate": (sum(row.get("decision_kind") in {"unsupported_forecast", "state_space_limit", "expiry_boundary", "optimizer_review_required"} for row in decision_rows) / max(1, len(decision_rows))) if policy == "optimized" else 0.0,
        "supported_recommendation_rate": (sum(row.get("decision_kind") == "supported_optimizer_recommendation" for row in decision_rows) / max(1, len(decision_rows))) if policy == "optimized" else None,
        "fallback_rate": (sum(bool(row.get("fallback")) for row in decision_rows) / max(1, len(decision_rows))) if policy == "optimized" else 0.0,
        "total_optimization_seconds": float(sum(float(row.get("execution_seconds", 0.0)) for row in decision_rows)),
        "average_optimization_seconds": float(np.mean([row.get("execution_seconds", 0.0) for row in decision_rows])) if decision_rows else 0.0,
        "simulation_seconds": None,
        "simulator_demand_truth_multiplier": demand_mult,
        "scenario_assumptions": scenario,
    }
    output = {
        "summary": total,
        "daily": daily_df,
        "decisions": pd.DataFrame(decision_rows),
        "demand": pd.DataFrame(demand_rows),
        "lots": pd.DataFrame(lot_rows),
        "events": events_df,
        "waste": waste_df,
        "weather": world["weather"].assign(scenario=scenario_name, seed=seed),
        "footfall": world["footfall"].assign(scenario=scenario_name, seed=seed),
        "sensors": world["sensors"].assign(scenario=scenario_name, seed=seed),
        "hourly": pd.DataFrame(hour_outcomes),
        "products": world["products"].copy(),
        "stores": world["stores"].copy(),
    }
    return output


def run_paired_experiment(
    project_root: Path,
    *,
    development: bool = False,
    scenarios: list[str] | None = None,
    seeds: list[int] | None = None,
    days: int | None = None,
) -> dict[str, Any]:
    """Execute predeclared paired runs and return one common long-form bundle."""
    phase6 = load_phase6_config(project_root)
    sim = phase6["simulation"]
    base_path = project_root / "configs/scenario.yaml"
    with base_path.open("r", encoding="utf-8") as stream:
        phase_config = yaml.safe_load(stream)
    chosen_scenarios = list(scenarios or phase6["scenarios"].keys())
    chosen_seeds = list(map(int, seeds or sim["seeds"]))
    horizon = int(days or sim["days"])
    if development and scenarios is None:
        chosen_scenarios = ["normal", "overstock"]
    if development and seeds is None:
        chosen_seeds = [int(sim["seeds"][0])]
    if development and days is None:
        horizon = min(3, int(sim["days"]))
    unknown = set(chosen_scenarios).difference(phase6["scenarios"])
    if unknown:
        raise ValueError(f"unknown scenarios: {sorted(unknown)}")
    start = date.fromisoformat(str(sim["start_date"]))
    store_ids = list(map(str, sim["store_ids"]))
    sku_ids = list(map(str, sim["sku_ids"]))
    optimizer_config = "configs/unit4_optimization.yaml"
    results: list[dict[str, Any]] = []
    for scenario_name in chosen_scenarios:
        for seed in chosen_seeds:
            world = _make_world(project_root, phase_config, scenario_name, phase6["scenarios"][scenario_name], seed, start, horizon, store_ids, sku_ids)
            for policy in POLICIES:
                started = perf_counter()
                result = _run_policy(
                    policy, project_root=project_root, phase_config=phase_config,
                    phase6=phase6, world=world, scenario_name=scenario_name, seed=seed,
                    start=start, days=horizon, optimizer_config=optimizer_config,
                )
                result["summary"]["simulation_seconds"] = perf_counter() - started
                results.append(result)
    summaries = pd.DataFrame([item["summary"] for item in results])
    def combine(name: str) -> pd.DataFrame:
        frames = [item[name] for item in results if isinstance(item.get(name), pd.DataFrame) and not item[name].empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    weather_frame = combine("weather").drop_duplicates().reset_index(drop=True)
    footfall_frame = combine("footfall").drop_duplicates().reset_index(drop=True)
    sensor_frame = combine("sensors").drop_duplicates().reset_index(drop=True)
    return {
        "config": phase6,
        "development": development,
        "start_date": start.isoformat(),
        "days": horizon,
        "scenario_names": chosen_scenarios,
        "seeds": chosen_seeds,
        "results": results,
        "summaries": summaries,
        "daily": combine("daily"),
        "decisions": combine("decisions"),
        "demand": combine("demand"),
        "lots": combine("lots"),
        "events": combine("events"),
        "waste": combine("waste"),
        "weather": weather_frame,
        "footfall": footfall_frame,
        "sensors": sensor_frame,
        "hourly": combine("hourly"),
        "products": results[0]["products"] if results else pd.DataFrame(),
        "stores": results[0]["stores"] if results else pd.DataFrame(),
    }
