"""Dataset, inventory, transaction and leakage checks for a simulation result."""

from __future__ import annotations

from typing import Any

import pandas as pd


def _row(name: str, status: str, count: int, details: str, severity: str = "error") -> dict[str, Any]:
    return {"check": name, "status": status, "issue_count": int(count), "severity": severity, "details": details}


def validate_result(result: Any) -> pd.DataFrame:
    tables = result.tables
    products = tables["products.csv"]
    stores = tables["stores.csv"]
    lots = tables["lots.csv"]
    weather = tables["weather.csv"]
    footfall = tables["footfall.csv"]
    markdown = tables["markdown_history.csv"]
    demand = tables["demand_truth.parquet"]
    pos = tables["pos.csv"]
    allocations = tables["sales_allocations.csv"]
    waste = tables["waste_events.csv"]
    events = tables["lot_events.parquet"]
    features = tables["features.parquet"]
    inference = tables["features_inference.parquet"]
    demand_features = tables["demand_features.parquet"]
    demand_inference = tables["demand_inference_features.parquet"]
    checks: list[dict[str, Any]] = []

    def unique(frame: pd.DataFrame, column: str, name: str) -> None:
        count = int(frame[column].duplicated().sum()) if column in frame else 1
        checks.append(_row(name, "pass" if count == 0 else "fail", count, f"duplicate {column} values"))

    unique(products, "sku_id", "product primary keys")
    unique(stores, "store_id", "store primary keys")
    unique(lots, "lot_id", "lot primary keys")
    unique(pos, "event_id", "POS event IDs")
    unique(events, "event_id", "lot event IDs")
    unique(waste, "event_id", "waste event IDs")
    unique(result.sensor_events, "event_id", "sensor event IDs")

    product_ids = set(products["sku_id"].astype(str))
    store_ids = set(stores["store_id"].astype(str))
    lot_ids = set(lots["lot_id"].astype(str))
    fk_issues = (
        int((~lots["sku_id"].astype(str).isin(product_ids)).sum())
        + int((~lots["store_id"].astype(str).isin(store_ids)).sum())
        + int((~pos["sku_id"].astype(str).isin(product_ids)).sum())
        + int((~pos["store_id"].astype(str).isin(store_ids)).sum())
        + int((~events["lot_id"].astype(str).isin(lot_ids)).sum())
        + int((~waste["lot_id"].astype(str).isin(lot_ids)).sum())
    )
    checks.append(_row("foreign key consistency", "pass" if fk_issues == 0 else "fail", fk_issues, "Store, SKU and lot references resolve."))
    allocation_fk = 0 if allocations.empty else (
        int((~allocations["sku_id"].astype(str).isin(product_ids)).sum())
        + int((~allocations["store_id"].astype(str).isin(store_ids)).sum())
        + int((~allocations["lot_id"].astype(str).isin(lot_ids)).sum())
    )
    checks.append(_row("sales allocation foreign keys", "pass" if allocation_fk == 0 else "fail", allocation_fk, "Every allocation references a valid store, SKU and lot."))

    bad_receipts = int((lots["initial_qty"] <= 0).sum()) if not lots.empty else 0
    bad_dates = int((pd.to_datetime(lots["expiry_at"]) <= pd.to_datetime(lots["received_at"])).sum()) if not lots.empty else 0
    checks.append(_row("lot quantity and receipt-expiry validity", "pass" if bad_receipts + bad_dates == 0 else "fail", bad_receipts + bad_dates, "Receipts are positive and expiry follows receipt."))
    product_price_issues = int((
        (products["list_price_inr"] <= 0)
        | (products["unit_cost_inr"] <= 0)
        | (products["unit_cost_inr"] >= products["list_price_inr"])
        | (products["shelf_life_days"] <= 0)
    ).sum())
    checks.append(_row("catalog price, cost and shelf-life validity", "pass" if product_price_issues == 0 else "fail", product_price_issues, "Catalog prices, costs and shelf lives are positive; modeled unit costs remain below list price."))
    weather_issues = int((weather["rain_mm"] < 0).sum() + (~weather["humidity"].between(0, 100)).sum()) if not weather.empty else 0
    checks.append(_row("weather range validity", "pass" if weather_issues == 0 else "fail", weather_issues, "Rain is nonnegative and humidity is between 0 and 100 percent."))

    positive_sales = int((pos["qty_sold"] <= 0).sum()) if not pos.empty else 0
    discount_bad = int((~markdown["markdown_fraction"].between(0, 1)).sum()) if not markdown.empty else 0
    price_bad = int((pos["price_inr"] <= 0).sum()) if not pos.empty else 0
    revenue_bad = 0
    if not pos.empty:
        revenue_bad = int(((pos["qty_sold"] * pos["price_inr"]).round(2) - pos["revenue_inr"].round(2)).abs().gt(0.011).sum())
    checks.append(_row("POS quantity, price and revenue", "pass" if positive_sales + price_bad + revenue_bad == 0 else "fail", positive_sales + price_bad + revenue_bad, "POS quantities and prices are positive; revenue equals quantity × price."))
    checks.append(_row("markdown fraction validity", "pass" if discount_bad == 0 else "fail", discount_bad, "Markdown fractions are in [0, 1]."))
    markdown_price_issues = 0
    if not markdown.empty and not pos.empty:
        md = markdown[["store_id", "sku_id", "decision_ts", "markdown_fraction", "selling_price_inr"]].copy()
        sold = pos[["store_id", "sku_id", "event_ts", "markdown_fraction", "price_inr"]].copy()
        md["date_key"] = pd.to_datetime(md["decision_ts"], utc=True).dt.date
        sold["date_key"] = pd.to_datetime(sold["event_ts"], utc=True).dt.date
        matched = sold.merge(md, on=["store_id", "sku_id", "date_key"], how="left", suffixes=("_pos", "_md"))
        markdown_price_issues = int(matched["selling_price_inr"].isna().sum())
        markdown_price_issues += int((matched["price_inr"].round(2) != matched["selling_price_inr"].round(2)).sum())
        markdown_price_issues += int((matched["markdown_fraction_pos"].round(6) != matched["markdown_fraction_md"].round(6)).sum())
    checks.append(_row("POS price matches historical markdown", "pass" if markdown_price_issues == 0 else "fail", markdown_price_issues, "Every sale uses its store/SKU/day opening markdown price."))

    allocation_sums = allocations.groupby("event_id")["allocated_qty"].sum() if not allocations.empty else pd.Series(dtype=float)
    pos_qty = pos.set_index("event_id")["qty_sold"] if not pos.empty else pd.Series(dtype=float)
    allocation_mismatch = int((pos_qty.sub(allocation_sums, fill_value=0) != 0).sum())
    allocation_mismatch += int((~allocations["event_id"].isin(set(pos["event_id"]))).sum()) if not allocations.empty else 0
    checks.append(_row("POS-to-lot allocation reconciliation", "pass" if allocation_mismatch == 0 else "fail", allocation_mismatch, "Each POS line equals its allocated lot quantities."))

    demand_bad = int((demand["demand_units"] < demand["sales_units"]).sum()) if not demand.empty else 0
    lost_bad = int((demand["demand_units"] - demand["sales_units"] != demand["lost_demand_units"]).sum()) if not demand.empty else 0
    checks.append(_row("latent demand and lost-demand arithmetic", "pass" if demand_bad + lost_bad == 0 else "fail", demand_bad + lost_bad, "Latent demand is at least sales and lost demand equals demand minus sales."))

    normalized_lots = lots.copy()
    if not normalized_lots.empty:
        normalized_lots["received_at"] = pd.to_datetime(normalized_lots["received_at"], utc=True)
        normalized_lots["expiry_at"] = pd.to_datetime(normalized_lots["expiry_at"], utc=True)
    lot_lookup = normalized_lots.set_index("lot_id").to_dict("index") if not lots.empty else {}
    key_lot_ids: dict[tuple[str, str], list[str]] = {}
    for lot_record in lots.itertuples(index=False):
        key_lot_ids.setdefault((str(lot_record.store_id), str(lot_record.sku_id)), []).append(str(lot_record.lot_id))
    physical: dict[str, int] = {lot_id: 0 for lot_id in lot_lookup}
    saleable: dict[str, int] = {lot_id: 0 for lot_id in lot_lookup}
    quarantined: dict[str, int] = {lot_id: 0 for lot_id in lot_lookup}
    replay_issues = 0
    fefo_issues = 0
    late_sale_issues = 0
    for event in events.sort_values("event_sequence").itertuples(index=False):
        lot_id = str(event.lot_id)
        if lot_id not in lot_lookup:
            replay_issues += 1
            continue
        lot_record = lot_lookup[lot_id]
        at = event.event_ts
        kind = str(event.event_type)
        qty = int(event.qty)
        if physical[lot_id] != int(event.stock_before):
            replay_issues += 1
        if kind == "RECEIPT":
            physical[lot_id] += qty
            saleable[lot_id] += qty
        elif kind == "QUARANTINE":
            if qty > saleable[lot_id]:
                replay_issues += 1
            saleable[lot_id] -= min(qty, saleable[lot_id])
            quarantined[lot_id] += qty
        elif kind == "SALE":
            if at >= lot_record["expiry_at"] or at < lot_record["received_at"]:
                late_sale_issues += 1
            eligible = [
                candidate for candidate in key_lot_ids.get((str(event.store_id), str(event.sku_id)), [])
                if saleable[candidate] > 0
                and lot_lookup[candidate]["received_at"] <= at
                and lot_lookup[candidate]["expiry_at"] > at
            ]
            if eligible:
                earliest = min(eligible, key=lambda candidate: (lot_lookup[candidate]["expiry_at"], lot_lookup[candidate]["received_at"], candidate))
                if earliest != lot_id:
                    fefo_issues += 1
            elif qty > 0:
                fefo_issues += 1
            if qty > saleable[lot_id]:
                replay_issues += 1
            saleable[lot_id] -= min(qty, saleable[lot_id])
            physical[lot_id] -= qty
        elif kind == "SPOILAGE":
            if qty > saleable[lot_id]:
                replay_issues += 1
            saleable[lot_id] -= min(qty, saleable[lot_id])
            physical[lot_id] -= qty
        elif kind == "EXPIRY":
            if at < lot_record["expiry_at"]:
                replay_issues += 1
            if qty != physical[lot_id]:
                replay_issues += 1
            physical[lot_id] = 0
            saleable[lot_id] = 0
            quarantined[lot_id] = 0
        elif kind == "DISPOSAL":
            if qty > quarantined[lot_id]:
                replay_issues += 1
            physical[lot_id] -= qty
            quarantined[lot_id] -= min(qty, quarantined[lot_id])
        else:
            replay_issues += 1
        if physical[lot_id] != int(event.stock_after):
            replay_issues += 1
        if physical[lot_id] < 0 or saleable[lot_id] < 0 or quarantined[lot_id] < 0:
            replay_issues += 1
    closing_mismatch = sum(
        abs(int(physical[lot_id]) - int(result.final_inventory.get("by_lot", {}).get(lot_id, physical[lot_id])))
        for lot_id in lot_lookup
    )
    expected_closing_total = result.final_inventory.get("physical_units")
    if expected_closing_total is not None:
        closing_mismatch += abs(sum(physical.values()) - int(expected_closing_total))
    removed_by_lot = {}
    removal_events = events.loc[events["event_type"].isin(["SALE", "SPOILAGE", "EXPIRY", "DISPOSAL"])]
    if not removal_events.empty:
        removed_by_lot = removal_events.groupby("lot_id")["qty"].sum().to_dict()
    per_lot_conservation_issues = 0
    for lot_id, lot_record in lot_lookup.items():
        removed = int(removed_by_lot.get(lot_id, 0))
        if int(lot_record["initial_qty"]) - removed != physical[lot_id]:
            per_lot_conservation_issues += 1
    checks.append(_row("physical inventory event replay and conservation", "pass" if replay_issues + closing_mismatch == 0 else "fail", replay_issues + closing_mismatch, "Receipt, sale, waste, expiry, quarantine and disposal replay to nonnegative physical stock."))
    checks.append(_row("per-lot inventory conservation", "pass" if per_lot_conservation_issues == 0 else "fail", per_lot_conservation_issues, "Initial receipt equals sales + physical waste/disposal + closing inventory."))
    checks.append(_row("FEFO sale allocation", "pass" if fefo_issues == 0 else "fail", fefo_issues, "Each sale consumes the earliest-expiry eligible lot first."))
    checks.append(_row("sale receipt, expiry and quarantine eligibility", "pass" if late_sale_issues == 0 else "fail", late_sale_issues, "No sale occurs before receipt or at/after expiry; replay excludes quarantined stock."))

    sensor_expected = int(len(stores) * 4 * result.config["simulation_days"] * 24)
    sensor_count_issue = abs(len(result.sensor_events) - sensor_expected)
    sensor_duplicate_hours = int(result.sensor_events.duplicated(["store_id", "storage_zone", "event_ts"]).sum())
    timezone_issues = 0
    if not result.sensor_events.empty:
        expected_tz = str(result.config.get("timezone", "Asia/Kolkata"))
        for value in result.sensor_events["event_ts"]:
            stamp = pd.Timestamp(value)
            if stamp.tzinfo is None:
                timezone_issues += 1
            elif stamp.utcoffset() != pd.Timestamp(stamp).tz_convert(expected_tz).utcoffset():
                timezone_issues += 1
    temp_bad = int(result.sensor_events["temp_c"].isna().sum()) if not result.sensor_events.empty else 1
    sensor_gap_issues = 0
    if not result.sensor_events.empty:
        sensor_timestamps = pd.to_datetime(result.sensor_events["event_ts"], utc=True)
        sensor_copy = result.sensor_events[["store_id", "storage_zone"]].copy()
        sensor_copy["event_ts_utc"] = sensor_timestamps
        for _, group in sensor_copy.groupby(["store_id", "storage_zone"]):
            deltas = group["event_ts_utc"].sort_values().diff().dropna()
            sensor_gap_issues += int((deltas != pd.Timedelta(hours=1)).sum())
    sensor_issues = sensor_count_issue + sensor_duplicate_hours + timezone_issues + temp_bad + sensor_gap_issues
    checks.append(_row("sensor intervals, timezone and expected volume", "pass" if sensor_issues == 0 else "fail", sensor_issues, f"Expected {sensor_expected} unique hourly readings in {result.config['timezone']} with one-hour steps."))

    footfall_bad = int(((footfall["customer_count"] < 0) | (footfall["customer_count"] % 1 != 0)).sum()) if not footfall.empty else 0
    checks.append(_row("footfall count validity", "pass" if footfall_bad == 0 else "fail", footfall_bad, "Footfall is a nonnegative integer, with closed hours represented by zero."))
    closed_traffic = 0
    if not footfall.empty:
        ft = footfall.copy()
        ft["local_hour"] = pd.to_datetime(ft["hour_ts"], utc=True).dt.tz_convert(result.config.get("timezone", "Asia/Kolkata")).dt.hour
        store_hours = stores.set_index("store_id")[["opening_hour", "closing_hour"]].to_dict("index")
        closed_traffic = sum(
            int(row.customer_count != 0)
            for row in ft.itertuples(index=False)
            if not (int(store_hours[row.store_id]["opening_hour"]) <= int(row.local_hour) < int(store_hours[row.store_id]["closing_hour"]))
        )
    checks.append(_row("zero footfall outside operating hours", "pass" if closed_traffic == 0 else "fail", closed_traffic, "Configured opening and closing hours are treated as local time."))

    all_frames = [frame for frame in tables.values() if isinstance(frame, pd.DataFrame)] + [result.sensor_events]
    origin_issues = sum(int((frame["origin"] != "synthetic").sum()) for frame in all_frames if "origin" in frame.columns)
    checks.append(_row("synthetic provenance labels", "pass" if origin_issues == 0 else "fail", origin_issues, "Every generated record is marked origin=synthetic."))

    target_leaks = [column for column in inference.columns if "target" in column.casefold() or "future" in column.casefold()]
    demand_target_leaks = [column for column in demand_inference.columns if "target" in column.casefold() or "future" in column.casefold()]
    checks.append(_row("inference feature label separation", "pass" if not target_leaks and not demand_target_leaks else "fail", len(target_leaks) + len(demand_target_leaks), f"Lot leakage columns={target_leaks}; demand leakage columns={demand_target_leaks}."))

    split_issue = 0
    range_map = {item["split"]: item for item in result.split_report["boundaries"]}
    if not features.empty:
        for row in features.itertuples(index=False):
            boundary = range_map.get(row.split)
            if boundary is None or row.decision_ts + pd.Timedelta(hours=24) > pd.Timestamp(boundary["end_ts_exclusive"]):
                split_issue += 1
    if not demand_features.empty:
        for row in demand_features.itertuples(index=False):
            boundary = range_map.get(row.split)
            if boundary is None or row.decision_ts + pd.Timedelta(hours=1) > pd.Timestamp(boundary["end_ts_exclusive"]):
                split_issue += 1
    checks.append(_row("chronological split and lot target boundary", "pass" if split_issue == 0 else "fail", split_issue, "No lot target window crosses its train, validation or test boundary."))

    variation_issues = int(markdown["markdown_fraction"].nunique() < 2) + int(demand["demand_units"].nunique() < 2)
    checks.append(_row("scenario outcome variation", "pass" if variation_issues == 0 else "warning", variation_issues, f"markdown_levels={markdown['markdown_fraction'].nunique()}, demand_values={demand['demand_units'].nunique()}; no outcome is forced to meet an accuracy target.", "warning"))

    stockouts = int(demand["stockout_flag"].sum()) if not demand.empty else 0
    spoilage_observations = int((waste["waste_type"].isin(["temperature_related", "other_spoilage"])).sum()) if not waste.empty and "waste_type" in waste else 0
    checks.append(_row("nonzero demand, stockout and spoilage support", "pass" if demand["demand_units"].sum() > 0 and stockouts > 0 and spoilage_observations > 0 else "warning", int(stockouts == 0) + int(spoilage_observations == 0), f"nonzero_demand_rows={(demand['demand_units'] > 0).sum()}, stockout_intervals={stockouts}, pre_expiry_spoilage_events={spoilage_observations}; review counts before model use.", "warning"))

    return pd.DataFrame(checks)

