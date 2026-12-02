"""Pandas reshape, validated joins, backward as-of matching, and summaries."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from .exceptions import DataValidationError


class FeatureBuilder:
    ASOF_TOLERANCE = pd.Timedelta("2h")
    MARKDOWN_TOLERANCE = pd.Timedelta("24h")

    def __init__(self, *, project_root: str | Path) -> None:
        self.project_root = Path(project_root)
        self.join_audit: list[dict[str, Any]] = []

    @staticmethod
    def melt_freshretail_train(sample: pd.DataFrame) -> pd.DataFrame:
        """Melt both 24-hour arrays and align on source row and hour."""
        required = {"hours_sale", "hours_stock_status", "discount", "dt", "store_id", "product_id"}
        if missing := required - set(sample.columns):
            raise DataValidationError(f"FreshRetailNet train sample missing columns: {sorted(missing)}")
        frame = sample.copy().reset_index(drop=True)
        frame["_source_row"] = np.arange(len(frame), dtype=np.int64)
        id_vars = [c for c in frame.columns if c not in {"hours_sale", "hours_stock_status"}]

        def wide_array(col: str, prefix: str) -> pd.DataFrame:
            arrays = frame[col].tolist()
            invalid = [i for i, arr in enumerate(arrays) if not hasattr(arr, "__len__") or len(arr) != 24]
            if invalid: raise DataValidationError(f"{col} must contain 24 hourly values; invalid rows={invalid[:5]}")
            wide = frame[id_vars].copy()
            for hour in range(24): wide[f"{prefix}_{hour:02d}"] = [arr[hour] for arr in arrays]
            return wide

        sales_wide, status_wide = wide_array("hours_sale", "sales"), wide_array("hours_stock_status", "status")
        sales_vars, status_vars = ([f"sales_{h:02d}" for h in range(24)], [f"status_{h:02d}" for h in range(24)])
        sales = sales_wide.melt(id_vars=id_vars, value_vars=sales_vars, var_name="hour_name", value_name="normalized_hourly_sale")
        status = status_wide[["_source_row"] + status_vars].melt(id_vars=["_source_row"], value_vars=status_vars,
                                                                var_name="hour_name", value_name="hours_stock_status")
        sales["hour"] = sales.hour_name.str.rsplit("_", n=1).str[-1].astype("int8")
        status["hour"] = status.hour_name.str.rsplit("_", n=1).str[-1].astype("int8")
        result = sales.merge(status[["_source_row", "hour", "hours_stock_status"]], on=["_source_row", "hour"], validate="one_to_one")
        if len(result) != len(frame) * 24: raise DataValidationError("hourly array melt changed the source row/hour count")
        result["markdown_fraction"] = 1 - pd.to_numeric(result["discount"], errors="raise")
        result["stockout_censored"] = result.hours_stock_status.astype("int64").eq(1)
        result["origin"], result["split"] = "real_world_freshretailnet_train", "train"
        return result.drop(columns=["hour_name", "_source_row"])

    def _record(self, name: str, before: int, after: int, unmatched: int, **extra: Any) -> None:
        self.join_audit.append({"join": name, "left_rows": int(before), "output_rows": int(after), "unmatched_rows": int(unmatched), **extra})
        if before != after: raise DataValidationError(f"{name} changed row count {before} -> {after}")

    def _markdown(self, left: pd.DataFrame, markdown: pd.DataFrame) -> pd.DataFrame:
        source = markdown.rename(columns={"decision_ts": "markdown_matched_at"}).sort_values("markdown_matched_at", kind="stable")
        n = len(left)
        out = pd.merge_asof(left.sort_values("decision_ts", kind="stable"), source,
                            left_on="decision_ts", right_on="markdown_matched_at", by=["store_id", "sku_id"],
                            direction="backward", tolerance=self.MARKDOWN_TOLERANCE, allow_exact_matches=True,
                            suffixes=("", "_markdown"))
        future = int((out.markdown_matched_at.notna() & (out.markdown_matched_at > out.decision_ts)).sum())
        self._record("historical_markdown_asof_24h", n, len(out), int(out.markdown_matched_at.isna().sum()), future_matches=future)
        out["markdown_missing_flag"] = out.markdown_matched_at.isna().astype("int8")
        return out

    def _weather(self, left: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
        out = left.copy()
        out["prior_weather_date"] = (out.decision_ts - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
        source = weather.copy()
        source["weather_date_key"] = pd.to_datetime(source.date).dt.strftime("%Y-%m-%d")
        n = len(out)
        out = out.merge(source.drop(columns="date"), left_on=["store_id", "prior_weather_date"],
                        right_on=["store_id", "weather_date_key"], how="left", validate="many_to_one", suffixes=("", "_weather"))
        out = out.drop(columns="weather_date_key")
        self._record("prior_day_weather_many_to_one", n, len(out), int(out.ambient_temp_c.isna().sum()))
        out["weather_missing_flag"] = out.ambient_temp_c.isna().astype("int8")
        return out

    def _sensors(self, left: pd.DataFrame, products: pd.DataFrame, stores: pd.DataFrame, sensors: pd.DataFrame) -> pd.DataFrame:
        keys = ["store_id", "storage_zone", "sku_id"]
        product_scope = products[["sku_id", "storage_zone", "temp_limit_c"]].drop_duplicates()
        scope = stores[["store_id"]].drop_duplicates().merge(product_scope, how="cross")
        zone = (sensors.groupby(["store_id", "storage_zone", "event_ts"], as_index=False)
                .agg(temp_c=("temp_c", "mean"), humidity_pct=("humidity_pct", "mean"), sensor_count=("sensor_id", "nunique")))
        stream = zone.merge(scope, on=["store_id", "storage_zone"], how="inner", validate="many_to_many")
        stream = stream.sort_values(keys + ["event_ts"], kind="stable")
        stream["exposure_increment"] = (stream.temp_c - stream.temp_limit_c).clip(lower=0)
        stream["temp_exposure_degree_hours"] = stream.groupby(keys, sort=False).exposure_increment.cumsum()
        has_lot_start = "received_at" in left.columns
        if has_lot_start:
            left = left.drop(columns=["temp_exposure_degree_hours"], errors="ignore")
            base_stream = stream[keys + ["event_ts", "temp_exposure_degree_hours"]].rename(
                columns={"event_ts": "receipt_sensor_at", "temp_exposure_degree_hours": "exposure_at_receipt"}
            )
            left = pd.merge_asof(
                left.sort_values("received_at", kind="stable"), base_stream.sort_values("receipt_sensor_at", kind="stable"),
                left_on="received_at", right_on="receipt_sensor_at", by=keys, direction="backward", allow_exact_matches=False,
            )
        latest = stream[keys + ["event_ts"]].rename(columns={"event_ts": "latest_sensor_at"})
        out = pd.merge_asof(left.sort_values("decision_ts", kind="stable"), latest.sort_values("latest_sensor_at", kind="stable"),
                            left_on="decision_ts", right_on="latest_sensor_at", by=keys, direction="backward", allow_exact_matches=True)
        out["sensor_age_hours"] = (out.decision_ts - out.latest_sensor_at).dt.total_seconds() / 3600
        current = stream[keys + ["event_ts", "temp_c", "humidity_pct", "sensor_count", "temp_exposure_degree_hours"]].rename(columns={"event_ts": "sensor_matched_at"})
        n = len(out)
        out = pd.merge_asof(out.sort_values("decision_ts", kind="stable"), current.sort_values("sensor_matched_at", kind="stable"),
                            left_on="decision_ts", right_on="sensor_matched_at", by=keys, direction="backward",
                            tolerance=self.ASOF_TOLERANCE, allow_exact_matches=True)
        if has_lot_start:
            out["temp_exposure_degree_hours"] = (
                out["temp_exposure_degree_hours"].fillna(0) - out["exposure_at_receipt"].fillna(0)
            ).clip(lower=0)
            out = out.drop(columns=["receipt_sensor_at", "exposure_at_receipt"])
        else:
            out = out.rename(columns={"temp_exposure_degree_hours": "zone_cumulative_exposure_degree_hours"})
        future = int((out.sensor_matched_at.notna() & (out.sensor_matched_at > out.decision_ts)).sum())
        out["sensor_missing_flag"] = out.latest_sensor_at.isna().astype("int8")
        out["sensor_stale_flag"] = out.sensor_age_hours.gt(2).fillna(True).astype("int8")
        out["sensor_value_missing_flag"] = out.sensor_matched_at.isna().astype("int8")
        self._record("sensors_by_store_zone_sku_asof_2h", n, len(out), int(out.sensor_matched_at.isna().sum()),
                     future_matches=future, stale_rows=int(out.sensor_stale_flag.sum()),
                     missing_history_rows=int(out.sensor_missing_flag.sum()))
        return out

    def _footfall(self, left: pd.DataFrame, footfall: pd.DataFrame) -> pd.DataFrame:
        source = footfall[["store_id", "hour_ts", "customer_count"]].copy()
        source["footfall_interval_end"] = source.hour_ts + pd.Timedelta(hours=1)
        source = source.drop(columns="hour_ts")
        n = len(left)
        out = pd.merge_asof(left.sort_values("decision_ts", kind="stable"), source.sort_values("footfall_interval_end", kind="stable"),
                            left_on="decision_ts", right_on="footfall_interval_end", by="store_id", direction="backward",
                            tolerance=self.ASOF_TOLERANCE, allow_exact_matches=True)
        future = int((out.footfall_interval_end.notna() & (out.footfall_interval_end > out.decision_ts)).sum())
        self._record("completed_footfall_interval_asof_2h", n, len(out), int(out.footfall_interval_end.isna().sum()), future_matches=future)
        out["footfall_missing_flag"] = out.customer_count.isna().astype("int8")
        return out

    def build(self, *, snapshots: pd.DataFrame, products: pd.DataFrame, lots: pd.DataFrame, stores: pd.DataFrame,
              markdown: pd.DataFrame, weather: pd.DataFrame, sensors: pd.DataFrame, footfall: pd.DataFrame,
              pos: pd.DataFrame, features_inference: pd.DataFrame, demand_inference: pd.DataFrame,
              lot_labels_source: pd.DataFrame, demand_labels_source: pd.DataFrame, freshretail_train: pd.DataFrame,
              reconciliation: pd.DataFrame, events: pd.DataFrame) -> dict[str, pd.DataFrame]:
        self.join_audit = []
        n = len(snapshots)
        enriched = snapshots.merge(lots, on=["lot_id", "store_id", "sku_id"], how="left", validate="many_to_one", suffixes=("", "_lot"))
        self._record("snapshot_to_lot_master", n, len(enriched), int(enriched.expiry_at.isna().sum()))
        enriched = enriched.merge(products, on="sku_id", how="left", validate="many_to_one", suffixes=("", "_product"))
        self._record("snapshot_to_products", n, len(enriched), int(enriched.category.isna().sum()))
        enriched = enriched.merge(stores, on="store_id", how="left", validate="many_to_one", suffixes=("", "_store"))
        self._record("snapshot_to_stores", n, len(enriched), int(enriched.store_name.isna().sum()))
        enriched = enriched.assign(
            remaining_hours=lambda d: (d.expiry_at - d.decision_ts).dt.total_seconds() / 3600,
            product_age_hours=lambda d: (d.decision_ts - d.received_at).dt.total_seconds() / 3600,
            expired_flag=lambda d: d.remaining_hours.le(0).astype("int8"),
        )
        enriched = self._markdown(enriched, markdown)
        enriched = self._weather(enriched, weather)
        enriched = self._sensors(enriched, products, stores, sensors)
        enriched = self._footfall(enriched, footfall)
        enriched = enriched.sort_values(["store_id", "sku_id", "lot_id", "decision_ts"], kind="stable").reset_index(drop=True)
        keys = ["store_id", "sku_id", "lot_id", "decision_ts"]
        inherited = [c for c in features_inference.columns if c not in keys + ["origin", "split"]]
        phase2 = features_inference[keys + inherited].rename(columns={c: f"phase2_{c}" for c in inherited})
        n = len(enriched)
        enriched = enriched.merge(phase2, on=keys, how="left", validate="one_to_one")
        self._record("inference_features_one_to_one", n, len(enriched), int(enriched.phase2_stock_qty.isna().sum()))
        joined_features = enriched.copy()

        demand = demand_inference.copy()
        n = len(demand)
        demand = demand.merge(products, on="sku_id", how="left", validate="many_to_one", suffixes=("", "_product"))
        self._record("demand_to_products", n, len(demand), int(demand.category.isna().sum()))
        demand = demand.merge(stores, on="store_id", how="left", validate="many_to_one", suffixes=("", "_store"))
        self._record("demand_to_stores", n, len(demand), int(demand.store_name.isna().sum()))
        demand = self._markdown(demand, markdown)
        demand = self._weather(demand, weather)
        demand = self._sensors(demand, products, stores, sensors)
        demand = self._footfall(demand, footfall)
        hourly_pos = (pos.assign(interval_ts=pos.event_ts.dt.floor("h"))
                      .groupby(["store_id", "sku_id", "interval_ts"], as_index=False)
                      .agg(observed_sales_units=("qty_sold", "sum"), observed_revenue_inr=("revenue_inr", "sum")))
        n = len(demand)
        demand = demand.merge(hourly_pos, left_on=["store_id", "sku_id", "decision_ts"],
                              right_on=["store_id", "sku_id", "interval_ts"], how="left", validate="one_to_one")
        self._record("demand_to_hourly_pos", n, len(demand), int(demand.interval_ts.isna().sum()))
        demand[["observed_sales_units", "observed_revenue_inr"]] = demand[["observed_sales_units", "observed_revenue_inr"]].fillna(0)
        demand = demand.sort_values(["store_id", "sku_id", "decision_ts"], kind="stable").reset_index(drop=True)
        sales = demand.groupby(["store_id", "sku_id"], sort=False).observed_sales_units
        demand["derived_lag_sales_1h"] = sales.shift(1).fillna(0)
        demand["derived_lag_sales_24h"] = sales.shift(24).fillna(0)
        demand["derived_rolling_mean_sales_7d"] = sales.transform(lambda s: s.shift(1).rolling(168, min_periods=1).mean()).fillna(0)
        demand["rolling_window_excludes_current"] = True
        demand = demand.drop(columns=["interval_ts", "observed_sales_units", "observed_revenue_inr"])
        target_cols = {"demand_target", "sales_target", "lost_demand_target", "stockout_target", "spoilage_target", "expired_target", "quarantine_disposal_target", "target_window_hours"}
        demand_features = demand.drop(columns=[c for c in target_cols if c in demand.columns])

        hourly_sales = self.melt_freshretail_train(freshretail_train)
        lot_cols = [c for c in ["store_id", "sku_id", "lot_id", "decision_ts", "demand_target", "spoilage_target", "expired_target", "quarantine_disposal_target", "target_window_hours", "split", "origin"] if c in lot_labels_source]
        demand_cols = [c for c in ["store_id", "sku_id", "decision_ts", "demand_target", "sales_target", "lost_demand_target", "stockout_target", "target_window_hours", "split", "origin"] if c in demand_labels_source]
        store_summary, product_summary, category_summary, daily_summary = self._summaries(stores, products, pos, events, enriched)
        return {"inventory_snapshot": enriched, "hourly_sales_long": hourly_sales, "joined_features": joined_features,
                "demand_features": demand_features, "lot_labels": lot_labels_source[lot_cols].copy(),
                "demand_labels": demand_labels_source[demand_cols].copy(), "store_summary": store_summary,
                "product_summary": product_summary, "category_summary": category_summary, "daily_summary": daily_summary}

    @staticmethod
    def _summaries(stores: pd.DataFrame, products: pd.DataFrame, pos: pd.DataFrame,
                   events: pd.DataFrame, snapshots: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
        sales_store = pos.groupby("store_id", as_index=False).agg(sales_rows=("event_id", "nunique"), units_sold=("qty_sold", "sum"), revenue_inr=("revenue_inr", "sum"), avg_markdown_fraction=("markdown_fraction", "mean"))
        waste = events.loc[events.event_type.isin(["SPOILAGE", "EXPIRY", "DISPOSAL"])]
        waste_store = waste.groupby("store_id", as_index=False).agg(physical_waste_units=("qty", "sum"))
        receipts_store = events.loc[events.event_type.eq("RECEIPT")].groupby("store_id", as_index=False).agg(receipt_units=("qty", "sum"))
        latest_times = snapshots.groupby("store_id").decision_ts.max().rename("latest_ts").reset_index()
        latest_inventory = snapshots.merge(latest_times, on="store_id", validate="many_to_one")
        latest_inventory = latest_inventory.loc[latest_inventory.decision_ts.eq(latest_inventory.latest_ts)].groupby("store_id", as_index=False).agg(final_snapshot_physical_qty=("physical_qty", "sum"))
        temp_store = snapshots.groupby("store_id", as_index=False).agg(mean_temp_exposure_degree_hours=("temp_exposure_degree_hours", "mean"), max_temp_exposure_degree_hours=("temp_exposure_degree_hours", "max"))
        store_summary = stores[["store_id", "store_name", "store_size"]].merge(sales_store, on="store_id", how="left", validate="one_to_one").merge(waste_store, on="store_id", how="left", validate="one_to_one").merge(receipts_store, on="store_id", how="left", validate="one_to_one").merge(latest_inventory, on="store_id", how="left", validate="one_to_one").merge(temp_store, on="store_id", how="left", validate="one_to_one").fillna(0)
        sales_sku = pos.groupby("sku_id", as_index=False).agg(units_sold=("qty_sold", "sum"), revenue_inr=("revenue_inr", "sum"), sales_rows=("event_id", "nunique"), avg_markdown_fraction=("markdown_fraction", "mean"))
        waste_sku = waste.groupby("sku_id", as_index=False).agg(physical_waste_units=("qty", "sum"))
        receipt_sku = events.loc[events.event_type.eq("RECEIPT")].groupby("sku_id", as_index=False).agg(receipt_units=("qty", "sum"))
        inventory_sku = snapshots.groupby("sku_id", as_index=False).agg(mean_snapshot_physical_qty=("physical_qty", "mean"), max_temp_exposure_degree_hours=("temp_exposure_degree_hours", "max"))
        product_summary = products[["sku_id", "name", "category", "storage_zone"]].merge(sales_sku, on="sku_id", how="left", validate="one_to_one").merge(waste_sku, on="sku_id", how="left", validate="one_to_one").merge(receipt_sku, on="sku_id", how="left", validate="one_to_one").merge(inventory_sku, on="sku_id", how="left", validate="one_to_one").fillna(0)
        category = product_summary.groupby("category", as_index=False).agg(units_sold=("units_sold", "sum"), revenue_inr=("revenue_inr", "sum"), physical_waste_units=("physical_waste_units", "sum"), receipt_units=("receipt_units", "sum"))
        daily = pos.assign(sales_date=pos.event_ts.dt.strftime("%Y-%m-%d")).groupby(["sales_date", "store_id"], as_index=False).agg(units_sold=("qty_sold", "sum"), revenue_inr=("revenue_inr", "sum"), avg_markdown_fraction=("markdown_fraction", "mean"))
        return store_summary, product_summary, category, daily
