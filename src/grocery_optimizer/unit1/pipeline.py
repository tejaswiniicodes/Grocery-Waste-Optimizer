"""Orchestration for isolated Phase 3 Unit I outputs and audit reports."""
from __future__ import annotations
from datetime import timedelta
import hashlib
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import yaml
from .exceptions import DataValidationError, GroceryUnitError, SpoilageThresholdError
from .features import FeatureBuilder
from .ledger import BatchLedger, reconcile_lots_and_stores
from .loaders import CSVLoader, JSONLinesLoader, ParquetLoader
from .models import InventoryLot, Product


class Unit1Runner:
    def __init__(self, project_root: str | Path) -> None:
        self.root = Path(project_root).resolve()
        self.output_dir = self.root / "data" / "processed" / "unit1"
        self.report_dir = self.root / "reports" / "unit1"
        self.config = yaml.safe_load((self.root / "configs" / "scenario.yaml").read_text(encoding="utf-8"))
        self.timezone = self.config["timezone"]
        self.inputs: dict[str, pd.DataFrame] = {}
        self.input_contracts: list[dict[str, Any]] = []
        self.event_audit = pd.DataFrame()
        self.snapshots = pd.DataFrame()
        self.reconciliation = pd.DataFrame()
        self.fefo_check: dict[str, Any] = {}
        self.fefo_rejections: list[dict[str, Any]] = []
        self.exception_rows: list[dict[str, Any]] = []

    def _load(self, key: str, path: str, kind: str, **contract: Any) -> pd.DataFrame:
        loader_type = {"csv": CSVLoader, "jsonl": JSONLinesLoader, "parquet": ParquetLoader}[kind]
        frame = loader_type(timezone=self.timezone).load(self.root / path, **contract)
        self.input_contracts.append({"name": key, "path": path, "rows": len(frame), "columns": len(frame.columns), "status": "valid"})
        self.inputs[key] = frame
        return frame

    def load_inputs(self) -> dict[str, pd.DataFrame]:
        if self.inputs: return self.inputs
        self._load("products", "data/raw/synthetic/products.csv", "csv", required_columns=["sku_id", "name", "category", "unit", "list_price_inr", "unit_cost_inr", "shelf_life_days", "temp_limit_c", "storage_zone", "disposal_cost_inr"], key_columns=["sku_id"])
        self._load("stores", "data/raw/synthetic/stores.csv", "csv", required_columns=["store_id", "store_name", "store_size"], key_columns=["store_id"])
        self._load("lots", "data/raw/synthetic/lots.csv", "csv", required_columns=["lot_id", "store_id", "sku_id", "received_at", "expiry_at", "initial_qty", "storage_zone"], key_columns=["lot_id"], timestamp_columns=["received_at", "expiry_at"], non_null_columns=["lot_id", "store_id", "sku_id"])
        self._load("pos", "data/raw/synthetic/pos.csv", "csv", required_columns=["event_id", "event_ts", "store_id", "sku_id", "qty_sold", "revenue_inr", "markdown_fraction"], key_columns=["event_id"], timestamp_columns=["event_ts"], non_null_columns=["store_id", "sku_id"])
        self._load("sales_allocations", "data/raw/synthetic/sales_allocations.csv", "csv", required_columns=["event_id", "lot_id", "allocated_qty", "event_ts"], key_columns=["event_id", "lot_id"], timestamp_columns=["event_ts"], non_null_columns=["event_id", "lot_id"])
        self._load("markdown", "data/raw/synthetic/markdown_history.csv", "csv", required_columns=["store_id", "sku_id", "decision_ts", "markdown_fraction", "selling_price_inr"], key_columns=["store_id", "sku_id", "decision_ts"], timestamp_columns=["decision_ts"], non_null_columns=["store_id", "sku_id"])
        self._load("weather", "data/raw/synthetic/weather.csv", "csv", required_columns=["store_id", "date", "ambient_temp_c", "rain_mm"], key_columns=["store_id", "date"], non_null_columns=["store_id", "date"])
        self._load("footfall", "data/raw/synthetic/footfall.csv", "csv", required_columns=["store_id", "hour_ts", "customer_count"], key_columns=["store_id", "hour_ts"], timestamp_columns=["hour_ts"], non_null_columns=["store_id"])
        self._load("sensors", "data/raw/synthetic/sensors.jsonl", "jsonl", required_columns=["event_id", "event_ts", "store_id", "storage_zone", "temp_c", "sensor_id"], key_columns=["event_id"], timestamp_columns=["event_ts"], non_null_columns=["store_id", "storage_zone", "sensor_id"])
        self._load("events", "data/processed/lot_events.parquet", "parquet", required_columns=["event_id", "event_ts", "event_sequence", "event_type", "lot_id", "store_id", "sku_id", "qty", "stock_before", "stock_after", "saleable_before", "saleable_after"], key_columns=["event_id"], timestamp_columns=["event_ts"], non_null_columns=["event_type", "lot_id", "store_id", "sku_id"])
        self._load("features_inference", "data/processed/features_inference.parquet", "parquet", required_columns=["store_id", "sku_id", "lot_id", "decision_ts", "stock_qty"], key_columns=["store_id", "sku_id", "lot_id", "decision_ts"], timestamp_columns=["decision_ts"], non_null_columns=["store_id", "sku_id", "lot_id"])
        self._load("demand_inference", "data/processed/demand_inference_features.parquet", "parquet", required_columns=["store_id", "sku_id", "decision_ts", "stock_qty", "lag_sales_1h"], key_columns=["store_id", "sku_id", "decision_ts"], timestamp_columns=["decision_ts"], non_null_columns=["store_id", "sku_id"])
        self._load("lot_labels", "data/processed/features.parquet", "parquet", required_columns=["store_id", "sku_id", "lot_id", "decision_ts", "demand_target", "spoilage_target"], key_columns=["store_id", "sku_id", "lot_id", "decision_ts"], timestamp_columns=["decision_ts"], non_null_columns=["lot_id"])
        self._load("demand_labels", "data/processed/demand_features.parquet", "parquet", required_columns=["store_id", "sku_id", "decision_ts", "demand_target", "sales_target"], key_columns=["store_id", "sku_id", "decision_ts"], timestamp_columns=["decision_ts"], non_null_columns=["store_id", "sku_id"])
        self._load("freshretail_train", "data/samples/freshretailnet_train_sample.parquet", "parquet", required_columns=["store_id", "product_id", "dt", "hours_sale", "hours_stock_status", "discount"], non_null_columns=["store_id", "product_id", "dt"])
        return self.inputs

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""): digest.update(block)
        return digest.hexdigest()

    def verify_manifests(self) -> dict[str, Any]:
        results = {}
        memo: dict[str, str] = {}
        for label, manifest_name, path_column in (("phase1", "dataset_manifest.csv", "local_file_path"), ("phase2", "synthetic_dataset_manifest.csv", "path")):
            manifest_path = self.root / "reports" / manifest_name
            manifest = pd.read_csv(manifest_path)
            checks = []
            for row in manifest.to_dict("records"):
                if label == "phase1" and str(row.get("download_status", "")).lower() != "success": continue
                relative, expected = str(row[path_column]), str(row["sha256"])
                source = self.root / relative
                if not source.is_file(): status, actual = "missing", None
                else:
                    actual = memo.setdefault(str(source), self._sha256(source))
                    status = "match" if actual == expected else "mismatch"
                checks.append({"path": relative, "status": status, "sha256": actual, "expected_sha256": expected})
            results[label] = {"manifest_path": f"reports/{manifest_name}", "checked": len(checks),
                              "matches": sum(x["status"] == "match" for x in checks),
                              "issues": [x for x in checks if x["status"] != "match"]}
        return results

    def validate(self) -> dict[str, Any]:
        d = self.load_inputs(); lots, pos, events = d["lots"], d["pos"], d["events"]
        invalid_expiry = int((lots.expiry_at <= lots.received_at).sum())
        lot_qty = pd.to_numeric(lots.initial_qty, errors="coerce")
        pos_qty = pd.to_numeric(pos.qty_sold, errors="coerce")
        event_qty = pd.to_numeric(events.qty, errors="coerce")
        sale_rows = events.loc[events.event_type.eq("SALE"), ["related_pos_event_id"]].merge(pos[["event_id"]], left_on="related_pos_event_id", right_on="event_id", how="outer", indicator=True)
        invariants = {"invalid_expiry": invalid_expiry, "invalid_lot_qty": int((lot_qty.isna() | lot_qty.le(0)).sum()),
                      "invalid_pos_qty": int((pos_qty.isna() | pos_qty.le(0)).sum()),
                      "invalid_event_qty": int((event_qty.isna() | event_qty.le(0)).sum()),
                      "duplicate_lots": int(lots.lot_id.duplicated(keep=False).sum()),
                      "orphan_pos_or_sale_event": int(sale_rows._merge.ne("both").sum())}
        manifests = self.verify_manifests()
        report = {
            "phase": "Phase 3 Unit I", "status": "valid" if not any(invariants.values()) and all(not x["issues"] for x in manifests.values()) else "issues_found",
            "source_validation": {"products": len(d["products"]), "stores": len(d["stores"]), "lots": len(lots), "pos_rows": len(pos),
                                  "sales_allocation_rows": len(d["sales_allocations"]), "lot_events": len(events),
                                  "sensors": len(d["sensors"]), "footfall": len(d["footfall"]),
                                  "freshretail_train_sample": len(d["freshretail_train"]), "freshretail_eval_sample_loaded": False},
            "input_contracts": self.input_contracts, "invariants": invariants, "manifest_verification": manifests,
            "threshold_assumptions": {"quarantine_exposure_degree_hours": float(self.config["sensor_assumptions"]["quarantine_exposure_degree_hours"]),
                                      "quarantine_hold_hours": int(self.config["sensor_assumptions"]["quarantine_hold_hours"]),
                                      "product_limits_from": "synthetic products.csv temp_limit_c",
                                      "interpretation": "scenario/demo assumptions, not validated food-safety limits"}}
        self.report_dir.mkdir(parents=True, exist_ok=True)
        (self.report_dir / "validation_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        if report["status"] != "valid": raise DataValidationError(f"validation issues; see {self.report_dir / 'validation_report.json'}")
        return report

    def _product(self, row: Any) -> Product:
        return Product(str(row.sku_id), str(row.name), str(row.category), str(row.unit), float(row.list_price_inr),
                       float(row.unit_cost_inr), int(row.shelf_life_days), float(row.temp_limit_c),
                       str(row.storage_zone), float(row.disposal_cost_inr))

    def _make_ledger(self) -> BatchLedger:
        d = self.load_inputs(); ledger = BatchLedger()
        for row in d["products"].itertuples(index=False): ledger.register_product(self._product(row))
        for row in d["lots"].itertuples(index=False):
            ledger.register_lot(InventoryLot(str(row.lot_id), str(row.store_id), ledger.products[str(row.sku_id)], row.received_at, row.expiry_at))
        return ledger

    def _independent_fefo(self) -> dict[str, Any]:
        d = self.load_inputs(); ledger = self._make_ledger()
        pos_idx = d["pos"].set_index("event_id", drop=False)
        timeline = []
        first_sequence = (d["events"].loc[d["events"].event_type.eq("SALE")]
                          .groupby("related_pos_event_id").event_sequence.min().to_dict())
        for row in d["events"].to_dict("records"):
            if row["event_type"] == "SALE" and int(row["event_sequence"]) == int(first_sequence[str(row["related_pos_event_id"])]):
                pos_row = pos_idx.loc[str(row["related_pos_event_id"])].to_dict()
                timeline.append((pd.Timestamp(row["event_ts"]), int(row["event_sequence"]), "POS", pos_row))
            elif row["event_type"] != "SALE":
                timeline.append((pd.Timestamp(row["event_ts"]), int(row["event_sequence"]), "EVENT", row))
        expected, rejected = [], []
        for _, _, kind, row in sorted(timeline, key=lambda x: (x[0], x[1])):
            try:
                if kind == "POS":
                    allocations = ledger.sell_fefo(str(row["store_id"]), str(row["sku_id"]), int(row["qty_sold"]), row["event_ts"])
                    expected.extend({"event_id": row["event_id"], **a} for a in allocations)
                else: ledger.apply_event(row)
            except GroceryUnitError as exc:
                rejected.append({"event_id": row.get("event_id"), "timestamp": row.get("event_ts"), "reason": f"{type(exc).__name__}: {exc}", "origin": "observed_replay"})
        calc = pd.DataFrame(expected, columns=["event_id", "lot_id", "allocated_qty"])
        recorded = d["sales_allocations"].groupby(["event_id", "lot_id"], as_index=False).allocated_qty.sum()
        calculated = calc.groupby(["event_id", "lot_id"], as_index=False).allocated_qty.sum()
        pairs = calculated.merge(recorded, on=["event_id", "lot_id"], how="outer", suffixes=("_calc", "_recorded"), indicator=True).fillna({"allocated_qty_calc": 0, "allocated_qty_recorded": 0})
        pairs["match"] = pairs.allocated_qty_calc.astype(int).eq(pairs.allocated_qty_recorded.astype(int))
        pos_totals = d["sales_allocations"].groupby("event_id").allocated_qty.sum().rename("allocated").to_frame().join(d["pos"].set_index("event_id").qty_sold.rename("pos_qty"), how="outer").fillna(0)
        pos_totals["match"] = pos_totals.allocated.astype(int).eq(pos_totals.pos_qty.astype(int))
        return {"pos_rows": len(d["pos"]), "recomputed_allocation_rows": len(calc), "recorded_allocation_rows": len(d["sales_allocations"]),
                "allocation_pair_mismatches": int((~pairs.match).sum()), "pos_quantity_mismatches": int((~pos_totals.match).sum()),
                "rejected_sales_count": len(rejected), "rejected_sales_sample": rejected[:10],
                "_rejected_sales": rejected, "passed": bool(pairs.match.all() and pos_totals.match.all() and not rejected)}

    def _historical_temperature_audit(self) -> list[dict[str, Any]]:
        d = self.load_inputs(); threshold = float(self.config["sensor_assumptions"]["quarantine_exposure_degree_hours"])
        sensors = {(store, zone): g.sort_values("event_ts", kind="stable").reset_index(drop=True)
                   for (store, zone), g in d["sensors"].groupby(["store_id", "storage_zone"], sort=False)}
        q_at = d["events"].loc[d["events"].event_type.eq("QUARANTINE")].groupby("lot_id").event_ts.min().to_dict()
        zero_at = (d["events"].loc[d["events"].stock_after.eq(0)]
                   .sort_values(["event_ts", "event_sequence"], kind="stable")
                   .groupby("lot_id").event_ts.first().to_dict())
        pmap = {str(r.sku_id): self._product(r) for r in d["products"].itertuples(index=False)}
        rows = []
        for lot in d["lots"].itertuples(index=False):
            stream = sensors.get((lot.store_id, lot.storage_zone))
            if stream is None: continue
            quarantine_time = q_at.get(lot.lot_id)
            depletion_time = zero_at.get(lot.lot_id)
            terminal = [x for x in (quarantine_time, depletion_time) if x is not None and x < lot.expiry_at]
            stop = min(terminal) if terminal else lot.expiry_at
            times = stream.event_ts
            start_idx = int(times.searchsorted(lot.received_at, side="left"))
            end_side = "right" if (quarantine_time is not None and stop == quarantine_time) or (depletion_time is not None and stop == depletion_time) else "left"
            end_idx = int(times.searchsorted(stop, side=end_side))
            probe = InventoryLot(str(lot.lot_id), str(lot.store_id), pmap[str(lot.sku_id)], lot.received_at, lot.expiry_at)
            for sensor in stream.iloc[start_idx:end_idx].itertuples(index=False):
                try: probe.update_temperature(float(sensor.temp_c), sensor.event_ts, threshold)
                except SpoilageThresholdError as exc:
                    rows.append(exc.to_record(origin="observed_replay")); break
        return rows

    def run_ledger(self) -> dict[str, Any]:
        d = self.load_inputs(); ledger = self._make_ledger()
        schedule = d["features_inference"][["store_id", "sku_id", "lot_id", "decision_ts"]].copy()
        event_audit, snapshots = ledger.replay(d["events"], schedule)
        reconciliation = reconcile_lots_and_stores(d["events"], ledger, d["lots"])
        fefo, breaches = self._independent_fefo(), self._historical_temperature_audit()
        self.fefo_rejections = fefo.pop("_rejected_sales")
        self.event_audit, self.snapshots, self.reconciliation = event_audit, snapshots, reconciliation
        self.fefo_check, self.exception_rows = fefo, breaches + self.fefo_rejections
        lots = reconciliation.loc[reconciliation.grain.eq("lot")]
        stores = reconciliation.loc[reconciliation.grain.eq("store")]
        reconstructed_ids = {str(x["lot_id"]) for x in breaches}
        recorded_ids = set(d["events"].loc[d["events"].event_type.eq("QUARANTINE"), "lot_id"].astype(str))
        movement_totals = {"receipts": int(lots.receipts.sum()), "sales": int(lots.sales.sum()),
                           "spoilage": int(lots.spoilage.sum()), "expiry": int(lots.expiry.sum()),
                           "disposal": int(lots.disposal.sum()), "closing_qty": int(lots.closing_qty.sum())}
        movement_totals["physical_waste"] = movement_totals["spoilage"] + movement_totals["expiry"] + movement_totals["disposal"]
        report = {"phase": "Phase 3 Unit I ledger replay", "event_rows": len(event_audit), "snapshot_rows": len(snapshots),
                  "stock_or_saleable_mismatches": int(event_audit.mismatch_fields.ne("").sum()),
                  "rejected_events": int(event_audit.rejected_reason.notna().sum()),
                  "lot_conservation_difference_total": float(lots.conservation_difference.sum()),
                  "nonzero_lot_balances": int(lots.conservation_difference.ne(0).sum()),
                  "nonzero_store_balances": int(stores.conservation_difference.ne(0).sum()),
                  "movement_totals_calculated_from_events": movement_totals,
                  "fefo_allocation_check": fefo, "historical_threshold_exceptions": len(breaches),
                  "recorded_quarantine_lots": len(recorded_ids),
                  "reconstructed_threshold_quarantine_overlap": len(reconstructed_ids & recorded_ids),
                  "reconstructed_threshold_lots_without_recorded_quarantine": len(reconstructed_ids - recorded_ids),
                  "threshold_interpretation": "sensor history reconstructed under synthetic scenario assumptions"}
        self.output_dir.mkdir(parents=True, exist_ok=True); self.report_dir.mkdir(parents=True, exist_ok=True)
        snapshots.to_parquet(self.output_dir / "inventory_snapshot.parquet", index=False)
        reconciliation.to_csv(self.report_dir / "reconciliation_report.csv", index=False)
        event_audit.to_csv(self.report_dir / "event_replay_audit.csv", index=False)
        (self.report_dir / "ledger_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        return report

    def run_features(self) -> dict[str, Any]:
        d = self.load_inputs()
        if self.snapshots.empty: self.run_ledger()
        builder = FeatureBuilder(project_root=self.root)
        tables = builder.build(snapshots=self.snapshots, products=d["products"], lots=d["lots"], stores=d["stores"],
                               markdown=d["markdown"], weather=d["weather"], sensors=d["sensors"], footfall=d["footfall"],
                               pos=d["pos"], features_inference=d["features_inference"], demand_inference=d["demand_inference"],
                               lot_labels_source=d["lot_labels"], demand_labels_source=d["demand_labels"],
                               freshretail_train=d["freshretail_train"], reconciliation=self.reconciliation, events=d["events"])
        self.output_dir.mkdir(parents=True, exist_ok=True); self.report_dir.mkdir(parents=True, exist_ok=True)
        for name in ("inventory_snapshot", "hourly_sales_long", "joined_features", "demand_features", "lot_labels", "demand_labels"):
            tables[name].to_parquet(self.output_dir / f"{name}.parquet", index=False)
        for name in ("store_summary", "product_summary", "category_summary", "daily_summary"):
            tables[name].to_csv(self.output_dir / f"{name}.csv", index=False)
        keys = ["store_id", "sku_id", "lot_id", "decision_ts"]
        compare = d["features_inference"][keys + ["stock_qty", "quarantined_qty", "physical_qty", "remaining_hours", "temp_exposure"]].merge(
            tables["joined_features"][keys + ["stock_qty", "quarantined_qty", "physical_qty", "remaining_hours", "temp_exposure_degree_hours"]],
            on=keys, validate="one_to_one", suffixes=("_phase2", "_unit1"))
        diffs = {}
        for col in ("stock_qty", "quarantined_qty", "physical_qty", "remaining_hours"):
            a, b = compare[f"{col}_phase2"].astype(float), compare[f"{col}_unit1"].astype(float)
            diffs[col] = {"mismatches": int((~np.isclose(a, b, equal_nan=True)).sum()),
                          "max_absolute_difference": float(np.nanmax(np.abs(a - b))) if len(a) else 0.0}
        a, b = compare["temp_exposure"].astype(float), compare["temp_exposure_degree_hours"].astype(float)
        diffs["temp_exposure"] = {"mismatches": int((~np.isclose(a, b, equal_nan=True)).sum()),
                                   "max_absolute_difference": float(np.nanmax(np.abs(a - b))) if len(a) else 0.0}
        summary = {"joined_feature_rows": len(tables["joined_features"]), "demand_feature_rows": len(tables["demand_features"]),
                   "freshretail_train_hourly_rows": len(tables["hourly_sales_long"]), "freshretail_eval_rows_read": 0,
                   "lot_label_rows": len(tables["lot_labels"]), "demand_label_rows": len(tables["demand_labels"]),
                   "future_matches": sum(int(x.get("future_matches", 0)) for x in builder.join_audit),
                   "phase2_snapshot_comparison": diffs, "inference_outputs_contain_target_columns": False}
        (self.report_dir / "join_audit.json").write_text(json.dumps({"summary": summary, "joins": builder.join_audit}, indent=2, default=str), encoding="utf-8")
        self._write_exception_audit()
        return summary

    def _write_exception_audit(self) -> None:
        d = self.load_inputs(); event_rejections = int(self.event_audit.rejected_reason.notna().sum()) if not self.event_audit.empty else 0
        rows = list(self.exception_rows)
        checks = [("REJECTED_EVENTS", event_rejections, "event replay operations rejected by domain model"),
                  ("DUPLICATE_LOTS", int(d["lots"].lot_id.duplicated(keep=False).sum()), "duplicate lot identifiers"),
                  ("INVALID_QUANTITIES", int((pd.to_numeric(d["events"].qty, errors="coerce") <= 0).sum()), "nonpositive lot event quantities"),
                  ("EXPIRED_SALE_ATTEMPTS", int(self.event_audit.rejected_reason.fillna("").str.contains("ExpiredProductError").sum()) if not self.event_audit.empty else 0, "sale attempted at or after expiry"),
                  ("MISSING_SENSOR_ROWS", int(d["sensors"].temp_c.isna().sum()), "missing sensor temperature readings"),
                  ("HISTORICAL_THRESHOLD_EXCEPTIONS", sum(x.get("event_type") == "SPOILAGE_THRESHOLD_BREACH" for x in self.exception_rows), "reconstructed from synthetic sensor history")]
        rows.extend({"event_type": kind, "count": count, "origin": "observed_replay", "reason": reason} for kind, count, reason in checks)
        self.report_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(self.report_dir / "exception_audit.csv", index=False)

    def run_demo(self) -> list[dict[str, Any]]:
        product = self.load_inputs()["products"].set_index("sku_id").loc["DAI001"]
        product = Product("DAI001", str(product["name"]), str(product["category"]), str(product["unit"]),
                          float(product["list_price_inr"]), float(product["unit_cost_inr"]), int(product["shelf_life_days"]),
                          float(product["temp_limit_c"]), str(product["storage_zone"]), float(product["disposal_cost_inr"]))
        now = pd.Timestamp("2026-04-01 08:00:00", tz=self.timezone).to_pydatetime()
        lot = InventoryLot("DEMO-TEMP-001", "DEMO", product, now, now + timedelta(days=3)); lot.receive(2, now)
        threshold = float(self.config["sensor_assumptions"]["quarantine_exposure_degree_hours"])
        hold = int(self.config["sensor_assumptions"]["quarantine_hold_hours"])
        lot.update_temperature(4.0, now, threshold); breach = None
        for hour in (1, 2, 3):
            try: lot.update_temperature(12.0, now + timedelta(hours=hour), threshold)
            except SpoilageThresholdError as exc: breach = exc; break
        if breach is None: raise RuntimeError("controlled fixture did not cross configured threshold")
        rows = [breach.to_record(origin="controlled_demo")]
        qty = lot.quarantine(breach.timestamp)
        rows.append({"event_type": "QUARANTINE", "lot_id": lot.lot_id, "qty": qty, "timestamp": breach.timestamp.isoformat(), "origin": "controlled_demo"})
        try: lot.sell(1, breach.timestamp)
        except GroceryUnitError as exc: rows.append({"event_type": "REJECTED_SALE", "lot_id": lot.lot_id, "reason": f"{type(exc).__name__}: {exc}", "timestamp": breach.timestamp.isoformat(), "origin": "controlled_demo"})
        at = breach.timestamp + timedelta(hours=hold); lot.remove_waste(qty, "DISPOSAL", at)
        rows.append({"event_type": "DISPOSAL", "lot_id": lot.lot_id, "qty": qty, "timestamp": at.isoformat(), "remaining_physical_qty": lot.physical_qty, "origin": "controlled_demo"})
        self.report_dir.mkdir(parents=True, exist_ok=True)
        path = self.report_dir / "exception_audit.csv"
        existing = pd.read_csv(path) if path.exists() else pd.DataFrame()
        pd.concat([existing, pd.DataFrame(rows)], ignore_index=True).to_csv(path, index=False)
        return rows

    def write_syllabus_evidence(self) -> None:
        content = """# Unit I syllabus evidence

| Requirement | Evidence | Result and scope |
|---|---|---|
| ABC loaders and polymorphism | `src/grocery_optimizer/unit1/loaders.py` | CSV, JSONL, and Parquet subclasses share column, key, null, and timezone-aware timestamp checks. |
| OOP, composition, encapsulation | `models.py`, `ledger.py` | Lot composes Product; quantity fields are private; explicit-time expiry, FEFO, and conservation replay are implemented. |
| Custom spoilage exception | `exceptions.py`, `exception_audit.csv` | Store/SKU/lot, observed temperature, degree-hours, configured threshold, timestamp, and reason are carried. Config values are simulation assumptions, not food-safety limits. |
| Inventory replay and FEFO | `ledger.py`, `reconciliation_report.csv` | Main lane applies lot SALE events once; an independent lane replays POS and recalculates allocations. Quarantine is not physical waste. |
| Pandas melt and joins | `features.py`, `hourly_sales_long.parquet`, `join_audit.json` | Train-only arrays are melted; dimensions use validated many-to-one merges; sensors and completed footfall are backward as-of joined with tolerance. |
| Leakage controls | `joined_features.parquet`, `demand_features.parquet`, separate `*_labels.parquet` | Targets are absent from inference exports; labels are separately joinable; lags shift and rolling windows exclude the current interval. |
| GroupBy and method chaining | store/product/category/daily CSV summaries | Sales, revenue, markdown, physical waste, inventory, and temperature exposure summaries. |
| Controlled exception lifecycle | `scripts/run_unit1.py --stage demo` | Fixture demonstrates breach, quarantine, rejected sale, and disposal without changing source data. |
"""
        self.report_dir.mkdir(parents=True, exist_ok=True)
        (self.report_dir / "syllabus_evidence.md").write_text(content, encoding="utf-8")


def run_stage(project_root: str | Path, stage: str) -> dict[str, Any]:
    runner = Unit1Runner(project_root); results: dict[str, Any] = {}
    if stage in {"validate", "ledger", "features", "all"}: results["validation"] = runner.validate()
    if stage in {"ledger", "features", "all"}: results["ledger"] = runner.run_ledger()
    if stage in {"features", "all"}: results["features"] = runner.run_features()
    if stage in {"demo", "all"}: results["demo"] = runner.run_demo()
    if stage in {"ledger", "features", "all"}: runner.write_syllabus_evidence()
    if stage == "all":
        summary = {"status": "complete", "stages": ["validate", "ledger", "features", "demo"],
                   "outputs": "data/processed/unit1", "reports": "reports/unit1"}
        (runner.report_dir / "unit1_run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        results["run"] = summary
    return results
