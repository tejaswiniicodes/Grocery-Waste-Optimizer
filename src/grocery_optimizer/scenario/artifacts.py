"""Write version-safe datasets, manifests, reports and SVG validation figures."""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from grocery_optimizer.scenario.validation import validate_result


RAW_CSV = [
    "products.csv", "stores.csv", "lots.csv", "weather.csv", "footfall.csv",
    "markdown_history.csv", "pos.csv", "sales_allocations.csv", "waste_events.csv",
]
RAW_PARQUET = ["demand_truth.parquet"]
PROCESSED_PARQUET = [
    "lot_events.parquet", "features.parquet", "features_inference.parquet",
    "demand_features.parquet", "demand_inference_features.parquet",
]
FIGURES = [
    "daily_demand_sales.svg", "stockout_frequency.svg", "markdown_distribution.svg",
    "inventory_flows_by_category.svg", "waste_by_category.svg", "remaining_shelf_life.svg",
    "cold_chain_temperature.svg", "hourly_footfall.svg", "demand_by_markdown.svg",
]
REPORT_FILES = [
    "synthetic_dataset_manifest.csv", "synthetic_validation_report.csv",
    "simulation_summary.json", "calibration_parameters.json", "data_split_report.json",
]


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if value is pd.NA:
        return None
    raise TypeError(f"Cannot JSON serialize {type(value).__name__}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _svg_plot(path: Path, title: str, x_labels: list[str], series: list[tuple[str, list[float]]], kind: str = "line") -> None:
    width, height = 1000, 560
    left, right, top, bottom = 88, 35, 72, 115
    plot_w, plot_h = width - left - right, height - top - bottom
    values = [max(0.0, float(value)) for _, sequence in series for value in sequence]
    maximum = max(values, default=1.0) or 1.0
    maximum *= 1.08
    colors = ["#1261a0", "#e87500", "#16856b", "#9753a6", "#bf3f52"]
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" font-family="Arial,sans-serif" font-size="23" font-weight="bold" fill="#243247">{html.escape(title)}</text>',
    ]
    for tick in range(5):
        y = top + plot_h * tick / 4
        value = maximum * (1 - tick / 4)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#dfe5ec"/>')
        out.append(f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="12" fill="#516072">{value:.1f}</text>')
    out.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#516072"/>')
    out.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{width-right}" y2="{top+plot_h}" stroke="#516072"/>')
    count = max(1, len(x_labels))
    if kind == "bar":
        groups = max(1, len(series))
        group_width = plot_w / count
        bar_width = min(34.0, group_width * 0.78 / groups)
        for si, (name, seq) in enumerate(series):
            for i, value in enumerate(seq[:count]):
                x = left + i * group_width + group_width * 0.11 + si * bar_width
                bar_h = max(0.0, float(value)) / maximum * plot_h
                y = top + plot_h - bar_h
                out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width-2:.1f}" height="{bar_h:.1f}" fill="{colors[si % len(colors)]}"/>')
    else:
        for si, (name, seq) in enumerate(series):
            points = []
            for i, value in enumerate(seq[:count]):
                x = left + (plot_w * i / max(1, count - 1))
                y = top + plot_h - max(0.0, float(value)) / maximum * plot_h
                points.append(f"{x:.1f},{y:.1f}")
            if points:
                out.append(f'<polyline fill="none" stroke="{colors[si % len(colors)]}" stroke-width="2.5" points="{" ".join(points)}"/>')
    tick_step = max(1, count // 10)
    for i in range(0, count, tick_step):
        x = left + (plot_w * i / max(1, count - 1)) if kind != "bar" else left + plot_w * (i + 0.5) / count
        label = html.escape(str(x_labels[i])[:16])
        out.append(f'<text x="{x:.1f}" y="{top+plot_h+23}" text-anchor="middle" font-family="Arial,sans-serif" font-size="11" fill="#516072">{label}</text>')
    legend_y = height - 26
    total_legend_w = min(width - 40, len(series) * 205)
    legend_start = (width - total_legend_w) / 2
    for si, (name, _) in enumerate(series):
        x = legend_start + si * 205
        out.append(f'<rect x="{x:.1f}" y="{legend_y-12}" width="13" height="13" fill="{colors[si % len(colors)]}"/>')
        out.append(f'<text x="{x+19:.1f}" y="{legend_y}" font-family="Arial,sans-serif" font-size="12" fill="#243247">{html.escape(name)}</text>')
    out.append('</svg>')
    path.write_text("\n".join(out), encoding="utf-8")


def write_validation_figures(result: Any, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables = result.tables
    demand = tables["demand_truth.parquet"].copy()
    demand["date"] = pd.to_datetime(demand["interval_ts"]).dt.strftime("%Y-%m-%d")
    daily = demand.groupby("date").agg(demand=("demand_units", "sum"), sales=("sales_units", "sum")).reset_index()
    _svg_plot(figures_dir / FIGURES[0], "Daily latent demand and sales (synthetic)", daily["date"].tolist(), [("Latent demand", daily["demand"].tolist()), ("Sales", daily["sales"].tolist())])

    stockout = demand.groupby("date")["stockout_flag"].mean().reset_index()
    _svg_plot(figures_dir / FIGURES[1], "Hourly stockout interval frequency (synthetic)", stockout["date"].tolist(), [("Intervals with lost demand", (stockout["stockout_flag"] * 100).tolist())])

    markdown = tables["markdown_history.csv"].groupby("markdown_fraction").size().sort_index()
    _svg_plot(figures_dir / FIGURES[2], "Historical markdown decision distribution (synthetic)", [f"{value:.0%}" for value in markdown.index], [("SKU-store-day decisions", markdown.astype(float).tolist())], kind="bar")

    products = tables["products.csv"][["sku_id", "category"]]
    lots = tables["lots.csv"].merge(products, on="sku_id", how="left")
    pos = tables["pos.csv"].merge(products, on="sku_id", how="left")
    waste = tables["waste_events.csv"].merge(products, on="sku_id", how="left")
    categories = products["category"].drop_duplicates().tolist()
    received = lots.groupby("category")["initial_qty"].sum().reindex(categories, fill_value=0)
    sold = pos.groupby("category")["qty_sold"].sum().reindex(categories, fill_value=0) if not pos.empty else pd.Series(0, index=categories)
    wasted = waste.groupby("category")["waste_qty"].sum().reindex(categories, fill_value=0) if not waste.empty else pd.Series(0, index=categories)
    _svg_plot(figures_dir / FIGURES[3], "Inventory flows by category (units, synthetic)", categories, [("Received", received.astype(float).tolist()), ("Sold", sold.astype(float).tolist()), ("Wasted", wasted.astype(float).tolist())], kind="bar")

    waste_cat = waste.groupby(["category", "waste_type"])["waste_qty"].sum().unstack(fill_value=0) if not waste.empty else pd.DataFrame(index=categories)
    waste_types = [kind for kind in ["expired", "temperature_related", "other_spoilage"] if kind in waste_cat.columns]
    waste_series = [(kind.replace("_", " ").title(), waste_cat[kind].reindex(categories, fill_value=0).astype(float).tolist()) for kind in waste_types]
    if not waste_series:
        waste_series = [("No observed waste", [0.0] * len(categories))]
    _svg_plot(figures_dir / FIGURES[4], "Waste distribution by category (units, synthetic)", categories, waste_series, kind="bar")

    remaining = tables["features_inference.parquet"]["remaining_hours"].astype(float) / 24.0
    bins = [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 45]
    counts, edges = np.histogram(remaining.dropna(), bins=bins)
    labels = [f"{edges[i]:g}-{edges[i+1]:g}d" for i in range(len(edges) - 1)]
    _svg_plot(figures_dir / FIGURES[5], "Remaining shelf-life at lot decisions (synthetic)", labels, [("Lot snapshots", counts.astype(float).tolist())], kind="bar")

    sensors = result.sensor_events.copy()
    sensors["hour"] = pd.to_datetime(sensors["event_ts"]).dt.hour
    temp = sensors.groupby(["hour", "storage_zone"])["temp_c"].mean().unstack()
    _svg_plot(figures_dir / FIGURES[6], "Mean hourly cold-chain temperature by zone (°C, synthetic)", [str(value) for value in temp.index], [(str(zone), temp[zone].tolist()) for zone in temp.columns])

    footfall = tables["footfall.csv"].copy()
    footfall["hour"] = pd.to_datetime(footfall["hour_ts"]).dt.hour
    traffic = footfall.groupby("hour")["customer_count"].mean()
    _svg_plot(figures_dir / FIGURES[7], "Average hourly footfall by hour (synthetic)", [str(value) for value in traffic.index], [("Customers per store-hour", traffic.tolist())])

    markdown_demand = demand.groupby("markdown_fraction")["demand_units"].mean().sort_index()
    _svg_plot(figures_dir / FIGURES[8], "Mean latent demand by markdown level (synthetic)", [f"{value:.0%}" for value in markdown_demand.index], [("Units per SKU-hour", markdown_demand.tolist())], kind="bar")


def _summary(result: Any, manifest: pd.DataFrame) -> dict[str, Any]:
    tables = result.tables
    products, stores, lots = tables["products.csv"], tables["stores.csv"], tables["lots.csv"]
    events, demand, pos, waste = tables["lot_events.parquet"], tables["demand_truth.parquet"], tables["pos.csv"], tables["waste_events.csv"]
    initial = int(lots["initial_qty"].sum()) if not lots.empty else 0
    sold = int(events.loc[events["event_type"] == "SALE", "qty"].sum()) if not events.empty else 0
    physical_waste = int(events.loc[events["event_type"].isin(["SPOILAGE", "EXPIRY", "DISPOSAL"]), "qty"].sum()) if not events.empty else 0
    closing = int(result.final_inventory["physical_units"])
    conservation_difference = initial - sold - physical_waste - closing
    waste_by_type = waste.groupby("waste_type")["waste_qty"].sum().to_dict() if not waste.empty else {}
    open_rows = demand.loc[demand["expected_demand"] > 0]
    stockout_intervals = int(open_rows["stockout_flag"].sum())
    lot_features = tables["features.parquet"]

    def distribution(series: pd.Series) -> dict[str, Any]:
        if series.empty:
            return {"rows": 0, "nonzero_rows": 0, "sum": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "maximum": 0}
        numeric = pd.to_numeric(series, errors="coerce").fillna(0)
        return {
            "rows": int(numeric.size),
            "nonzero_rows": int((numeric > 0).sum()),
            "sum": int(numeric.sum()),
            "mean": float(numeric.mean()),
            "median": float(numeric.median()),
            "p95": float(numeric.quantile(0.95)),
            "maximum": int(numeric.max()),
        }
    inventory_conservation = {
        "initial_inventory_units": 0,
        "receipts_units": initial,
        "sales_units": sold,
        "physical_waste_and_disposal_units": physical_waste,
        "closing_physical_inventory_units": closing,
        "difference_units": conservation_difference,
        "passes": conservation_difference == 0,
        "quarantines_do_not_reduce_physical_stock": True,
    }
    return {
        "project": "Project 24 Phase 2 synthetic grocery scenario",
        "provenance": "All generated rows are simulated and labeled origin=synthetic.",
        "simulation": {"seed": result.config["random_seed"], "days": result.config["simulation_days"], "start_date": result.config["simulation_start_date"], "timezone": result.config["timezone"], "currency": result.config["currency"], "stores": len(stores), "products": len(products)},
        "configuration": result.config,
        "row_counts": {**{name: int(len(frame)) for name, frame in tables.items()}, "sensors.jsonl": int(len(result.sensor_events))},
        "dataset_size_bytes": int(manifest["file_size_bytes"].sum()) if not manifest.empty else 0,
        "inventory": {
            "conservation": inventory_conservation,
            "current_saleable_units": int(result.final_inventory["saleable_units"]),
            "current_quarantined_units": int(result.final_inventory["quarantined_units"]),
            "lot_count": int(result.final_inventory["lot_count"]),
            "quarantine_events": int((events["event_type"] == "QUARANTINE").sum()) if not events.empty else 0,
            "quarantined_units_ever": int(events.loc[events["event_type"] == "QUARANTINE", "qty"].sum()) if not events.empty else 0,
            "waste_units_by_type": {str(key): int(value) for key, value in waste_by_type.items()},
            "waste_total_units": int(waste["waste_qty"].sum()) if not waste.empty else 0,
        },
        "sales": {"pos_lines": int(len(pos)), "units_sold": int(pos["qty_sold"].sum()) if not pos.empty else 0, "revenue_inr": round(float(pos["revenue_inr"].sum()), 2) if not pos.empty else 0.0},
        "demand": {
            "rows": int(len(demand)),
            "nonzero_rows": int((demand["demand_units"] > 0).sum()),
            "mean_units_per_store_sku_hour": float(demand["demand_units"].mean()) if not demand.empty else 0.0,
            "median_units": float(demand["demand_units"].median()) if not demand.empty else 0.0,
            "p95_units": float(demand["demand_units"].quantile(0.95)) if not demand.empty else 0.0,
            "maximum_units": int(demand["demand_units"].max()) if not demand.empty else 0,
            "stockout_intervals_with_lost_demand": stockout_intervals,
            "stockout_frequency_open_intervals": float(stockout_intervals / len(open_rows)) if len(open_rows) else 0.0,
            "latent_demand_units": int(demand["demand_units"].sum()) if not demand.empty else 0,
            "lost_demand_units": int(demand["lost_demand_units"].sum()) if not demand.empty else 0,
            "latent_target_distribution": distribution(demand["demand_units"]),
        },
        "markdown": {"decision_rows": int(len(tables["markdown_history.csv"])), "distinct_levels": sorted(float(value) for value in tables["markdown_history.csv"]["markdown_fraction"].unique())},
        "spoilage_targets": {
            "lot_feature_rows": int(len(tables["features.parquet"])),
            "demand_target_distribution": distribution(lot_features["demand_target"]) if "demand_target" in lot_features else distribution(pd.Series(dtype=float)),
            "spoilage_target_distribution": distribution(lot_features["spoilage_target"]) if "spoilage_target" in lot_features else distribution(pd.Series(dtype=float)),
            "expired_target_distribution": distribution(lot_features["expired_target"]) if "expired_target" in lot_features else distribution(pd.Series(dtype=float)),
            "quarantine_disposal_target_distribution": distribution(lot_features["quarantine_disposal_target"]) if "quarantine_disposal_target" in lot_features else distribution(pd.Series(dtype=float)),
        },
        "splits": result.split_report,
        "data_files": manifest.to_dict("records"),
        "known_limitations": [
            "Synthetic stores, weather, footfall, prices, inventory, sensor events and outcomes are not field measurements.",
            "FreshRetailNet contributes only a relative, training-only hourly profile; its normalized amounts are not converted to grocery units.",
            "FoodKeeper values are general consumer storage recommendations, not lot expiry or food-safety labels.",
            "Temperature excursion and spoilage rules are demonstration assumptions, not validated food-science thresholds.",
            "FreshRetailNet evaluation data, M5, FAO and unrelated source IDs are not used to generate the scenario.",
        ],
    }


def _calibration_report(result: Any) -> dict[str, Any]:
    profile_record = result.calibration.get("hourly_profile_record", {})
    product_refs = result.calibration.get("foodkeeper_products", [])
    return {
        "provenance_rule": "Synthetic records remain synthetic even where a narrow reference informs a parameter.",
        "parameters": [
            {"parameter": "relative_hourly_demand_profile", "value": result.calibration.get("hourly_profile", {}), "source_dataset": profile_record.get("source_dataset"), "source_column": profile_record.get("source_column"), "extraction_method": profile_record.get("method"), "empirically_derived": profile_record.get("status") == "empirical_relative_profile", "limitations": profile_record.get("limitations"), "details": profile_record},
            {"parameter": "product_shelf_life_days", "value": "product-specific catalog values", "source_dataset": "USDA FoodKeeper where valid; otherwise scenario template", "source_column": "Product name and numeric Pantry/Refrigerate duration fields", "extraction_method": "Median of valid numeric interval midpoints; days/weeks/months/years converted explicitly; text metrics excluded.", "empirically_derived": False, "limitations": "FoodKeeper is consumer guidance; all resulting catalog and lot records remain synthetic.", "products": product_refs},
            {"parameter": "price_elasticity", "value": result.config["catalog_assumptions"]["default_price_elasticity"], "source_dataset": None, "source_column": None, "extraction_method": "Configurable demonstration assumption; observed FreshRetailNet discounts are not interpreted causally.", "empirically_derived": False, "limitations": "No causal price response is claimed."},
            {"parameter": "replenishment, store size and operating hours", "value": {"replenishment": result.config["replenishment_assumptions"], "stores": result.config["store_assumptions"], "operating_hours": result.config["operating_hours"]}, "source_dataset": None, "source_column": None, "extraction_method": "Explicit simulation assumptions in configs/scenario.yaml.", "empirically_derived": False, "limitations": "Fictional store scenario."},
            {"parameter": "weather, footfall, sensor excursions and spoilage", "value": {"weather": result.config["weather_assumptions"], "sensors": result.config["sensor_assumptions"], "spoilage": result.config["spoilage_assumptions"]}, "source_dataset": None, "source_column": None, "extraction_method": "Explicit stochastic demonstration assumptions in configs/scenario.yaml.", "empirically_derived": False, "limitations": "No validated cold-chain or food-science claim."},
            {"parameter": "Kaufland, Mendeley, Grocery Inventory, FAO and M5", "value": "not used to fit simulator outcome parameters", "source_dataset": "Phase 1 local references", "source_column": None, "extraction_method": "Excluded from synthetic calibration: IDs and grains do not align, units or provenance are limited, or access is blocked.", "empirically_derived": False, "limitations": "M5 remains blocked; FAO is aggregated; Kaufland lacks stock and verified acquisition cost; Mendeley has no timestamped sensor series or verified units."},
        ],
    }


def write_artifacts(result: Any, output_root: Path, project_root: Path, make_plots: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    raw_dir = output_root / "data/raw/synthetic"
    processed_dir = output_root / "data/processed"
    reports_dir = output_root / "reports"
    figures_dir = output_root / "outputs/figures/phase2"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for name in RAW_CSV:
        path = raw_dir / name
        frame = result.tables[name]
        frame.to_csv(path, index=False, encoding="utf-8")
        manifest_rows.append(_manifest_row(path, output_root, len(frame), "synthetic", name))
    for name in RAW_PARQUET:
        path = raw_dir / name
        frame = result.tables[name]
        frame.to_parquet(path, index=False, compression="snappy")
        manifest_rows.append(_manifest_row(path, output_root, len(frame), "synthetic", name))
    sensors_path = raw_dir / "sensors.jsonl"
    with sensors_path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in result.sensor_events.to_dict("records"):
            stream.write(json.dumps(record, default=json_default, ensure_ascii=False) + "\n")
    manifest_rows.append(_manifest_row(sensors_path, output_root, len(result.sensor_events), "synthetic", "one store-zone-hour reading"))
    for name in PROCESSED_PARQUET:
        path = processed_dir / name
        frame = result.tables[name]
        frame.to_parquet(path, index=False, compression="snappy")
        manifest_rows.append(_manifest_row(path, output_root, len(frame), "synthetic", name))
    manifest = pd.DataFrame(manifest_rows)
    validation = validate_result(result)
    validation.to_csv(reports_dir / "synthetic_validation_report.csv", index=False, encoding="utf-8")
    manifest.to_csv(reports_dir / "synthetic_dataset_manifest.csv", index=False, encoding="utf-8")
    (reports_dir / "calibration_parameters.json").write_text(
        json.dumps(_calibration_report(result), indent=2, default=json_default), encoding="utf-8"
    )
    (reports_dir / "data_split_report.json").write_text(
        json.dumps(result.split_report, indent=2, default=json_default), encoding="utf-8"
    )
    summary = _summary(result, manifest)
    summary["final_inventory"] = {
        "physical_units": int(result.final_inventory["physical_units"]),
        "saleable_units": int(result.final_inventory["saleable_units"]),
        "quarantined_units": int(result.final_inventory["quarantined_units"]),
        "lot_count": int(result.final_inventory["lot_count"]),
    }
    (reports_dir / "simulation_summary.json").write_text(
        json.dumps(summary, indent=2, default=json_default), encoding="utf-8"
    )
    if make_plots:
        write_validation_figures(result, figures_dir)
    return manifest, validation, summary


def _manifest_row(path: Path, output_root: Path, row_count: int, provenance: str, grain: str) -> dict[str, Any]:
    return {
        "path": path.relative_to(output_root).as_posix(),
        "row_count": int(row_count),
        "file_size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
        "provenance": provenance,
        "grain": grain,
    }
