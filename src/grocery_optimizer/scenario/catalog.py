"""Fictional store and product masters for the synthetic scenario."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from grocery_optimizer.scenario.calibration import foodkeeper_shelf_life


PRODUCT_TEMPLATES = [
    # FoodKeeper has several generic Milk rows; its only numeric row is for
    # ultra-pasteurized milk, so this ordinary pouch SKU uses an assumption.
    ("Dairy", "Milk", "500 ml pouch", 32, 16, 3, "dairy_chiller", None, None),
    ("Dairy", "Curd", "500 g tub", 42, 14, 4, "dairy_chiller", None, None),
    ("Dairy", "Paneer", "200 g pack", 88, 7, 3, "dairy_chiller", None, None),
    ("Dairy", "Yogurt", "400 g cup", 56, 10, 7, "dairy_chiller", "Yogurt", "refrigerated"),
    ("Dairy", "Cream", "200 ml pack", 64, 5, 5, "dairy_chiller", None, None),
    ("Dairy", "Buttermilk", "500 ml bottle", 30, 13, 4, "dairy_chiller", None, None),
    ("Dairy", "Cheese", "200 g pack", 115, 5, 10, "dairy_chiller", None, None),
    ("Dairy", "Lassi", "200 ml bottle", 28, 12, 4, "dairy_chiller", None, None),
    ("Bakery", "White bread loaf", "loaf", 42, 10, 4, "bakery_display", "Bread", "pantry"),
    ("Bakery", "Brown bread loaf", "loaf", 48, 8, 5, "bakery_display", "Whole wheat bread", "pantry"),
    ("Bakery", "Buns", "6-piece pack", 38, 8, 3, "bakery_display", None, None),
    ("Bakery", "Pav", "6-piece pack", 36, 10, 3, "bakery_display", None, None),
    ("Bakery", "Muffin", "2-piece pack", 65, 6, 5, "bakery_display", "Muffin", "pantry"),
    ("Bakery", "Cake slice", "piece", 55, 5, 3, "bakery_display", None, None),
    ("Fruits", "Banana", "piece", 8, 34, 4, "produce_cooler", "Bananas", "refrigerated"),
    ("Fruits", "Apple", "piece", 24, 18, 10, "produce_cooler", None, None),
    ("Fruits", "Orange", "piece", 14, 16, 8, "produce_cooler", None, None),
    ("Fruits", "Grapes", "500 g pack", 78, 8, 5, "produce_cooler", None, None),
    ("Fruits", "Papaya", "piece", 48, 8, 5, "produce_cooler", None, None),
    ("Fruits", "Watermelon", "piece", 85, 5, 6, "produce_cooler", None, None),
    ("Fruits", "Strawberries", "200 g pack", 110, 4, 3, "produce_cooler", None, None),
    ("Fruits", "Pineapple", "piece", 72, 6, 6, "produce_cooler", "Pineapple", "refrigerated"),
    ("Vegetables", "Tomato", "500 g pack", 28, 27, 6, "produce_cooler", "Tomato", "pantry"),
    ("Vegetables", "Potato", "1 kg bag", 38, 22, 18, "ambient_backroom", None, None),
    ("Vegetables", "Onion", "1 kg bag", 42, 18, 20, "ambient_backroom", None, None),
    ("Vegetables", "Spinach", "bunch", 24, 13, 3, "produce_cooler", None, None),
    ("Vegetables", "Carrot", "500 g pack", 32, 14, 8, "produce_cooler", None, None),
    ("Vegetables", "Cabbage", "piece", 34, 8, 10, "produce_cooler", None, None),
    ("Vegetables", "Cucumber", "500 g pack", 30, 12, 6, "produce_cooler", None, None),
    ("Vegetables", "Capsicum", "500 g pack", 52, 8, 6, "produce_cooler", None, None),
]


def build_catalog(config: dict[str, Any], project_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    distribution = config["product_distribution"]
    templates = [row for row in PRODUCT_TEMPLATES if distribution.get(row[0], 0) > 0]
    expected = sum(int(value) for value in distribution.values())
    configured_counts = {str(category): int(count) for category, count in distribution.items()}
    template_counts = {category: sum(1 for row in PRODUCT_TEMPLATES if row[0] == category) for category in configured_counts}
    if template_counts != configured_counts or expected != int(config["number_of_products"]):
        raise ValueError("product_distribution must match the available templates and number_of_products.")

    catalog_cfg = config.get("catalog_assumptions", {})
    temp_limits = config["sensor_assumptions"]["zones"]
    products: list[dict[str, Any]] = []
    reference_records: list[dict[str, Any]] = []
    counters: dict[str, int] = {}
    for category, name, unit, price, base_demand, assumed_life, zone, fk_name, condition in templates:
        counters[category] = counters.get(category, 0) + 1
        code = {"Dairy": "DAI", "Bakery": "BAK", "Fruits": "FRU", "Vegetables": "VEG"}[category]
        sku_id = f"{code}{counters[category]:03d}"
        reference = foodkeeper_shelf_life(project_root, fk_name, condition)
        life = max(1, int(round(reference["days"]))) if reference else assumed_life
        price_value = float(price)
        cost_fraction = float(catalog_cfg.get("unit_cost_fraction_by_category", {}).get(category, 0.65))
        elasticity = float(catalog_cfg.get("default_price_elasticity", 1.25))
        elasticity += float(catalog_cfg.get("category_elasticity_adjustment", {}).get(category, 0.0))
        zone_limit = float(temp_limits[zone]["temp_limit_c"])
        products.append({
            "sku_id": sku_id,
            "category": category,
            "name": name,
            "unit": unit,
            "list_price_inr": price_value,
            "unit_cost_inr": round(price_value * cost_fraction, 2),
            "shelf_life_days": life,
            "temp_limit_c": zone_limit,
            "storage_zone": zone,
            "base_daily_demand": float(base_demand) * float(catalog_cfg.get("demand_scale", 1.0)),
            "price_elasticity": max(0.1, elasticity),
            "disposal_cost_inr": round(price_value * cost_fraction * float(config["spoilage_assumptions"]["disposal_cost_fraction_of_unit_cost"]), 2),
            "shelf_life_source": (
                f"USDA FoodKeeper numeric {condition} reference: {fk_name}"
                if reference else "simulation assumption; product-specific template"
            ),
            "foodkeeper_reference_days": reference["days"] if reference else pd.NA,
            "origin": "synthetic",
        })
        reference_records.append({
            "sku_id": sku_id,
            "product_name": name,
            "shelf_life_days_used": life,
            "source": "USDA FoodKeeper" if reference else "simulation assumption",
            "foodkeeper_reference": reference,
            "assumption_template_days": assumed_life,
            "note": "A consumer guidance reference informs the synthetic value only; each simulated lot gets a new expiry timestamp.",
        })

    store_cfg = config["store_assumptions"]
    sizes = list(store_cfg["sizes"])
    multipliers = list(store_cfg["demand_multipliers"])
    if len(sizes) != int(config["number_of_stores"]) or len(multipliers) != len(sizes):
        raise ValueError("store size and multiplier assumptions must match number_of_stores.")
    stores = []
    for index, size in enumerate(sizes, start=1):
        store_id = f"S{index:03d}"
        stores.append({
            "store_id": store_id,
            "store_name": f"Navanagar {size.title()} Market {index}",
            "city": store_cfg["city"],
            "store_size": size,
            "opening_hour": int(config["operating_hours"]["opening_hour"]),
            "closing_hour": int(config["operating_hours"]["closing_hour"]),
            "demand_multiplier": float(multipliers[index - 1]),
            "origin": "synthetic",
        })
    return pd.DataFrame(products), pd.DataFrame(stores), {"foodkeeper_products": reference_records}
