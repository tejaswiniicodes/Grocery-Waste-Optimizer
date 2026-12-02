# Data Dictionary

Generated from local files by `scripts/inspect_data.py`. Raw files remain unchanged.

## FreshRetailNet-50K — `data/raw/freshretailnet/data/train.parquet`

- Format: `parquet`; rows: `4500000`; columns: `19`
- License: CC BY 4.0; origin: `real_world`

| Column | Observed type | Missing |
|---|---|---:|
| `city_id` | `int64` | 0 |
| `store_id` | `int64` | 0 |
| `management_group_id` | `int64` | 0 |
| `first_category_id` | `int64` | 0 |
| `second_category_id` | `int64` | 0 |
| `third_category_id` | `int64` | 0 |
| `product_id` | `int64` | 0 |
| `dt` | `string` | 0 |
| `sale_amount` | `double` | 0 |
| `hours_sale` | `list<element: double>` | 0 |
| `stock_hour6_22_cnt` | `int32` | 0 |
| `hours_stock_status` | `list<element: int64>` | 0 |
| `discount` | `double` | 0 |
| `holiday_flag` | `int32` | 0 |
| `activity_flag` | `int32` | 0 |
| `precpt` | `double` | 0 |
| `avg_temperature` | `double` | 0 |
| `avg_humidity` | `double` | 0 |
| `avg_wind_level` | `double` | 0 |

## FreshRetailNet-50K — `data/raw/freshretailnet/data/eval.parquet`

- Format: `parquet`; rows: `350000`; columns: `19`
- License: CC BY 4.0; origin: `real_world`

| Column | Observed type | Missing |
|---|---|---:|
| `city_id` | `int64` | 0 |
| `store_id` | `int64` | 0 |
| `management_group_id` | `int64` | 0 |
| `first_category_id` | `int64` | 0 |
| `second_category_id` | `int64` | 0 |
| `third_category_id` | `int64` | 0 |
| `product_id` | `int64` | 0 |
| `dt` | `string` | 0 |
| `sale_amount` | `double` | 0 |
| `hours_sale` | `list<element: double>` | 0 |
| `stock_hour6_22_cnt` | `int32` | 0 |
| `hours_stock_status` | `list<element: int64>` | 0 |
| `discount` | `double` | 0 |
| `holiday_flag` | `int32` | 0 |
| `activity_flag` | `int32` | 0 |
| `precpt` | `double` | 0 |
| `avg_temperature` | `double` | 0 |
| `avg_humidity` | `double` | 0 |
| `avg_wind_level` | `double` | 0 |

## Grocery Inventory and Sales Dataset — `data/raw/grocery_inventory/Grocery_Inventory_and_Sales_Dataset.csv`

- Format: `csv`; rows: `990`; columns: `16`
- License: Not confirmed; check Kaggle dataset terms; origin: `real_world_unverified_provenance`

| Column | Observed type | Missing |
|---|---|---:|
| `Product_ID` | `object` | 0 |
| `Product_Name` | `object` | 0 |
| `Catagory` | `object` | 1 |
| `Supplier_ID` | `object` | 0 |
| `Supplier_Name` | `object` | 0 |
| `Stock_Quantity` | `int64` | 0 |
| `Reorder_Level` | `int64` | 0 |
| `Reorder_Quantity` | `int64` | 0 |
| `Unit_Price` | `object` | 0 |
| `Date_Received` | `object` | 0 |
| `Last_Order_Date` | `object` | 0 |
| `Expiration_Date` | `object` | 0 |
| `Warehouse_Location` | `object` | 0 |
| `Sales_Volume` | `int64` | 0 |
| `Inventory_Turnover_Rate` | `int64` | 0 |
| `Status` | `object` | 0 |

## USDA FSIS FoodKeeper Data — `data/raw/foodkeeper/FoodKeeper-Data.xls`

- Format: `xls` workbook; rows across sheets: `951`; columns vary by sheet (6 sheets)
- License: CC0 1.0 (Data.gov distribution metadata); origin: `reference`
- Column names and missing counts are reported separately for each sheet below.

### Sheet: `Version` — rows: 21; columns: 6

| Column | Observed type | Missing |
|---|---|---:|
| `Data_Version_Number` | `int64` | 0 |
| `Current_Version` | `object` | 20 |
| `Modified_Date` | `datetime64[ns]` | 1 |
| `FSIS_Approved_Flag` | `object` | 20 |
| `Approved_Date` | `datetime64[ns]` | 20 |
| `Notes` | `object` | 6 |

### Sheet: `Category` — rows: 25; columns: 3

| Column | Observed type | Missing |
|---|---|---:|
| `ID` | `int64` | 0 |
| `Category_Name` | `object` | 0 |
| `Subcategory_Name` | `object` | 9 |

### Sheet: `Product` — rows: 661; columns: 38

| Column | Observed type | Missing |
|---|---|---:|
| `ID` | `int64` | 0 |
| `Category_ID` | `int64` | 0 |
| `Name` | `object` | 0 |
| `Name_subtitle` | `object` | 263 |
| `Keywords` | `object` | 1 |
| `Pantry_Min` | `float64` | 564 |
| `Pantry_Max` | `float64` | 563 |
| `Pantry_Metric` | `object` | 530 |
| `Pantry_tips` | `object` | 596 |
| `DOP_Pantry_Min` | `float64` | 465 |
| `DOP_Pantry_Max` | `float64` | 465 |
| `DOP_Pantry_Metric` | `object` | 462 |
| `DOP_Pantry_tips` | `object` | 655 |
| `Pantry_After_Opening_Min` | `float64` | 586 |
| `Pantry_After_Opening_Max` | `float64` | 586 |
| `Pantry_After_Opening_Metric` | `object` | 579 |
| `Refrigerate_Min` | `float64` | 532 |
| `Refrigerate_Max` | `float64` | 532 |
| `Refrigerate_Metric` | `object` | 507 |
| `Refrigerate_tips` | `object` | 601 |
| `DOP_Refrigerate_Min` | `float64` | 426 |
| `DOP_Refrigerate_Max` | `float64` | 426 |
| `DOP_Refrigerate_Metric` | `object` | 424 |
| `DOP_Refrigerate_tips` | `object` | 653 |
| `Refrigerate_After_Opening_Min` | `float64` | 516 |
| `Refrigerate_After_Opening_Max` | `float64` | 516 |
| `Refrigerate_After_Opening_Metric` | `object` | 515 |
| `Refrigerate_After_Thawing_Min` | `object` | 655 |
| `Refrigerate_After_Thawing_Max` | `float64` | 658 |
| `Refrigerate_After_Thawing_Metric` | `object` | 658 |
| `Freeze_Min` | `float64` | 518 |
| `Freeze_Max` | `float64` | 518 |
| `Freeze_Metric` | `object` | 462 |
| `Freeze_Tips` | `object` | 627 |
| `DOP_Freeze_Min` | `float64` | 465 |
| `DOP_Freeze_Max` | `float64` | 465 |
| `DOP_Freeze_Metric` | `object` | 465 |
| `DOP_Freeze_Tips` | `object` | 644 |

### Sheet: `CookingTips` — rows: 93; columns: 6

| Column | Observed type | Missing |
|---|---|---:|
| `ID` | `int64` | 0 |
| `Product_ID` | `int64` | 0 |
| `Tips` | `object` | 39 |
| `Safe_Minimum_Temperature` | `float64` | 11 |
| `Rest_Time` | `float64` | 50 |
| `Rest_Time_metric` | `object` | 50 |

### Sheet: `CookingMethods` — rows: 89; columns: 11

| Column | Observed type | Missing |
|---|---|---:|
| `ID` | `int64` | 0 |
| `Product_ID` | `int64` | 0 |
| `Cooking_Method` | `object` | 0 |
| `Measure_from` | `float64` | 14 |
| `Measure_to` | `float64` | 14 |
| `Size_metric` | `object` | 14 |
| `Cooking_Temperature` | `object` | 28 |
| `Timing_from` | `float64` | 1 |
| `Timing_to` | `float64` | 1 |
| `Timing_metric` | `object` | 1 |
| `Timing_per` | `object` | 48 |

### Sheet: `Data Dictionary` — rows: 62; columns: 3

| Column | Observed type | Missing |
|---|---|---:|
| `Sheet` | `object` | 0 |
| `Column` | `object` | 0 |
| `Description` | `object` | 0 |

## Temperature Profiling of Open- and Closed-Doored Produce Cases in Retail Grocery Stores — `data/raw/cold_chain/vdt2n9sygc-1.zip`

- Format: `zip`; rows: `None`; columns: `None`
- License: CC BY 4.0; origin: `real_world_measurements`
- Column schema: unavailable or not applicable; see the corresponding status in the analysis report.

## Temperature Profiling of Open- and Closed-Doored Produce Cases in Retail Grocery Stores — `data/raw/cold_chain/extracted/Data for Temperature profiling of open- and closed-doored produce cases in retail grocery stores/retail data FC.xlsx`

- Format: `xlsx` workbook; rows across sheets: `224`; columns vary by sheet (1 sheets)
- License: CC BY 4.0; origin: `real_world_measurements`
- Column names and missing counts are reported separately for each sheet below.

### Sheet: `Sheet1` — rows: 224; columns: 16

| Column | Observed type | Missing |
|---|---|---:|
| `RETAILER` | `object` | 0 |
| `CASE` | `int64` | 0 |
| `DOORS` | `object` | 0 |
| `POSITION` | `object` | 0 |
| `MEANTEMP` | `float64` | 0 |
| `MEDIANTEMP` | `float64` | 0 |
| `MAXTEMP` | `float64` | 0 |
| `MINTEMP` | `float64` | 0 |
| `PABUSEHIGH` | `float64` | 0 |
| `CONSECUTIVEABUSEHIGH` | `int64` | 0 |
| `PABUSELOW` | `float64` | 0 |
| `CONSECUTIVELOWABUSE` | `int64` | 0 |
| `MEANMOIST` | `float64` | 127 |
| `MEDIANMOIST` | `float64` | 127 |
| `MAXMOIST` | `float64` | 127 |
| `MINMOIST` | `float64` | 127 |

## Kaufland Datathon 2020 Retail Supply Chain — `data/raw/kaufland/datathon_masterdata.csv`

- Format: `csv`; rows: `102`; columns: `10`
- License: Not stated on the case page; verify reuse/redistribution terms; origin: `real_world_provided_for_case`

| Column | Observed type | Missing |
|---|---|---:|
| `item_id` | `int64` | 0 |
| `item_name` | `object` | 0 |
| `unit` | `object` | 0 |
| `order_qty` | `int64` | 0 |
| `transport_qty` | `int64` | 0 |
| `min_stock` | `int64` | 0 |
| `max_stock` | `int64` | 0 |
| `item_prio ` | `object` | 0 |
| `storage_cost` | `object` | 0 |
| `mhd` | `int64` | 0 |

## Kaufland Datathon 2020 Retail Supply Chain — `data/raw/kaufland/datathon_sales.csv`

- Format: `csv`; rows: `37026`; columns: `3`
- License: Not stated on the case page; verify reuse/redistribution terms; origin: `real_world_provided_for_case`

| Column | Observed type | Missing |
|---|---|---:|
| `item_id` | `int64` | 0 |
| `the_date` | `object` | 0 |
| `sold_qty` | `object` | 0 |

## FAO Food Loss and Waste Database — `data/raw/fao_food_waste/FAO_FLW_database_export_1965-2026_all_groups_2026-12-01.csv`

- Format: `csv`; rows: `39503`; columns: `18`
- License: No single license stated; underlying studies and sources vary; origin: `aggregated_reference`

| Column | Observed type | Missing |
|---|---|---:|
| `m49_code` | `int64` | 0 |
| `country` | `object` | 0 |
| `region` | `object` | 37091 |
| `cpc_code` | `object` | 0 |
| `commodity` | `object` | 0 |
| `year` | `int64` | 0 |
| `loss_percentage` | `float64` | 0 |
| `loss_percentage_original` | `object` | 0 |
| `loss_quantity` | `object` | 31213 |
| `activity` | `object` | 13215 |
| `food_supply_stage` | `object` | 3470 |
| `treatment` | `object` | 37149 |
| `cause_of_loss` | `object` | 37933 |
| `sample_size` | `object` | 37189 |
| `method_data_collection` | `object` | 60 |
| `reference` | `object` | 81 |
| `url` | `object` | 14569 |
| `notes` | `object` | 37261 |
