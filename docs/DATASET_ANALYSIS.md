# Dataset Analysis

Generated from locally verified files by scripts/inspect_data.py. The detailed per-file schemas, types, null counts, date ranges, and identifier counts are in reports/dataset_analysis.json and docs/DATA_DICTIONARY.md. No raw data is changed by inspection or validation.

## Acquisition summary

Five datasets downloaded successfully, FoodKeeper is partial (the official XLS is local; its JSON companion returned HTTP 403), and M5 is blocked. Six datasets therefore have at least one usable local file. There are nine manifest file rows because the Mendeley download is recorded both as the original ZIP archive and its extracted workbook. The combined manifest size is 125,891,927 bytes (about 120.1 MiB), including both copies of that archive content; M5 has an additional manifest placeholder with no local file.

| Dataset | Local files and measured rows | Status and notes |
|---|---|---|
| FreshRetailNet-50K | data/train.parquet — 4,500,000 rows × 19 columns; data/eval.parquet — 350,000 × 19 | Acquired from Hugging Face; preserve the original split and normalized target scale |
| Grocery Inventory and Sales | Grocery_Inventory_and_Sales_Dataset.csv — 990 × 16 | Downloaded through KaggleHub; license and real-world provenance are unconfirmed |
| USDA FoodKeeper | FoodKeeper-Data.xls — six sheets; Product sheet 661 × 38 | Partial: official XLS acquired; JSON returned HTTP 403. Data.gov lists English JSON and XLS resources with CC0 metadata |
| Retail grocery cold-chain temperature | Original vdt2n9sygc-1.zip — 34,488 bytes; extracted retail data FC.xlsx — 224 × 16 | Acquired from Mendeley Data; workbook contains case/position summary statistics, not time-series sensor readings |
| Kaufland Datathon | datathon_masterdata.csv — 102 × 10; datathon_sales.csv — 37,026 × 3 | Acquired from public case resources; the actual sales file has item_id, the_date, and sold_qty only |
| FAO Food Loss and Waste | FAO_FLW_database_export_1965-2026_all_groups_2026-12-01.csv — 39,503 × 18 | Exported from the official interactive app on 2026-12-01 with years 1965–2026 and group rows included |
| M5 Forecasting Accuracy | No local file | Blocked: Kaggle API credentials were unavailable; competition rules may also require acceptance |

## Schemas and quality findings

### FreshRetailNet

Both splits have 19 columns: city_id, store_id, management_group_id, first_category_id, second_category_id, third_category_id, product_id, dt, sale_amount, hours_sale, stock_hour6_22_cnt, hours_stock_status, discount, holiday_flag, activity_flag, precpt, avg_temperature, avg_humidity, and avg_wind_level. Both files have zero missing values in the inspected columns, zero negative sale_amount values, zero missing product IDs, zero invalid dates, and zero duplicate city/store/product/date keys. Non-integer sale_amount values are expected because the source target is globally normalized. The source card defines discount as a price ratio: 1.0 is full price and 0.9 is a 10% discount.

### Grocery inventory reference

The 990-row table has 16 columns. Product_ID, Product_Name, Catagory, Stock_Quantity, Unit_Price, Date_Received, Expiration_Date, Sales_Volume, Warehouse_Location, and reorder fields are present. Catagory is misspelled in the source and has one missing value. There are no exact duplicate rows and no negative stock, reorder, or sales quantities. All dates parse, but 496 rows have Expiration_Date earlier than Date_Received. The source prices include dollar signs; the validation check parsed currency text in memory only and found no missing/nonpositive prices. Do not use the bad expiry rows as valid lot ground truth.

### USDA FoodKeeper

The acquired official XLS workbook contains Version (21 × 6), Category (25 × 3), Product (661 × 38), CookingTips (93 × 6), CookingMethods (89 × 11), and Data Dictionary (62 × 3) sheets. The Version sheet identifies FoodKeeper data version 128, modified 2018-09-06. The Product sheet has product names and categories, plus pantry, refrigerated, frozen, after-opening, and after-thawing duration/metric fields. Product IDs and names are present and unique product IDs were found; category IDs map to the Category sheet. No negative numeric storage durations were found. Duration fields are intentionally sparse by product, and text metrics such as “Not Recommended” should be retained as guidance. The JSON companion returned HTTP 403, so only the XLS resource is recorded locally.

### Mendeley cold-chain workbook

The extracted workbook has one sheet, 224 rows and 16 columns: RETAILER, CASE, DOORS, POSITION, MEANTEMP, MEDIANTEMP, MAXTEMP, MINTEMP, PABUSEHIGH, CONSECUTIVEABUSEHIGH, PABUSELOW, CONSECUTIVELOWABUSE, MEANMOIST, MEDIANMOIST, MAXMOIST, and MINMOIST. The temperature summary columns have no missing values or values outside a broad screening range of -40 to 80; this range is only a plausibility check, not a food-safety limit. There are 508 missing cells across the moisture summary columns. The file has no timestamp or sensor ID, so observation intervals and raw readings are unavailable. The source unit is not inferred from column names.

### Kaufland case files

The master data has 102 rows and 10 columns: item_id, item_name, unit, order_qty, transport_qty, min_stock, max_stock, item_prio (source header includes trailing whitespace), storage_cost, and mhd. The sales table has 37,026 rows and three columns: item_id, the_date, sold_qty. Exact duplicate rows and duplicate item/date keys were not found; date values parse. Four sold_qty values are negative and remain unchanged for review. The public case documentation describes mhd as days until best-before and stock_qty as a possible field, but stock_qty is not present in the files acquired here. storage_cost is not acquisition cost.

### FAO export

The 39,503-row, 18-column export has country, region, commodity, year, loss_percentage, loss_percentage_original, loss_quantity, activity, food_supply_stage, treatment, cause_of_loss, sample_size, method_data_collection, reference, url, and notes fields, plus m49_code and cpc_code. Exact duplicate rows: 317. No negative values were found in the loss percentage or quantity fields. Missing-value counts include region 37,091; loss_quantity 31,213; activity 13,215; food_supply_stage 3,470; treatment 37,149; cause_of_loss 37,933; sample_size 37,189; url 14,569; and notes 37,261. There is no explicit measurement-unit column. This is a study/reference export, not retail transaction or lot data; the selected export includes broad group rows as well as the filtered database content.

## Reproducible samples

FreshRetailNet samples preserve complete histories for four seeded store selections and up to 20 product IDs per selected store: 7,200 train rows and 560 evaluation rows. The selected IDs are stored in data/samples/freshretailnet_selected_ids.json. FoodKeeper has a 500-row sample from its Product sheet. Other files are sampled independently per source with seed 42; no datasets are joined. See reports/sample_generation.json for exact paths and counts. No sample was created for blocked M5.

## Validation reports

scripts/validate_data.py writes reports/dataset_validation.csv and one JSON detail file per dataset under reports/validation_details/. The latest run contains 74 checks: 64 passed, 6 are informational/not computed, 3 are flagged data issues, and 1 is a blocked M5 file check. The flagged issues are the 496 inventory expiry-before-receipt rows, 508 missing cold-chain moisture summary cells, and 4 negative Kaufland sold_qty rows; normalized FreshRetailNet decimals are recorded as expected and pass. File-level exact duplicate counts and unavailable checks are recorded in reports/dataset_analysis.json and reports/dataset_validation.csv.
