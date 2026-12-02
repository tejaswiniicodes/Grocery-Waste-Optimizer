# Phase 2 Simulation Assumptions and Reference Use

All output observations remain synthetic. A source reference may inform a parameter without changing the provenance of any generated row. Values can be changed in `configs/scenario.yaml`; the actual run settings are captured in `reports/simulation_summary.json` and `reports/calibration_parameters.json`.

## Narrow source use

| Source | Use | Explicit limits |
|---|---|---|
| FreshRetailNet-50K | Training split only; relative hourly demand shape from `hours_sale`, conditioned on `hours_stock_status == 0`. | `hours_sale` is normalized. It is never cast to grocery units. Status 1 means out of stock and is censored. No evaluation rows, causal price elasticity, product match, or store match is used. [Official dataset card](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) |
| USDA FoodKeeper XLS | Numeric shelf-life guidance for selected exact product/condition matches. Days remain days; weeks × 7; months × 30.4375; years × 365.2425. The median valid interval midpoint is used when repeated numeric rows exist. | `When Ripe`, `Indefinitely`, `Not Recommended`, `Package use-by date`, blanks, and other nonnumeric metric values are never converted. Consumer recommendations are not measured lot expiration or guaranteed safety limits. Generic Milk rows were ambiguous: the only numeric row is ultra-pasteurized milk, so the standard pouch uses an assumption. |
| Grocery Inventory, Kaufland, Mendeley, FAO | Retained for Phase 1 schema/context and documented in source notes. | No unrelated IDs are joined. Grocery Inventory provenance/issues limit its use. Kaufland has no stock quantity and its storage cost is not acquisition cost. Mendeley has summary statistics without timestamps or verified units. FAO is aggregated literature/reference data, not lot-level spoilage. |
| M5 | Not used. | Download remains blocked on Kaggle access and is not a Phase 2 dependency. |

## Licensing and redistribution

The source-specific licenses and access conditions remain recorded in [`DATASET_SOURCES.md`](DATASET_SOURCES.md) and `reports/dataset_manifest.csv`. Phase 2 does not copy raw source rows into the synthetic tables. FreshRetailNet is documented there as CC BY 4.0 and requires attribution to Dingdong-Inc and the paper when its reference is reused. Mendeley is CC BY 4.0 but is not used for simulator calibration. The Grocery Inventory license is unconfirmed; Kaufland reuse terms are not stated on its case page; the assembled FAO export has no single license; and M5 requires Kaggle rule acceptance and remains unavailable. Check the source terms and attribution again before sharing or redistributing any raw source or derived material.

## Configured demonstration assumptions

| Parameter | Default | Role and limit |
|---|---|---|
| Stores and catalog | 3 fictional stores; 30 products (8 Dairy, 6 Bakery, 8 Fruits, 8 Vegetables) | Fictional Navanagar setting; size multipliers 0.78, 1.00 and 1.22. INR prices and costs are illustrative. |
| Operating hours | 08:00–22:00 local time, closing exclusive | Footfall is zero outside operating hours. |
| Weather | Seasonal sinusoid around configured 27°C mean and 5°C amplitude, shared correlated daily anomalies | Generated city weather only; not an Indian weather record or forecast. Rain and humidity are stochastic. |
| Footfall | Store-size baselines 32/48/66 visits per shaped open hour | Morning/evening peaks, weekend and configured synthetic event uplift, rain effect and Poisson noise. Current footfall influences generated demand; inference uses lagged traffic only. |
| Replenishment | Daily review at 05:00; target coverage 1.35 days; order-target jitter 0.82–1.18 | Orders use expected base demand and current eligible stock, not future realized sales. This is a demonstration policy, not a vendor ordering model. |
| Markdown history | Daily SKU/store decision at opening; FEFO expiry bands; limited randomized eligible markdowns | Prices are fixed for that SKU/store for the day. The policy is historical simulation logic, not an optimizer. Quarantined and expired units are never eligible. |
| Price response | Default elasticity 1.25 with small category adjustments | Assumed, not estimated from observational markdown associations. Poisson draws create integer latent hourly demand. |
| Sensors and quarantine | Four zones per store, hourly AR readings; short and extended synthetic excursions; quarantine after 20 degree-hours above a SKU limit; six-hour hold | Temperature limits and exposure rule are configurable demo parameters, not scientific food-safety thresholds. Mendeley has no timestamped sensor series and is not used to fabricate one. |
| Pre-expiry spoilage | Base daily probability 0.025, modified probabilistically by lot age and cumulative exposure, capped at 0.15 | Randomized labels depend on multiple simulated factors; no deterministic temperature threshold alone produces spoilage labels. The probability is not validated food science. |
| Disposal cost | Product-specific configured fraction of synthetic unit cost | Illustrative INR accounting assumption only. |
| Calendar effects | Weekend multiplier 1.12; three configured synthetic event dates with multiplier 1.18 | Event dates are demonstration inputs and are not asserted to be public holidays. |
| Splits | First 63 days train, next 13 validation, final 14 test | Chronological. Full 24-hour lot labels cannot cross a split boundary. Short smoke runs use a proportional chronological split and remain outside final data paths. |

## Features and labels

- The lot table is a receipt ledger. The simulation keeps stock continuous across days and split boundaries.
- `demand_truth.parquet` retains latent demand, realized sales and lost demand independently. POS contains only fulfilled positive sales.
- Lot `demand_target` is the lot's FEFO-allocated sales over the next 24 hours. Lot `spoilage_target` is probabilistic pre-expiry spoilage over the same horizon. Expiry and quarantine disposal have separate `expired_target` and `quarantine_disposal_target` labels.
- `demand_features.parquet` uses sales and footfall lags, pre-interval stock, known markdown and earlier weather. Current-interval demand, sales, footfall, waste and closing stock are target/outcome fields and are excluded from the inference export.
- Current and future weather is not passed into prediction features as a known forecast. Lot features use lagged weather only. Sensor exposure uses only readings observed through the decision timestamp.

