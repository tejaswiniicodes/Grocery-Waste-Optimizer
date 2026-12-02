# Project 24 Phase 2 Completion Report

## Status

Phase 2 synthetic data generation and validation are complete. The generated records are explicitly synthetic and do not represent real grocery stores, actual weather, measured waste, or observed food-safety outcomes. Phase 1 source files were left intact. M5 was skipped because Kaggle access is blocked. No forecasting model, optimizer, dashboard, Spark job, PyTorch model, Numba module, or Phase 3 work was started.

## Actual configuration

- Seed: `42`; simulation: `90` days from `2026-01-01`; local timezone: `Asia/Kolkata`; currency: INR.
- Three fictional stores in the fictional city `Navanagar`; 30 SKUs: Dairy 8, Bakery 6, Fruits 8, Vegetables 8.
- Hours: 08:00–22:00, closing exclusive. Footfall and sensors are hourly; there are four sensor zones per store.
- Inventory policy: FEFO; replenishment review at 05:00 with 1.35 days target coverage and configured target jitter.
- Markdown actions: 0%, 10%, 20%, 25%, 30%, 40%, and 50%; daily store/SKU decisions use opening inventory and expiry only.
- Demand: integer Poisson counts; the price response elasticity is an assumption. A relative in-stock hourly shape was computed from all 4,500,000 FreshRetailNet **training** rows, including 4,203,504 rows with positive in-stock sales. No evaluation rows were opened, and no normalized amount was cast to a unit count.
- Splits: train `2026-01-01` through `2026-03-04` (63 days); validation `2026-03-05` through `2026-03-17` (13 days); test `2026-03-18` through `2026-03-31` (14 days). End boundaries are exclusive at midnight on the following date.

## Generated files and record counts

The 16 manifested data artifacts total **23,902,032 bytes** (about 22.79 MiB). The manifest also records each file's SHA-256, size, row count, provenance, and grain.

| Artifact | Rows |
|---|---:|
| `data/raw/synthetic/products.csv` | 30 |
| `data/raw/synthetic/stores.csv` | 3 |
| `data/raw/synthetic/lots.csv` | 8,029 |
| `data/raw/synthetic/weather.csv` | 270 |
| `data/raw/synthetic/footfall.csv` | 6,480 |
| `data/raw/synthetic/sensors.jsonl` | 25,920 |
| `data/raw/synthetic/markdown_history.csv` | 8,100 |
| `data/raw/synthetic/demand_truth.parquet` | 194,400 |
| `data/raw/synthetic/pos.csv` | 55,426 |
| `data/raw/synthetic/sales_allocations.csv` | 57,621 |
| `data/raw/synthetic/waste_events.csv` | 621 |
| `data/processed/lot_events.parquet` | 66,357 |
| `data/processed/features.parquet` | 14,380 |
| `data/processed/features_inference.parquet` | 14,875 |
| `data/processed/demand_features.parquet` | 194,400 |
| `data/processed/demand_inference_features.parquet` | 194,400 |

Nine SVG validation figures are in `outputs/figures/phase2/`. The five required Phase 2 reports are in `reports/`; their row counts and limitations are described in the report files themselves.

## Inventory, demand and waste results

| Measure | Observed result |
|---|---:|
| Total receipts | 97,163 units |
| Total sold | 95,527 units |
| Closing physical inventory | 409 units |
| Physical waste and disposal | 1,227 units |
| Conservation difference | 0 units |
| Quarantine events / units ever moved to quarantine | 86 / 665 units |
| Closing quarantined inventory | 0 units |
| Expired / temperature-related / other spoilage | 4 / 667 / 556 units |
| POS lines / revenue | 55,426 / INR 3,318,879.75 |
| Latent demand / lost demand | 101,239 / 5,712 units |
| Open store-SKU-hour intervals with lost demand | 3,526 of 113,400 (3.11%) |

Latent hourly demand has 194,400 rows: 58,463 nonzero, mean 0.521 units, median 0, 95th percentile 3, maximum 16. The lot-level 24-hour allocated demand target has 14,380 rows: 13,268 nonzero, sum 92,309 units, median 5, 95th percentile 18, maximum 61. The lot pre-expiry spoilage target has 14,380 rows: 516 nonzero, sum 541 units, median 0, 95th percentile 0, maximum 2. Quarantine disposal has its own target: 76 nonzero rows and 595 units. The expired target has four nonzero rows and four units; this class is too sparse for standalone expiry modeling without further evidence or a justified scenario revision.

## Chronological partitions and leakage controls

| Split | Days | One-hour demand feature rows | Labeled lot feature rows | Inference lot snapshots |
|---|---:|---:|---:|---:|
| Train | 63 | 136,080 | 10,302 | 10,469 |
| Validation | 13 | 28,080 | 1,937 | 2,095 |
| Test | 14 | 30,240 | 2,141 | 2,311 |

The lot target horizon is 24 hours and the demand target horizon is one hour. A lot carries its physical inventory across boundaries. The 495 lot snapshots whose full 24-hour labeled interval would cross a split boundary or simulation end are omitted from the labeled feature table; decision-time copies remain in the inference export. No future weather, sensor reading, sales, waste, demand, or closing stock is present in inference features. Lot demand targets are event-allocated to lots and do not repeat a SKU target across every lot. Probabilistic pre-expiry spoilage, expiry, and quarantine disposal are separate labels.

## Tests and validation

- Test suite: **12 passed**.
- Full disk validation: **29 checks passed, 0 warnings, 0 failures**.
- Python byte-compilation: passed.
- `pip check`: no broken requirements.
- Verified checks include key and foreign-key consistency, receipt and expiry order, positive POS quantities, price and revenue reconciliation, markdown-to-POS matching, POS-to-lot allocations, FEFO replay, quarantine eligibility, per-lot conservation, sensor timezone and interval counts, zero closed-hour footfall, synthetic provenance labels, split boundaries, and inference label separation.
- The seven-day smoke run was written separately under `data/interim/phase2_smoke_7d_seed42/` and passed its own in-memory and on-disk validation.

## Validation issues and fixes

- The first disk-based smoke check found that pandas JSON serialization normalized sensor timestamps to UTC. JSONL output now writes each timestamp as its ISO string with the local `+05:30` offset; the full disk check then passed.
- FoodKeeper has several generic `Milk` records. Its only numeric duration in the selected condition is for ultra-pasteurized milk, which does not match the synthetic standard milk pouch. That product now uses a labeled simulation assumption.
- The initial inference feature builder shared mutable label dictionaries with its inference export. It now copies decision-time rows before adding targets; the leakage test and disk validation both pass.
- No unresolved validation failures remain.

## Implementation and report structure

```text
configs/scenario.yaml
scripts/generate_scenario.py
scripts/validate_synthetic.py
src/grocery_optimizer/scenario/
  catalog.py       calibration.py   demand.py       feature_builder.py
  footfall.py      inventory.py     sensors.py      simulator.py
  validation.py    weather.py       artifacts.py
tests/
  test_scenario.py test_inventory.py test_fefo.py
  test_data_integrity.py test_feature_leakage.py
docs/
  SYNTHETIC_DATA_DICTIONARY.md SYNTHETIC_DATA_GENERATION.md
  SIMULATION_ASSUMPTIONS.md DATA_RELATIONSHIPS.md PHASE2_REPORT.md
reports/
  synthetic_dataset_manifest.csv synthetic_validation_report.csv
  simulation_summary.json calibration_parameters.json data_split_report.json
outputs/figures/phase2/  # nine SVG validation figures
```

## Remaining limitations and Unit I readiness

Demand scale, price elasticity, store sizes, replenishment, weather, footfall, markdown decisions, temperature limits, quarantine rules, disposal costs, and spoilage probabilities are configurable demonstration assumptions. FoodKeeper informs selected shelf-life assumptions only where its numeric unit and storage condition are usable; it does not define actual lot expiry. Mendeley is not converted into a sensor stream. FAO is not used as a lot-level spoilage rate. The 4-unit expiry target is sparse. Synthetic results do not demonstrate forecast accuracy, optimized pricing, or waste reduction.

The receipt ledger, FEFO event allocation, expiry and quarantine states, joins, demand lags, and integrity reports provide inputs for the next Unit I implementation. Units I–V remain future coursework work.
