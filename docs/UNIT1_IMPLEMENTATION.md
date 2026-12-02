# Phase 3 — Unit I implementation

## Scope

Unit I adds an object-oriented inventory ledger and validated data-handling pipeline over the existing Phase 2 files. It writes only to `data/processed/unit1/` and `reports/unit1/`. Phase 1 inputs and Phase 2 data, manifests, and generation behavior remain reference-only.

This implementation does not train models, optimize prices, simulate a new scenario, or claim real food-safety limits. The `20 degree-hour` quarantine threshold, six-hour hold, and each product's `temp_limit_c` are existing synthetic scenario assumptions used for a teaching replay and controlled fixture.

## Run commands

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts\run_unit1.py --stage validate
.\.venv\Scripts\python.exe scripts\run_unit1.py --stage ledger
.\.venv\Scripts\python.exe scripts\run_unit1.py --stage features
.\.venv\Scripts\python.exe scripts\run_unit1.py --stage demo
.\.venv\Scripts\python.exe scripts\run_unit1.py --stage all
```

`features` and `all` run their validation and ledger prerequisites. The `demo` stage is isolated and does not update replay inputs. The train sample is the only FreshRetailNet sample opened; `freshretailnet_eval_sample.parquet` is not loaded.

## Object model

- `Product` is an immutable product master with SKU, category, prices, shelf life, storage zone, and product temperature limit.
- `InventoryLot` composes a `Product`, has timezone-aware receipt/expiry timestamps, and keeps physical and quarantined quantities private. Public properties expose quantities without allowing outside assignment.
- `BatchLedger` owns products and lots, replays events, and offers strict FEFO sale allocation. Its sale method preflights all available stock before mutating any lot.
- The exception hierarchy distinguishes malformed input, inventory state, expiry, insufficient stock, quarantine, and cold-chain threshold failures.

`remaining_shelf_life(at)` always requires a caller-supplied timestamp. A lot is expired at `at >= expiry_at`. Sale methods check expiry before decrementing stock and never consume quarantined units.

## Loader contract

`DataLoader` is an abstract base class. `CSVLoader`, `JSONLinesLoader`, and `ParquetLoader` override the format reader and inherit common schema checks. `loader_for()` selects a subclass by file extension. Each call can validate required columns, key uniqueness, non-null identifiers, and timestamp columns. Timestamp values are parsed strictly and converted to the configured project timezone. Missing files, columns, keys, or malformed timestamps raise `DataValidationError`; rows are never silently dropped.

## Event replay and accounting

The main replay sorts `lot_events.parquet` by `event_ts` then `event_sequence`. Domain object quantities begin at zero; receipt events add the actual received quantity. For each event, computed physical and saleable quantities are checked independently against `stock_before`, `stock_after`, `saleable_before`, and `saleable_after`.

The POS stream is not applied on top of the lot-level SALE events. A separate FEFO verification lane skips those SALE movements, replays receipts and non-sale movements, reads each POS event once, recalculates its allocation, and compares the result to `sales_allocations.csv`. If one POS event spans multiple lots, the event sequence of its first lot-level SALE row defines the ordering of that POS event; the later SALE rows are not replayed as separate POS transactions.

Physical conservation is calculated per lot and store as:

```text
opening + receipts - sales - spoilage - expiry - disposal - closing = 0
```

Opening quantities are zero because each lot's first physical movement is a receipt. Quarantine moves stock from saleable to quarantined state and is not itself physical waste. Its eventual DISPOSAL removes the physical units. The reconciliation report includes the independent lot and store rows.

## Cold-chain exception handling

`SpoilageThresholdError` carries store, SKU, lot, observed temperature, accumulated degree-hours, threshold, timestamp, and reason. The hourly sensor convention counts each reading's positive excess over the product's `temp_limit_c` as one degree-hour interval, including the reading at receipt. The historical reconstruction ends when a lot is quarantined, depleted, or expires. In the current source it identifies 86 threshold-crossing lots; all 86 correspond to recorded quarantine lots. Rebuilt snapshot exposure differs from Phase 2 by at most floating-point rounding (`1.6e-14` degree-hours).

The controlled fixture uses a Dairy product from the product table and the configured threshold. It shows four distinct actions: exception, quarantine, rejected sale, and disposal after the configured hold. Those rows use `origin=controlled_demo`; source data is untouched. These values demonstrate code paths only and are not operational food-safety guidance.

## Feature and label boundaries

`hourly_sales_long.parquet` is made by expanding the train sample's `hours_sale` and `hours_stock_status` arrays into wide columns and melting each with `pd.melt()`. Both long tables are aligned by sample row and hour. The `normalized_hourly_sale` value remains normalized; `stockout_censored` retains the source's status-1 censoring indicator; `markdown_fraction=1-discount` preserves source semantics. No synthetic SKU/store key is fabricated for the real benchmark.

The inventory schedule comes from the Phase 2 inference feature keys. Lot, product, and store enrichment uses validated many-to-one joins. Markdown uses a backward as-of join with a 24-hour tolerance. Sensor readings use a backward as-of join with a two-hour tolerance and retain latest/matched timestamps plus missing/stale flags. Footfall is joined using `hour_ts + 1 hour`, so an interval is available only after it is complete, with the same two-hour tolerance. Weather features use the prior calendar day.

The demand feature table starts from the inference schedule and derives sales lags from POS observations. `shift(1)`, `shift(24)`, and a 168-interval rolling mean with `shift(1)` exclude the current interval. No future sensor, footfall, markdown, or weather match is allowed. `joined_features.parquet` and `demand_features.parquet` contain predictors only. Outcomes are separately stored in `lot_labels.parquet` and `demand_labels.parquet`.

## Outputs

| Path | Grain / purpose |
|---|---|
| `data/processed/unit1/inventory_snapshot.parquet` | Replayed lot state at each Phase 2 inference decision time, enriched with master and historical context. |
| `data/processed/unit1/hourly_sales_long.parquet` | Real FreshRetailNet train sample, one source row/hour, normalized values and censoring flags. |
| `data/processed/unit1/joined_features.parquet` | Lot-level inference features; no targets. |
| `data/processed/unit1/demand_features.parquet` | Store/SKU/hour inference features with safe lags; no targets. |
| `data/processed/unit1/lot_labels.parquet`, `demand_labels.parquet` | Separate outcome tables keyed for explicit joins. |
| `data/processed/unit1/store_summary.csv`, `product_summary.csv` | Store and SKU sales, revenue, markdown, waste, inventory, and exposure summaries. |
| `data/processed/unit1/category_summary.csv`, `daily_summary.csv` | Category and daily sales/waste trends. |
| `reports/unit1/validation_report.json` | Input contracts, invariants, assumptions, and Phase 1/2 manifest checksums. |
| `reports/unit1/reconciliation_report.csv` | Per-lot and per-store physical quantity conservation. |
| `reports/unit1/event_replay_audit.csv` | Calculated state versus the event stream's recorded before/after values. |
| `reports/unit1/exception_audit.csv` | Rejected operations, duplicate/invalid checks, threshold findings, and controlled demo. |
| `reports/unit1/join_audit.json` | Join cardinality, unmatched/stale counts, and any future match count. |
| `reports/unit1/syllabus_evidence.md` | Requirement-to-artifact evidence map. |

## Interpretation limits

The synthetic replay is a software exercise. FreshRetailNet hourly values are normalized benchmark observations, not grocery unit sales. The synthetic POS, lot, sensor, and waste streams remain separately labeled; their identifiers are not joined to real benchmark IDs. A difference between reconstructed sensor exposure and the Phase 2 quarantine events is an audit finding, not a measured incident or a reason to rewrite source events.
