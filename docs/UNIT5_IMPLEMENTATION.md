# Unit V Implementation and Results

## Status

The Spark ETL, RDD/DataFrame comparison, Catalyst plan capture, audit package, and wheel verification executed successfully. The joint daily training dataset is built and audited. The neural network, training loop, and evaluator are implemented. Windows Application Control blocks the installed PyTorch native DLL (`WinError 4551`). The external ChatGPT Linux CPU run completed under PyTorch 2.10.0. All 17 manifest artifacts were SHA-256 verified and imported. The local CSV export hash matches the run manifest and its 7,830 rows/88 columns match the Parquet data exactly, including chronological splits and all feature/target values. The initial Windows Application Control failure remains recorded in `reports/unit5/unit5_execution_summary.json`.

## Spark ETL, RDD, and Catalyst

`src/grocery_optimizer/distributed/spark_etl.py` reads the Phase 2 POS/products/lots/waste CSVs and sensor JSON Lines with explicit Spark schemas. It validates required keys and duplicate identifiers, uses Asia/Kolkata session timestamps, derives hourly sensor statistics and product-specific temperature excursions, and computes daily store/SKU sales, store revenue, and category sales. The output retains synthetic provenance. Spark's daily store/SKU aggregate was checked against an independent Pandas aggregation.

The bounded run used PySpark 4.3.0, `local[2]`, Python 3.12.14, and Microsoft OpenJDK 25. It read 55,426 POS rows, 25,920 sensor rows, 30 products, 8,029 lots, and 621 waste events. It produced 8,078 daily store/SKU sales rows, 270 daily store revenue rows, 4 category rows, 25,920 hourly sensor rows, and 194,400 hourly product-temperature rows. There were no null key rows or duplicate input identifiers.

`rdd_demo.py` executes `map`, `filter`, `reduceByKey`, `count`, and `collect` on a real Spark RDD. The RDD and equivalent DataFrame each returned 90 store/SKU totals with a total quantity of 95,527; `reports/unit5/spark_summary.json` records that they agree.

The actual `explain("extended")` output is in `reports/unit5/spark_execution_plan.txt`. Its optimized/physical plans show projected CSV read schemas, pushed non-null/positive-quantity filters, a broadcast hash join to product category, and partial/final hash aggregation. These are observations from the saved plan. The Spark transformations ran in Spark; for Windows compatibility, the bounded result frames are collected and persisted as Parquet through PyArrow because the local Hadoop installation has no `winutils.exe`.

## Audit package and wheel

`src/grocery_audit/` exposes inventory conservation validation, sales reconciliation, invalid-quantity detection, expiry/quarantine audit, and source-table integrity checks. Conservation delegates to the existing Unit I lot-ledger reconciler. The Phase 7 runner built `dist/grocery_waste_optimizer-0.1.0-py3-none-any.whl` (185,116 bytes), confirmed that both `grocery_audit` package files are present, installed the wheel into a temporary target without reinstalling dependencies, imported it, and ran `detect_invalid_quantities` against a three-row fixture (two invalid rows). Details are in `reports/unit5/packaging_verification.json`.

## Joint daily dataset and model design

`src/grocery_optimizer/deep_learning/dataset.py` aligns the Unit I hourly demand labels and lot labels to one store/SKU/08:00 decision per local day. The next 24 hours form each target window; the scenario has 14 open selling hours, and closed-hour latent demand labels are zero. Demand labels are summed at SKU/day grain. Lot labels are first collapsed to SKU/day before joining, so demand is never copied across lots. Expired and quarantine-disposal counts remain audit fields and are excluded from spoilage targets and features. Opening stock and quarantine snapshots reconcile with Unit I without mismatches. Chronological train/validation/test windows are kept separate and no split-crossing window is retained.

The persisted joint dataset has 7,830 rows: 5,580 train, 1,080 validation, and 1,170 test. There are 514 store/SKU/day spoilage-event positives across the splits (378/67/69); the corresponding saleable exposure is 90,443/17,506/19,148 units. The spoilage head is trained on spoilage units divided by saleable opening units with binomial exposure weighting, following the blueprint's lot-count semantics. Its binary event flag is retained for event-level evaluation. These labels are synthetic scenario outputs.

`DemandSpoilageNetwork` uses a shared `Linear(n,64) → ReLU → Linear(64,32) → ReLU` trunk with a scalar Softplus demand head and a scalar raw-logit spoilage head. Inference applies sigmoid to the logits. The CPU trainer uses `Dataset`, `DataLoader`, Adam (`lr=0.001`), SmoothL1 demand loss and exposure-weighted `BCEWithLogitsLoss`; both task weights are 1.0. It bounds training to 8 epochs, seeds Python/NumPy/Torch, fits preprocessing on training rows only, uses a training-only positive weight capped at 25, and selects the best combined validation loss with early stopping. Evaluation code selects thresholds on validation only, then reports test MAE/RMSE/R² and event/per-unit classification metrics against same-grain training baselines.

The intended model artifacts are `outputs/models/unit5/demand_spoilage_model.pt`, `feature_preprocessor.joblib`, `feature_names.json`, and `model_config.json`; the verified checkpoint and fitted preprocessor are stored under `outputs/models/unit5/`. External reload/inference passed on all 1,170 held-out rows. In this Windows environment, the preprocessor loaded and transformed 1,170 rows to 55 features with scikit-learn 1.9.1/joblib 1.6.0; it emitted expected version-mismatch warnings because it was fitted with scikit-learn 1.8.0/joblib 1.5.3. The environment was not changed. Local PyTorch weight reload remains blocked by Application Control (`WinError 4551`). In particular, the synthetic spoilage score is not a validated food-safety probability.

## Evidence and commands

Run the bounded workflow from the project root:

```powershell
.\.venv\Scripts\python.exe scripts\run_unit5.py --stage all
```

Individual stages are `spark`, `train`, `evaluate`, and `package`. On the current machine, `all` exits with a partial status because training is blocked, while Spark and packaging complete. Useful evidence files are:

- `reports/unit5/unit5_execution_summary.json`
- `reports/unit5/spark_summary.json`
- `reports/unit5/spark_execution_plan.txt`
- `data/processed/unit5/joint_dataset_audit.json` and `data/processed/unit5/joint_daily_dataset.parquet`
- `reports/unit5/packaging_verification.json`
- `reports/unit5/neural_metrics.json`
- `reports/unit5/integrity_verification.json`

The integrity check verified all 9 Phase 1 and 16 Phase 2 manifest entries, source checksums, and all 26 Unit II model artifacts. Unit I–IV outputs and the Unit IV result were not regenerated by this phase. Synthetic data and feature/label assumptions limit interpretation; the model is academic decision support, not an autonomous pricing or food-safety service.
