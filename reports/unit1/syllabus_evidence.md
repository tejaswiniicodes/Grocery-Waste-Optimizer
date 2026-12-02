# Unit I syllabus evidence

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
