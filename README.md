# Real-Time Grocery Perishable Waste & Markdown Pricing Optimizer

**Project 24 · B.Tech CSE (Honors in AI & ML) · Ramdeobaba University**  
**Subject:** Advanced Python for Machine Learning · **Course:** 25CS03HT0301  
**Assessment:** 30 marks, Units I–V (6 marks each)

## Objective

The proposed project studies grocery demand and future expiry-aware markdown decisions. It combines a real demand benchmark with separately labeled inventory and spoilage scenarios. It is an academic prototype, not a food-safety system or autonomous pricing service.

## Current scope and status

This checkout contains Phase 1 source acquisition, the Phase 2 synthetic scenario, and implementations for Syllabus Units I–V (Phases 3–7). Unit I adds validated CSV/JSONL/Parquet loaders, a timezone-aware lot ledger, FEFO replay and reconciliation, leakage-aware pandas features, separate labels, and a controlled spoilage-exception fixture. Unit II adds a real normalized-sales benchmark, synthetic hourly demand models, chronological validation, diagnostics, model persistence and a forecast interface. Unit III adds finite-horizon markdown dynamic programming, NumPy reward arrays, memory-layout experiments, a Numba CPU kernel, and a supported-action audit. Unit IV adds paired bounded waste simulation, HDF5/structured-array/memmap storage, Numba `njit` kernels, parallel numeric replicas and figures. Unit V adds bounded local Spark ETL, an RDD/DataFrame comparison, Catalyst plan capture, a reusable audit wheel and a joint demand/per-unit-spoilage PyTorch implementation. The actual Unit V Spark and package evidence is in `reports/unit5/`; Windows Application Control blocks the installed PyTorch DLL locally. External CPU training/evaluation completed in the ChatGPT Linux sandbox and the returned artifacts are checksum-verified and imported; the platform-specific Windows blocker remains. Phase 1 source outcomes and measured row counts remain in `reports/acquisition_report.json`, `reports/dataset_manifest.csv`, and `docs/DATASET_ANALYSIS.md`.

The implementation blueprint is preserved in `docs/blueprint/`. Its page 9 contracts are summarized in `docs/DATASET_GAPS.md`.

## Dataset sources

The full source, license, and limitation notes are in [`docs/DATASET_SOURCES.md`](docs/DATASET_SOURCES.md). Sources include FreshRetailNet-50K, the Kaggle grocery inventory dataset, USDA FoodKeeper, retail cold-case temperature observations from Mendeley Data, the Kaufland Datathon 2020 files, FAO's Food Loss and Waste database, and Kaggle's M5 competition.

## Environment setup

The bundled environment is Python 3.12.14 and the project venv uses Python 3.12. The Unit II SciPy pin requires Python 3.12 or later, so use Python 3.12 or 3.13 on other machines.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Unit V local Spark uses a Java runtime supported by the selected Spark release. The verified environment used Microsoft OpenJDK 25 and PySpark 4.3.0. On this Windows checkout, the Spark runner uses the filesystem's short path aliases for Spark, Java, and temporary files because the workspace path contains spaces.

If Python 3.12 is unavailable, use Python 3.13 and `py -3.13`.

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The exact dependency versions are pinned in `requirements.txt`. Kaggle datasets require the Kaggle account's API credentials; keep them outside the repository. Kaggle competition downloads may also require manual rules acceptance.

`xlrd` is included to inspect USDA's legacy `.xls` source workbook; `openpyxl` reads `.xlsx` workbooks.

## Acquisition and audit commands

From the project directory with `.venv` active:

```bash
python scripts/download_data.py --all
python scripts/download_data.py --dataset freshretailnet
python scripts/inspect_data.py --samples
python scripts/validate_data.py
```

The downloader supports each dataset ID shown in `configs/datasets.yaml`. It uses the Hugging Face Hub, KaggleHub, official USDA resources, Mendeley Data's public download route, the public Kaufland case resources, the FAO interactive source, and Kaggle's competition API. It writes an acquisition report, checksum manifest, and download log; continues to remaining datasets after a source fails; and refuses to save HTML error pages as data files. See `docs/DATASET_SOURCES.md` for actual outcomes and access requirements.

`inspect_data.py --samples` preserves FreshRetailNet's train/eval separation and selects complete histories for fixed store/product pairs with seed 42. Other sampled files remain separate by source. The samples are derived only from local downloaded records.

## Project structure

```text
Grocery-Waste-Optimizer/
├── configs/                 # dataset sources and Unit II–III settings
├── data/
│   ├── raw/                 # ignored by Git; unchanged source files
│   ├── interim/             # temporary validation work
│   ├── processed/           # source-separated Phase 2 and Unit I–V outputs
│   └── samples/             # reproducible, source-separated samples
├── docs/                    # blueprint, implementation notes, analysis, viva, syllabus map
├── outputs/                 # Unit II/III/V models and Unit II–V figures
├── reports/                 # acquisition, validation, and Unit I–V evidence
├── scripts/                 # acquisition, validation, and Unit I–V runners
├── src/                     # scenario, Unit I–V package modules
├── dist/                    # verified grocery_audit wheel
├── tests/                   # Phase 1–7 data, integrity, modeling, and execution tests
├── requirements.txt
└── pyproject.toml
```

## Dataset limits and data provenance

- FreshRetailNet `sale_amount` and `hours_sale` are globally normalized, not actual unit quantities or INR. Its `discount` field is a price ratio (`1.0` means full price); use `1 - discount` for the markdown fraction. Stockout observations are censored.
- FoodKeeper provides general storage recommendations, not batch expiry dates or food-safety guarantees.
- Mendeley has case/position temperature summaries but no raw timestamps or sensor IDs; it is not spoilage-label data and does not identify FreshRetailNet lots or stores.
- The Kaggle grocery inventory reference has 496 rows where expiration precedes receipt and one missing category value. Kaufland has four negative sold_qty values; all are preserved and flagged.
- FAO observations are aggregated literature/reference measurements, not lot-level retail waste. The local export includes broad group rows and lacks an explicit unit column.
- M5 is a backup demand benchmark and may require account access and competition-rule acceptance.
- No unrelated datasets are joined by fabricated IDs. Any future synthetic price, expiry, cost, footfall, sensor, or spoilage data must be labeled synthetic and remain separate from measured source rows.

## Remaining access steps

- **USDA FoodKeeper JSON (optional):** The official XLS is already local and inspected. The official JSON endpoint returned HTTP 403 in this environment. If you need the companion JSON, download it from the [Data.gov catalog](https://catalog.data.gov/dataset/fsis-foodkeeper-data), place it in `data/raw/foodkeeper/`, then rerun `python scripts/download_data.py --dataset foodkeeper` followed by inspection and validation. The downloader recognizes valid pre-staged source files.
- **M5:** Sign in to Kaggle, accept the [competition rules](https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules), configure Kaggle API credentials locally, and rerun `python scripts/download_data.py --dataset m5_forecasting`. Keep `kaggle.json` outside Git.

## Validation and analysis

`reports/dataset_analysis.json`, `docs/DATA_DICTIONARY.md`, and `reports/dataset_manifest.csv` capture local schemas and measured file statistics. `reports/dataset_validation.csv` and `reports/validation_details/` record dataset-specific checks, including normalized sales, inventory date/quantity issues, and temperature timestamps/intervals when those fields exist. Raw files are never corrected in place.

See [`docs/DATASET_GAPS.md`](docs/DATASET_GAPS.md) for the attribute-to-source mapping and proposed future data contracts. See [`docs/SYLLABUS_MAPPING.md`](docs/SYLLABUS_MAPPING.md) for current evidence and remaining work across all five syllabus units.

## Phase 2 status

Phase 1 source acquisition, schema inspection, and validation remain intact. Phase 2 adds a reproducible, reference-informed synthetic scenario under `data/raw/synthetic/` and `data/processed/`, with its inventory event ledger, FEFO POS allocation, demand and spoilage targets, inference exports, calibration record, validation report, split report, manifest, and SVG data-quality figures. All generated rows are explicitly labeled `origin=synthetic`.

The FreshRetailNet `train.parquet` split informs only a relative in-stock hourly profile; its normalized values are not treated as grocery unit counts. Numeric FoodKeeper guidance is used only for unambiguous product/storage matches. Other source datasets remain in their original context. M5 remains blocked. The 90-day synthetic data are inputs for future work, not trained model or measured waste-reduction results.

See [`docs/SYNTHETIC_DATA_GENERATION.md`](docs/SYNTHETIC_DATA_GENERATION.md), [`docs/SYNTHETIC_DATA_DICTIONARY.md`](docs/SYNTHETIC_DATA_DICTIONARY.md), [`docs/SIMULATION_ASSUMPTIONS.md`](docs/SIMULATION_ASSUMPTIONS.md), [`docs/DATA_RELATIONSHIPS.md`](docs/DATA_RELATIONSHIPS.md), and [`docs/PHASE2_REPORT.md`](docs/PHASE2_REPORT.md) for the generation contract and evidence.

## Phase 3 — Unit I

Run `.\.venv\Scripts\python.exe scripts\run_unit1.py --stage all` to validate the source contracts and manifests, replay the lot ledger, build isolated Unit I feature/audit outputs, and execute the controlled exception demo. Outputs stay under `data/processed/unit1/` and `reports/unit1/`; Phase 1 and Phase 2 sources are not regenerated. See [`docs/UNIT1_IMPLEMENTATION.md`](docs/UNIT1_IMPLEMENTATION.md), [`docs/UNIT1_CLASS_DIAGRAM.md`](docs/UNIT1_CLASS_DIAGRAM.md), and [`docs/UNIT1_VIVA.md`](docs/UNIT1_VIVA.md).

## Phase 4 — Unit II

Run the full Unit II workflow from the project root:

```powershell
.\\.venv\\Scripts\\python.exe scripts\\run_unit2.py --stage prepare
.\\.venv\\Scripts\\python.exe scripts\\run_unit2.py --stage eda
.\\.venv\\Scripts\\python.exe scripts\\run_unit2.py --stage train
.\\.venv\\Scripts\\python.exe scripts\\run_unit2.py --stage evaluate
.\\.venv\\Scripts\\python.exe scripts\\run_unit2.py --stage demo
```

Use `--stage all` to run these stages in sequence, or add `--development` for a smaller fixed entity subset. `train` selects models from validation only and records the final configuration before `evaluate` reads the FreshRetailNet evaluation sample. The real track predicts continuous normalized sales only on fully available observations; status-1 stockouts are censored and reported separately. The synthetic hourly target is latent integer demand. The separate lot target is FEFO-allocated sales, not SKU demand. Markdown curves are simulation-based associations and are not causal counterfactuals.

Unit II outputs are under `data/processed/unit2/`, `outputs/models/unit2/`, `outputs/figures/unit2/`, and `reports/unit2/`. See [`docs/UNIT2_IMPLEMENTATION.md`](docs/UNIT2_IMPLEMENTATION.md), [`docs/UNIT2_MODEL_ANALYSIS.md`](docs/UNIT2_MODEL_ANALYSIS.md), [`docs/UNIT2_VIVA.md`](docs/UNIT2_VIVA.md), and [`reports/unit2/syllabus_evidence.md`](reports/unit2/syllabus_evidence.md).

## Phase 5 — Unit III: Dynamic Markdown Pricing Optimization

Run the complete Unit III workflow from the project root:

```powershell
.\.venv\Scripts\python.exe scripts\run_unit3.py --stage all
```

Individual stages are `optimize`, `memory`, `benchmark`, and `demo`; add `--development` for the smaller fixed fixture when iterating. The optimizer reuses the saved Phase 4 synthetic HistGradient model and the Unit I lot snapshot. It proposes a human-reviewed, daily markdown schedule for a shared store/SKU demand forecast and allocates demand FEFO across eligible lots. It is scenario-based decision support: it does not estimate causal markdown effects or certify food safety.

Unit III outputs are under `data/processed/unit3/`, `outputs/figures/unit3/`, and `reports/unit3/`. Start with [`docs/UNIT3_IMPLEMENTATION.md`](docs/UNIT3_IMPLEMENTATION.md), [`docs/UNIT3_OPTIMIZER_ANALYSIS.md`](docs/UNIT3_OPTIMIZER_ANALYSIS.md), [`docs/UNIT3_VIVA.md`](docs/UNIT3_VIVA.md), and [`reports/unit3/syllabus_evidence.md`](reports/unit3/syllabus_evidence.md). Unit I–III evidence supports coursework and does not guarantee an academic mark.

## Phase 6 — Unit IV: Storage, Simulation and Visualization

Run a separate small development workflow first, then the bounded 14-day paired evaluation:

```powershell
.\.venv\Scripts\python.exe scripts\run_unit4.py --stage all --development
.\.venv\Scripts\python.exe scripts\run_unit4.py --stage all --scenario normal overstock low_demand short_shelf_life cold_chain_disruption --seed 42 101 --days 14
```

The default evaluation preselects S001 and DAI001, BAK001, FRU001 and VEG001 from 2026-04-01. The command above uses all five configured stress scenarios and two seeds; it can be narrowed with `--scenario`, `--seed` and `--days`. Unit IV compares the Phase 2 current-inventory markdown rule with the frozen Unit II model and Unit III optimizer using common exogenous paths, a one-day receding horizon and logged fallbacks. Supported suggestions are applied only under a hypothetical approval assumption. HDF5 stores are grouped by scenario, seed and policy; structured NumPy and memmap demonstrations are independently validated. The numerical benchmark compares scalar Python, NumPy, serial Numba and parallel Numba.

Results are saved under `outputs/unit4/`, `outputs/storage/unit4/`, `outputs/figures/unit4/` and `reports/unit4/`. See [`docs/UNIT4_IMPLEMENTATION.md`](docs/UNIT4_IMPLEMENTATION.md), [`docs/UNIT4_SIMULATION_ANALYSIS.md`](docs/UNIT4_SIMULATION_ANALYSIS.md), [`docs/UNIT4_VIVA.md`](docs/UNIT4_VIVA.md), and [`reports/unit4/syllabus_evidence.md`](reports/unit4/syllabus_evidence.md). All Phase 6 business outcomes are synthetic and do not establish real-world waste reduction or causal price response.

Verification commands:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m compileall -q src scripts tests
.\.venv\Scripts\python.exe -m pip check
```

## Phase 7 — Unit V: Spark, Packaging and PyTorch

Run the bounded Unit V workflow with `python scripts/run_unit5.py --stage all`; individual stages are `spark`, `train`, `evaluate`, and `package`. Spark 4.3.0 ran locally, its RDD and DataFrame totals agreed, and the actual Catalyst plan is saved in `reports/unit5/spark_execution_plan.txt`. The audit wheel and installation check are recorded in `reports/unit5/packaging_verification.json`. The joint-grain dataset has 7,830 store/SKU/day rows with chronological partitions. The checked-in PyTorch code uses train-only preprocessing, a Softplus demand head, and an exposure-weighted per-unit spoilage head. On this Windows machine, Application Control blocks `torch_python.dll`; the original Windows run was blocked and remains recorded in `reports/unit5/unit5_execution_summary.json`. External Linux CPU training/evaluation artifacts have now been checksum-verified and imported. The dataset CSV exactly matches the local Parquet rows, features, labels, order, and splits. See `reports/unit5/local_import_verification.json`. See `docs/UNIT5_IMPLEMENTATION.md`, `docs/UNIT5_VIVA.md`, and `reports/unit5/syllabus_evidence.md`. Units I–IV evidence and the unfavorable Unit IV waste result remain unchanged. No API or dashboard is included. A local submission commit contains the imported results; remote publication is pending valid authentication to `tejaswiniicodes`.

## Submission status and measured results

- **Unit II forecasting:** On the 16,380-row synthetic validation split, the selected `synthetic_hist_gradient` model recorded MAE 0.7386 and RMSE 0.9887 latent demand units/hour. On 19,593 fully available FreshRetailNet validation rows, `real_ols` recorded MAE 0.0589 and RMSE 0.1036 in normalized sale units; these are not unit sales. Results are in `reports/unit2/metrics.csv`.
- **Unit III pricing:** The saved synthetic S001/BAK001 demo (2026-03-05) selected a 0% markdown from a 20% current markdown. Its projected net profit was INR 156.29 and projected within-horizon waste was 0.076 units. This is an illustrative, assumption-based decision-support result, not a realized or causal price effect; see `reports/unit3/optimization_summary.json`.
- **Unit IV simulation:** In the bounded synthetic comparison, baseline waste was 167 units and optimized-policy waste was 178 units (+6.59%). Net contribution rose from INR 57,632.72 to INR 62,995.78 (+INR 5,363.06). Unsupported-forecast fallback rate was 50.71%. These measured simulation outputs are not real-store results; see `reports/unit4/final/unit4_execution_summary.json`.
- **Unit V Spark and packaging:** Spark/RDD/DataFrame/Catalyst execution and the isolated audit-wheel verification passed. The wheel is retained locally at `dist/grocery_waste_optimizer-0.1.0-py3-none-any.whl` (185,116 bytes) and excluded from Git as a reproducible build artifact.
- **Unit V PyTorch:** Verified external CPU run used PyTorch 2.10.0, trained for 8 epochs, and selected epoch 7 using validation data. Held-out demand MAE/RMSE/R² were 2.9825/3.8973/0.8194; event-spoilage precision/recall/F1/ROC-AUC were 0.1173/0.3043/0.1694/0.6696. Per-unit spoilage F1 is 0. Model reload and inference passed on all 1,170 test rows in the external runtime. Windows Application Control still blocks local `torch_python.dll` loading (WinError 4551). See `reports/unit5/local_import_verification.json`.
- **Regression evidence:** The historical full suite result is 90 passed, 2 Torch-dependent skips, and 0 failed; the full suite has not been rerun after this recovery. Final lightweight checks passed: `compileall` completed, and `pip check` found no broken requirements.

Git was initialized locally on `main`; no remote, commit, or push is configured. Use [SUBMISSION_GUIDE.md](SUBMISSION_GUIDE.md) for final review and push preparation.
