# Grocery Waste & Markdown Pricing Optimizer

![Python](https://img.shields.io/badge/Python-3.12--3.13-3776AB?logo=python&logoColor=white)
![PySpark](https://img.shields.io/badge/PySpark-4.3.0-E25A1C?logo=apachespark&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10.0%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![Project](https://img.shields.io/badge/Project-Academic%20prototype-59636e)

An academic decision-support prototype for grocery perishables. It combines source-aware data validation, FEFO inventory event replay, demand forecasting, finite-horizon markdown optimization, paired waste simulation, Spark processing, and a multi-head demand/spoilage model.

Synthetic scenario results are not evidence of real-store impact, causal price response, or food-safety risk.

## Key features

- Preserve source datasets and keep real normalized sales separate from synthetic unit-level scenarios.
- Validate inventory and sales events with timezone-aware FEFO allocation.
- Compare chronological demand models using leakage-aware preprocessing and validation-only selection.
- Optimize markdown actions with finite-horizon dynamic programming and audit supported actions.
- Simulate paired operating scenarios and demonstrate Parquet, HDF5, structured-array, and memory-mapped storage.
- Compare bounded Spark DataFrame and RDD aggregations, capture a Catalyst plan, and verify a reusable wheel.
- Train a shared-trunk PyTorch model with demand and per-unit spoilage heads.

## Architecture

```mermaid
flowchart LR
    SRC["Source datasets"] --> ACQ["Acquisition, schemas, checksums"]
    SYN["Labeled synthetic scenario"] --> I["Unit I: event ledger, FEFO, features"]
    ACQ --> REAL["FreshRetailNet normalized-sales track"]
    REAL --> II["Unit II: chronological forecasting"]
    I --> II
    II --> III["Unit III: markdown dynamic programming"]
    III --> IV["Unit IV: paired simulation and storage"]
    SYN --> V["Unit V: Spark ETL and joint dataset"]
    I --> V
    V --> NN["PyTorch demand and spoilage model"]
    IV --> EVID["Reports, figures, manifests"]
    NN --> EVID
```

## Syllabus implementation

| Unit | Implementation | Evidence |
|---|---|---|
| I — Data handling | Validated loaders, timezone-aware inventory ledger, FEFO replay, reconciliation, separate labels, leakage-aware features | [Implementation](docs/UNIT1_IMPLEMENTATION.md) · [evidence](reports/unit1/syllabus_evidence.md) |
| II — Statistics and ML | Real normalized-sales benchmark and synthetic hourly demand; chronological validation, diagnostics, persistence | [Implementation](docs/UNIT2_IMPLEMENTATION.md) · [metrics](reports/unit2/metrics.csv) |
| III — Optimization | Finite-horizon markdown dynamic programming, NumPy/Numba experiments, supported-action audit | [Implementation](docs/UNIT3_IMPLEMENTATION.md) · [evidence](reports/unit3/syllabus_evidence.md) |
| IV — Simulation and storage | Paired bounded scenarios, HDF5/structured-array/memmap demonstrations, serial and parallel Numba comparisons | [Implementation](docs/UNIT4_IMPLEMENTATION.md) · [execution summary](reports/unit4/final/unit4_execution_summary.json) |
| V — Distributed processing and deep learning | Spark ETL, RDD/DataFrame comparison, Catalyst plan, verified wheel, joint multi-head PyTorch training | [Implementation](docs/UNIT5_IMPLEMENTATION.md) · [neural metrics](reports/unit5/neural_metrics.json) |

## Measured results

| Area | Result | Scope |
|---|---|---|
| Unit II synthetic forecast | Validation MAE 0.7386; RMSE 0.9887 | Latent hourly demand; 16,380 validation rows |
| Unit II real benchmark | Validation MAE 0.0589; RMSE 0.1036 | FreshRetailNet normalized sale units, not unit sales |
| Unit III pricing demo | Selected 0% markdown vs 20% current; projected profit INR 156.29 and waste 0.076 units | One synthetic S001/BAK001 example; assumption-based |
| Unit IV policy comparison | Waste 167 to 178 units (+6.59%); net contribution INR 57,632.72 to INR 62,995.78 (+INR 5,363.06) | Synthetic 14-day, five-scenario, two-seed evaluation; waste increased |
| Unit V Spark | 8,078 daily rows agreed between Spark and pandas; 90 RDD keys totaled 95,527 units | Bounded synthetic ETL; audit wheel verification passed |
| Unit V PyTorch demand | Test MAE 2.98246049; RMSE 3.89725844; R2 0.81939878 | 1,170 held-out synthetic store/SKU/day rows; external Linux CPU |
| Unit V PyTorch spoilage | Event precision 0.11731844; recall 0.30434783; F1 0.16935484; ROC-AUC 0.66960207; average precision 0.09685604 | Validation-selected threshold; per-unit spoilage F1 is 0 |

The external CPU run used PyTorch 2.10.0, completed eight epochs, selected epoch 7 on validation data, and passed reload and inference on all 1,170 test rows. Windows Application Control still blocks local torch_python.dll loading (WinError 4551). See [Unit V verification](reports/unit5/local_import_verification.json). The historical full regression run reported 90 passed, 2 skipped, 0 failed; the full suite was not rerun after external recovery.

## Project figures

**Unit II — Synthetic daily demand validation**

![Synthetic daily validation forecast](outputs/figures/unit2/synthetic_daily_validation_forecast.png)

**Unit III — Dynamic-programming markdown actions**

![Dynamic programming action heatmap](outputs/figures/unit3/dp_optimal_action_heatmap.png)

**Unit IV — Scenario net contribution**

![Unit IV net contribution by scenario](outputs/figures/unit4/04_net_contribution.png)

**Unit V — Held-out demand predictions**

![Unit V actual versus predicted demand](outputs/figures/unit5/actual_vs_predicted_demand.png)

## Setup and execution

Use Python 3.12 or 3.13. From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

Run an individual unit workflow with its runner:

```powershell
python scripts/run_unit1.py --stage all
python scripts/run_unit2.py --stage all
python scripts/run_unit3.py --stage all
python scripts/run_unit4.py --stage all
python scripts/run_unit5.py --stage all
```

See [Unit IV implementation](docs/UNIT4_IMPLEMENTATION.md) for the bounded scenario command. Unit V CPU training can be reproduced with the [Colab notebook](colab/unit5_training.ipynb) and [training bundle](colab/unit5_training_bundle.zip). On the recorded Windows machine, Application Control blocks local PyTorch DLL loading; use an authorized Linux CPU runtime for that stage. Spark also requires a compatible Java runtime.

## Repository map

```text
configs/                 Dataset and model configuration
data/                    Source, synthetic, and processed datasets
src/grocery_optimizer/   Unit I-V package implementation
scripts/                 Acquisition, validation, and unit runners
tests/                   Data, model, integrity, and execution tests
outputs/                 Models, predictions, figures, and storage demos
reports/                 Metrics, manifests, execution and syllabus evidence
docs/                    Unit notes, data sources, syllabus and viva
colab/                   Unit V CPU notebook and training bundle
```

## Data attribution and limitations

Dataset sources, access notes, and license information are documented in [docs/DATASET_SOURCES.md](docs/DATASET_SOURCES.md). Sources include FreshRetailNet-50K (CC BY 4.0), USDA FoodKeeper (CC0), and a Mendeley cold-chain dataset (CC BY 4.0), alongside Kaggle, Kaufland Datathon, and FAO reference data. The latter sources have dataset-specific access or redistribution caveats; check the source notes before reuse. The generated grocery-inventory, Kaufland, and FAO sample directories are excluded from the current Git tree until redistribution permissions are confirmed; regenerate local samples with `python scripts/inspect_data.py --samples` after the source data are available. No project-wide software license is included.

FreshRetailNet values are globally normalized, not units or INR; stockout observations are censored. FoodKeeper offers general storage guidance, not lot expiry or safety guarantees. The Kaggle inventory reference includes invalid expiration/receipt ordering; Kaufland data include negative sold quantities; the FAO export aggregates literature sources with varying reuse terms. Raw records are preserved and issues are reported rather than silently corrected.

Generated inventory, labels, pricing outcomes, and waste simulations are synthetic. Unit IV improved contribution while increasing waste. Unit V event-level spoilage performance is modest, and per-unit F1 is zero. The spoilage score is not calibrated or validated as a food-safety probability. Markdown projections are not causal effects; recommendations require human review.

For a handoff and artifact inventory, see [SUBMISSION_GUIDE.md](SUBMISSION_GUIDE.md). Course evidence is mapped in [docs/SYLLABUS_MAPPING.md](docs/SYLLABUS_MAPPING.md).
