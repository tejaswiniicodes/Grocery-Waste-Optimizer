# Submission and execution guide

## Project status

The five syllabus units have implementation and execution evidence in this repository. Unit V external CPU training and held-out evaluation completed in a Linux CPU environment; returned artifacts were checksum-verified and imported. The original Windows limitation remains: Application Control blocks local loading of torch_python.dll (WinError 4551).

The project is published at [tejaswiniicodes/Grocery-Waste-Optimizer](https://github.com/tejaswiniicodes/Grocery-Waste-Optimizer). Before this documentation polish, public main was verified at submission commit 27e061e8228f5c883fac4deebd5aab3c2258a4d6.

## Dataset sample redistribution

The generated samples in `data/samples/fao_food_waste/`, `data/samples/grocery_inventory/`, and `data/samples/kaufland/` are excluded from the current Git tree while their redistribution permissions remain unconfirmed. They are preserved in this local checkout. When the corresponding source files are available under `data/raw/`, regenerate samples with `python scripts/inspect_data.py --samples`; this also refreshes `reports/sample_generation.json`, so retain a copy if the historical generation record must remain unchanged. Untracking these files does not remove copies from previously published Git history. No history rewrite or force-push was performed.

## Unit V training evidence

The external run used PyTorch 2.10.0 CPU with the existing implementation and joint dataset: 7,830 rows with chronological splits of 5,580 train, 1,080 validation, and 1,170 test. Eight epochs completed; validation selected epoch 7. Model reload and inference succeeded for all 1,170 held-out rows.

| Test metric | Result |
|---|---:|
| Demand MAE | 2.98246049 |
| Demand RMSE | 3.89725844 |
| Demand R2 | 0.81939878 |
| Spoilage event precision | 0.11731844 |
| Spoilage event recall | 0.30434783 |
| Spoilage event F1 | 0.16935484 |
| Spoilage event ROC-AUC | 0.66960207 |
| Spoilage event average precision | 0.09685604 |
| Per-unit spoilage F1 | 0 |

Per-unit F1 is a material limitation and should be reported with event-level results. Outputs are synthetic scenarios; risk scores are not validated food-safety probabilities.

## Imported artifacts

- Model weights, feature preprocessor, feature names, and model configuration: outputs/models/unit5/
- Genuine metrics and training history: reports/unit5/neural_metrics.json and reports/unit5/training_history.csv
- Held-out predictions: data/processed/unit5/test_predictions.csv and data/processed/unit5/test_predictions.parquet
- Training and evaluation figures: outputs/figures/unit5/
- Checksums, environment, reload/inference verification, and import record: reports/unit5/

The returned archive's 17 declared artifact checksums were verified. Imported predictions preserve timezone-aware decision timestamps. The preprocessor was fitted with scikit-learn 1.8.0 and joblib 1.5.3. Local versions are scikit-learn 1.9.1 and joblib 1.6.0; compatibility was checked without changing dependencies. Training was performed in the external Linux CPU environment, not Google Colab.

## Reproduction

The runnable CPU notebook and source/data bundle are under colab/. To reproduce in an authorized CPU notebook environment:

1. Upload colab/unit5_training_bundle.zip to colab/unit5_training.ipynb.
2. Run notebook cells in order. It checks dependencies, dataset checksum and split counts, runs the existing training implementation, selects using validation data, evaluates test data, verifies reload/inference, and creates unit5_results.zip.
3. Download the archive and follow the recovery instructions to verify its manifest before importing.

The local Unit V runner is python scripts/run_unit5.py --stage all. Spark and packaging stages succeeded on Windows; PyTorch loading remains blocked by Application Control. Do not interpret external training as a local Windows execution.

## Other measured results

- Unit IV synthetic comparison: waste increased from 167 to 178 units (+6.59%); net contribution increased from INR 57,632.72 to INR 62,995.78 (+INR 5,363.06). This is an unfavorable waste outcome despite the contribution gain.
- Unit II synthetic validation: MAE 0.7386 and RMSE 0.9887 latent hourly demand units. FreshRetailNet validation MAE/RMSE were 0.0589/0.1036 normalized sale units.
- Historical full regression execution: 90 passed, 2 skipped, 0 failed. This was the previous full-suite run; the full suite was not rerun after external training recovery.

See README.md for project overview, figures, unit map, setup, and limitations. See docs/SYLLABUS_MAPPING.md for course evidence.
