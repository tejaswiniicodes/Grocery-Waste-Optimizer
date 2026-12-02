# Submission and execution guide

## Current status

- Units I–IV and Unit V Spark/RDD/DataFrame/Catalyst plus wheel verification have recorded local evidence.
- Unit IV's recorded synthetic comparison increased waste from 167 to 178 units (+6.59%) and improved net contribution by INR 5,363.06. This is not a real-store outcome.
- Unit V external CPU training/evaluation completed and its artifacts were checksum-verified and imported. PyTorch 2.10.0, 8 epochs, best validation epoch 7; demand test MAE/RMSE/R² 2.9825/3.8973/0.8194; event-spoilage F1 0.1694. Per-unit spoilage F1 is 0. Windows Application Control still blocks local PyTorch DLL/model reload (WinError 4551). See `reports/unit5/local_import_verification.json`.
- Historical full-suite result: 90 passed, 2 skipped, 0 failed. The full suite was not rerun after external training recovery.

## Unit V Colab recovery

1. Open `colab/unit5_training.ipynb` in Google Colab.
2. Run the notebook cells in order and upload `colab/unit5_training_bundle.zip` when prompted.
3. Download the generated `unit5_results.zip` from the final notebook cell.
4. From the repository root, import and validate the returned archive:

   ```powershell
   .\.venv\Scripts\python.exe scripts/import_unit5_results.py C:\path\to\unit5_results.zip
   ```

5. Review the imported report and artifacts under `reports/unit5/`, `outputs/models/unit5/`, `outputs/predictions/unit5/`, and `outputs/figures/unit5/`. The importer rejects invalid or incomplete results; update project status only after successful import.

## Git status

The local repository is initialized on `main`. The local repository is on `main` with the submission commit. The intended public repository is `tejaswiniicodes/Grocery-Waste-Optimizer`; push is pending because the local GitHub CLI reports an invalid token for that account. The full staged-file audit is in this submission record; the project worktree is clean after the commit.
