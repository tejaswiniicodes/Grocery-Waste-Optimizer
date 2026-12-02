# Unit V Google Colab CPU bundle

This bundle contains only the existing Unit V deep-learning source modules, the existing synthetic joint daily dataset and audit, the focused neural tests and the dependencies/configuration needed to train and evaluate it. It does not contain source acquisition data, credentials, Spark inputs, or real-world benchmark datasets.

## Run

1. Open `unit5_training.ipynb` in Google Colab (File → Upload notebook). Select a CPU runtime (Runtime → Change runtime type → CPU).
2. Choose Runtime → Run all. The first code cell asks you to upload `unit5_training_bundle.zip`. Upload this bundle.
3. Let every cell finish. The notebook verifies the bundle and dataset checksum, preserves the saved chronological splits, trains for at most eight epochs, selects/evaluates using the existing validation/test implementation, runs the focused existing neural tests, then creates and downloads `unit5_results.zip`.
4. Save the downloaded ZIP. In the local project root, run:

   `python scripts/import_unit5_results.py "C:\path\to\unit5_results.zip"`

The importer verifies the archive manifest and checksums, requires the original local dataset checksum/splits to match, imports only Unit V result paths, and updates the Unit V documentation to report Colab success while retaining the Windows Application Control blocker as the local-runtime limitation. It cannot import results until you execute the notebook and download the genuine results ZIP.

No credentials or unrelated datasets are needed. Keep the notebook on CPU; the training implementation also explicitly selects CPU.
