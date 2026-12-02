# Unit IV Requirement-to-Evidence Mapping

| Unit IV concept | Implementation | Executed evidence | Limit |
|---|---|---|---|
| HDF5 hierarchy, groups, datasets and attributes | `src/grocery_optimizer/storage/hdf5_store.py` | `reports/unit4/storage_validation.json`; HDF5 round-trip test | Stores only bounded Unit IV simulation outputs, never a duplicate of the 4.85M-row source. |
| Chunking, compression and partial reads | HDF5 writer creates gzip row chunks above a size threshold and checks slices | Storage validation report and HDF5 tests | Tiny datasets remain contiguous and uncompressed. |
| Structured NumPy arrays | `src/grocery_optimizer/storage/structured_arrays.py` | `reports/unit4/structured_array_evidence.json`; Unit IV tests | Identifiers use dynamically sized fixed-width UTF-8 bytes. |
| NumPy memory mapping | `src/grocery_optimizer/storage/memmap_store.py` | `outputs/storage/unit4/memmap/inventory_lots.memmap.json`; Unit IV tests | Bounded experiment file, not a production inventory service. |
| CSV/Parquet/HDF5/memmap comparison | `src/grocery_optimizer/storage/benchmarks.py` | `reports/unit4/.../storage_validation.json` | Reports settings, file size and operation medians; peak RSS omitted. |
| Numba `@njit` FEFO and spoilage | `src/grocery_optimizer/simulation/numba_simulator.py` | `reports/unit4/.../simulation_kernel_benchmark.json`; scalar agreement tests | Numeric kernels only; model and DP logic stay in Python. |
| Parallel computing with `prange` | Independent replicate paths in `batch_simulate_parallel` | Benchmark includes thread count, compile time, warm medians and agreement | Parallel speed can be worse than serial for small workloads. |
| Paired waste simulation | `src/grocery_optimizer/simulation/engine.py` | Run summaries, lot ledger, event ledger and paired comparison CSVs | One store and four selected products; all outcomes are synthetic. |
| Baseline versus frozen optimizer | `src/grocery_optimizer/simulation/policies.py` | Decision audit with support, fallback, review and time fields | Supported actions use a hypothetical academic approval assumption. |
| Inventory conservation and FEFO | Existing `scenario.inventory.InventoryLedger` plus compiled allocation audit | `conservation_ok` in per-run summaries and lot rows | Unexpired closing stock stays inventory; it is not reclassified as waste. |
| Financial accounting and paired metrics | `src/grocery_optimizer/simulation/evaluation.py` | `reports/unit4/.../comparison/` | Waste percent null at zero baseline; profit percent only for positive baseline. |
| Shelf life and financial margin figures | `src/grocery_optimizer/simulation/visualization.py` | Fourteen files under `outputs/figures/unit4/` | Margin is synthetic realized gross margin, not a business forecast. |
| Dataset and model integrity | `simulation.runner.verify_prior_integrity` | `reports/unit4/.../integrity_verification.json` | Compares recorded manifests and Unit II artifact hashes against Unit III baseline. |

The actual scope, metrics, negative outcomes, runtime measurements and any unavailable artifacts are recorded in `docs/UNIT4_SIMULATION_ANALYSIS.md` after the final bounded run. No academic marks or real-world waste reductions are claimed.
