# Unit IV — High-Performance Storage, Simulation and Visualization

Phase 6 adds a bounded synthetic simulation that compares the Phase 2 current-inventory expiry-band markdown rule with the frozen Unit II demand model and Unit III dynamic-programming optimizer. It does not regenerate Phase 2, retrain Unit II, alter Unit III, publish prices, or claim measured retail impact.

## Run commands

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts\run_unit4.py --stage demo --development
.\.venv\Scripts\python.exe scripts\run_unit4.py --stage storage --development
.\.venv\Scripts\python.exe scripts\run_unit4.py --stage simulate --development
.\.venv\Scripts\python.exe scripts\run_unit4.py --stage all --development
.\.venv\Scripts\python.exe scripts\run_unit4.py --stage all --scenario normal overstock low_demand short_shelf_life cold_chain_disruption --seed 42 101 --days 14
```

The last command is the bounded evaluation: one predeclared store, four products (first catalog SKU from Dairy, Bakery, Fruits and Vegetables), five synthetic scenarios, seeds 42 and 101, and 14 days beginning 2026-04-01. Increase to the five configured seeds only when runtime is acceptable. Development outputs live in separate `development` folders. CLI flags can narrow scenarios, seeds and duration; results are written as Parquet tables and JSON/CSV reports under `outputs/unit4/` and `reports/unit4/`.

## Simulation and paired policies

The engine in `src/grocery_optimizer/simulation/engine.py` calls the existing catalog, weather, footfall, sensor, demand and `InventoryLedger` implementations. It uses the Phase 2 event order: 05:00 replenishment; hourly temperature exposure; expiry; quarantine and due disposal; one store/SKU price decision at opening; price-responsive hourly demand and FEFO sales; and 23:00 pre-expiry spoilage. The starting inventory is zero for both policies. Receipts use the same configured coverage, keyed order jitter, and shelf-life jitter; quantities can differ only because each policy has a different current inventory state.

The baseline invokes the Phase 2 `_markdown` rule on current eligible lots at the current open interval. The optimized policy calls `optimize_markdown` with current physical, saleable and quarantined inventory plus lagged sales, footfall and prior-day weather. Unit IV uses a one-day receding horizon (`configs/unit4_optimization.yaml`) after a three-day timing probe showed that the longer horizon was too expensive for the predeclared paired experiment. A supported action is applied only under the simulation's explicitly hypothetical approval assumption; human review remains required. Unsupported forecasts, state limits, expiry boundaries and optimizer exceptions fall back to the existing eligible Phase 2 rule and are logged. No eligible stock is a no-sale decision.

Random inputs are reproducible and keyed by seed, scenario, namespace, store, SKU, timestamp and lot where appropriate. Weather, traffic and sensors are generated once per scenario/seed and passed to both policies. Demand uses the existing Phase 2 expected-demand mechanism, including its assumed price response, followed by a Poisson count draw from the same scenario/seed/store/SKU/hour key in both policies. The expected count changes with the price, so realized demand can also change. Current-day realized weather and footfall, scenario demand multipliers, demand outcomes and spoilage draws remain on the simulator side and never enter the optimizer feature context. The configured price elasticity is an assumption, not a validated causal response model.

The inventory ledger holds integer realized quantities, and `numba_simulator.py` checks FEFO allocations before applying them to ledger events. Quarantined inventory is excluded from saleable stock but remains physical until disposal or expiry. Lot conservation is checked as receipts minus sales, physical waste/disposal and closing stock; each lot must reconcile to zero.

## Accounting and metrics

Net contribution is `revenue - acquisition expenditure - opening inventory value + closing inventory value - disposal expense`. Closing inventory is valued at acquisition cost per unit. This charges acquired product once: unsold stock is retained as an asset, sales move its cost to COGS, and waste loses its acquisition value. Gross margin is `(revenue - COGS on sold units) / revenue`; disposal expense is reported separately. Unsold final inventory is not relabeled as expired.

Paired comparisons are emitted per scenario and seed. The reports include waste, revenue, net contribution, latent and lost demand, closing stock, stockouts, shelf life, markdowns, recommendation support, fallback and optimizer timings. Waste reduction is relative to baseline only when baseline waste is positive; otherwise the percent is null. Profit percent is shown only with a positive baseline, while the absolute INR difference is always retained. Mean, median and standard deviation across available seeds are reported without hiding negative results.

## Storage formats

`storage/structured_arrays.py` derives UTF-8 byte widths from source identifiers, checks nonnegative quantities fit `int32`, and stores UTC nanoseconds, quantities, cost and exposure in a named NumPy dtype. The demo includes named-field selection, saleable filtering, expiry sorting, field reductions, memory size and Pandas round-trip.

`storage/memmap_store.py` writes the structured lot array in bounded slices to a real `np.memmap`, flushes, closes it, reopens read-only, and compares selected rows and the first row to the source. The JSON metadata records path, shape, dtype, memory order, chunk size, file bytes, write/access times, validation, schema and provenance.

`storage/hdf5_store.py` creates `/inventory/lots`, `/inventory/daily`, `/sensors/readings`, `/simulation/{scenario}/seed_{seed}/{baseline,optimized}` (including each policy's run summary), `/products/master`, `/stores/master`, and `/metadata`. Tables are typed structured datasets; larger arrays use gzip level 1, shuffle and row chunks. Dataset attributes record dtype, timestamp convention/timezone and compression. The writer reads back full core datasets and partial slices and checks exact arrays. h5py is imported lazily so NumPy and Parquet paths remain usable if a local binary runtime is unavailable.

The storage benchmark writes equivalent numeric daily columns to CSV, Snappy Parquet, gzip HDF5 and uncompressed memmap, and reports file size plus median write, full-read and partial-read times. It labels compression and does not report platform-dependent peak RSS because that measurement is not reliably available in this environment.

## Numba and parallel benchmark

The numerical engine includes a readable scalar FEFO reference, `@njit` FEFO allocation and spoilage counts, and scalar, NumPy-vectorized-across-replicates, serial Numba and `@njit(parallel=True)` batch kernels. Parallelization spans independent replicate paths; day/hour inventory transitions inside each path stay sequential. The benchmark creates fixed seeded arrays and unit uniforms, measures first-call JIT time separately from warmed repeated medians, records thread count and checks all result tensors against the scalar reference. These are controlled kernel measurements, not the complete optimizer latency or real-store performance.

## Figures and outputs

Fourteen Matplotlib figures under `outputs/figures/unit4/` cover waste, causes, revenue, net contribution, inventory, shelf life, shelf life versus realized gross margin, markdowns, stockouts, scenario waste/profit differences, end-to-end simulation time, storage sizes, and kernel timings. Seed variation is shown where possible. Quarantine disposal is reported as a subset of temperature-related waste so it is not double-counted in total waste.

The detailed actual run results and limitations belong in `docs/UNIT4_SIMULATION_ANALYSIS.md`; the runner writes the same structured evidence to `reports/unit4/`. Requirement coverage is mapped in `reports/unit4/syllabus_evidence.md`.

## Verification

The Unit IV test module covers keyed randomness, scalar/NumPy/Numba numerical agreement, structured-array round-trip, memmap persistence and HDF5 hierarchy/dataset checks. The HDF5 test is skipped only if h5py cannot import in a given Windows environment. Full verification commands:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m compileall -q src scripts tests
.\.venv\Scripts\python.exe -m pip check
```

Unit IV checks the Phase 1/2 manifests and compares Unit II model artifact hashes with the preserved Unit III integrity report. This Phase 6 procedure writes its integrity evidence under `reports/unit4/` and does not overwrite Unit III reports.
