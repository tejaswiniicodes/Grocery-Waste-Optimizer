# Unit IV — Simulation and Benchmark Analysis

## Evaluation scope

The final paired evaluation used synthetic Phase 6 inputs and the frozen Unit II and Unit III artifacts. It was run after the Phase 2 data period.

| Setting | Evaluated value |
|---|---|
| Dates | 2026-04-01 through 2026-04-14 (14 days) |
| Stores | 1: S001, the preselected small store |
| SKUs | 4: DAI001 Milk, BAK001 White bread, FRU001 Banana, VEG001 Tomato |
| Scenarios | normal, overstock, low_demand, short_shelf_life, cold_chain_disruption |
| Seeds | 42 and 101 (two of the five configured seeds, selected to fit runtime) |
| Paired conditions | 5 scenarios × 2 seeds = 10 |
| Policy simulations | 20 successful runs: baseline and optimized for each paired condition |
| Daily SKU rows | 1,120 across both policies |
| Pricing decisions | 560 per policy; 1,120 total decision audit rows |
| Inventory lot rows | 1,118 across scenarios, seeds and policies |
| Optimizer horizon | One daily open interval, with 14-hour within-day price response; receding daily decisions |

The store, products, date range, stress multipliers and first two seeds were fixed before the final run. The YAML retains five seeds `[42, 101, 202, 303, 404]`; the evaluation used 42 and 101 because one optimizer decision took about 1.93 seconds with the one-day horizon. A three-day timing probe took 34.71 seconds for one supported decision, so it was not practical for this bounded experiment.

Scenario multipliers were: normal (receipt 1.0, demand 1.0, shelf life 1.0, temperature 1.0); overstock (receipt coverage 1.5); low demand (latent demand 0.7); short shelf life (batch shelf life 0.6); and cold-chain disruption (temperature excursion probabilities 2.0). These remain proposed simulation assumptions, not empirical parameters.

## Paired policy results

Values below are means over the two seeds for each scenario. `Waste reduction` is the mean of the paired seed percentages; negative values mean the optimized run generated more physical waste. Contribution is inventory-adjusted net contribution. Stockout difference is optimized minus baseline, measured as a share of open SKU-hours.

| Scenario | Waste units, baseline → optimized | Paired waste reduction | Revenue difference (INR) | Net contribution difference (INR) | Lost demand difference (units) | Stockout-rate difference |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 21.50 → 23.00 | −27.44% | +0.60 | +403.22 | −9.0 | −0.0051 |
| Overstock | 19.00 → 21.00 | −12.80% | +8.65 | +459.83 | −13.0 | −0.0070 |
| Low demand | 30.50 → 31.00 | −8.33% | −37.60 | +272.37 | −5.0 | −0.0045 |
| Short shelf life | 5.00 → 6.00 | −16.67% | +482.00 | +790.07 | −58.0 | −0.0325 |
| Cold-chain disruption | 7.50 → 8.00 | −5.56% | +228.90 | +756.05 | −39.0 | −0.0230 |

The optimizer did **not** reduce waste in any of the five scenarios. Across the ten paired runs, baseline waste totaled 167 units and optimized waste totaled 178 units, an aggregate increase of 11 units (6.59%). The unweighted mean paired waste reduction was −14.16%, median −7.99%, and standard deviation 16.69 percentage points. The mean percentage differs from the ratio of aggregate totals because each seed/scenario pair is weighted equally, including pairs with low baseline waste.

Across the ten pairs, average revenue was INR 19,989.02 for baseline and INR 20,125.53 for optimized, a mean paired difference of INR 136.51. Mean net contribution was INR 5,763.27 and INR 6,299.58, respectively, a mean paired improvement of INR 536.31 (standard deviation INR 385.49). The mean paired profit improvement percentage was 9.54%; all pair baselines were positive. This is a synthetic accounting result, not a forecast or measured commercial gain.

The baseline recorded 451 stockout hours across the ten runs; optimized recorded 338, a decrease of 113. Mean paired stockout frequency fell by 1.44 percentage points. Mean lost demand was 89.9 units per baseline run and 65.1 per optimized run. The model's simulated latent demand also differed because the configured price-response rate changed with markdown; identical realized demand was not forced.

Average gross margin was 29.9% for baseline and 32.5% for optimized. Mean markdown was 13.7% for baseline and 10.5% for optimized. Optimized policies received 25.8 fewer units on average per paired run because the same replenishment rule reacted to policy-specific current stock. Receipts used the same coverage assumptions and keyed jitter; quantity differences were consequences of the evolving inventory state.

Waste causes over the ten runs were:

| Policy | Expired | Temperature-related (includes quarantine disposal) | Other spoilage | Total physical waste |
|---|---:|---:|---:|---:|
| Baseline | 18 | 74 | 75 | 167 |
| Optimized | 21 | 76 | 81 | 178 |

Quarantine disposal is a subset of temperature-related waste and must not be added again to the total. The separately audited quarantine-disposal counts were 74 baseline and 75 optimized.

## Optimizer support and fallback

The 560 optimized pricing decisions produced 276 supported recommendations (49.29%) and 284 unsupported-forecast decisions (50.71%). Every unsupported recommendation used the explicitly logged current-inventory Phase 2 expiry-band fallback; no recommendation was silently applied. There were no state-space-limit or expiry-boundary fallback events in this final run. Supported actions remained marked for human review; applying them was a hypothetical academic approval assumption.

Mean optimizer execution was 1.158 seconds per decision, with 648.33 seconds total across the ten optimized runs. The complete optimized simulation averaged 65.08 seconds per scenario/seed run, compared with 0.289 seconds for the baseline. The frozen optimizer support boundary is a material limitation of this result.

## Inventory conservation and financial accounting

All 1,118 lot rows reconcile exactly: `receipt quantity - sale quantity - physical waste/disposal - closing physical quantity = 0`. The largest absolute lot conservation difference was zero. Every run summary reports `conservation_ok=true`; the paired FEFO kernel allocations matched the existing ledger.

Net contribution is calculated once using `revenue - acquisition expenditure - opening inventory value + closing inventory value - disposal expense`. Closing stock is valued at unit acquisition cost. Waste acquisition cost is reported separately for analysis but is not subtracted a second time. Unsold stock at day 14 remains inventory unless it reached its expiry boundary.

## Storage results

The final HDF5 file is `outputs/storage/unit4/grocery_simulation.h5` (6,635,540 bytes, schema `unit4-v1`). It contains top-level inventory, sensor, simulation, product, store and metadata groups; simulation tables are nested by scenario, seed and policy, including a per-run summary. Core datasets round-tripped exactly. Inventory lots (1,118 rows), daily results (1,120 rows) and sensor readings (13,440 rows) use 256-row chunks and gzip compression. Partial reads, dataset attributes, timestamps and scenario/seed labels were verified.

The structured lot array has shape `(1118,)`, ten named fields, and occupies 82,732 bytes. Quantities use `int32`, timestamps use UTC epoch nanoseconds in `int64`, and costs/exposure use `float64`. Identifier widths were derived from UTF-8 bytes. The real read-only memmap reopened with shape `(1118,)`; its 82,732-byte file matched the source rows. The memmap write took 0.0690 seconds and the selected-row read took 0.000027 seconds in this run.

Storage benchmarks used the same 1,120 × 24 numeric daily table, with five repeated timings. File-size and median-time results are specific to this small synthetic workload:

| Format and settings | Size (bytes) | Write (s) | Full read (s) | Partial read (s) | Integrity |
|---|---:|---:|---:|---:|---|
| CSV, uncompressed | 97,023 | 0.007877 | 0.002413 | 0.001455 | pass |
| Parquet, Snappy | 33,985 | 0.003975 | 0.002710 | 0.001898 | pass |
| NumPy memmap, uncompressed | 215,040 | 0.001367 | 0.000763 | 0.000662 | pass |
| HDF5, gzip level 1 | 53,104 | 0.003118 | 0.001528 | 0.001061 | pass |

Peak RSS was not measured because a reliable platform-independent measurement was unavailable. These file sizes and timings should not be generalized to larger workloads.

## Numba and parallel kernel results

The controlled numerical workload had 64 independent replicates, 14 days, 14 open hours/day, four lot slots, and output shape `(64, 14, 7)`. It used five warm repetitions and 12 Numba threads. All outputs matched the scalar reference exactly within the configured floating tolerance.

| Backend | Median warm time (s) | First-call/JIT time (s) | Speedup vs scalar |
|---|---:|---:|---:|
| Scalar Python | 0.020869 | — | 1.0× |
| NumPy vectorized across replicates | 0.010234 | — | 2.04× |
| Numba serial `njit` | 0.0000500 | 0.6755 | 417.38× |
| Numba parallel `njit` | 0.0000323 | 2.0195 | 646.10× |

For this controlled kernel the parallel path was about 1.55× faster than the warmed serial path. The benchmark excludes model loading and dynamic-programming work: the complete optimized scenario/seed run still averaged about 65 seconds. Kernel speedup is not end-to-end pricing speedup.

## Verification and interpretation

The final run produced 14 figures under `outputs/figures/unit4/`. The full repository test suite passed 85 tests; `compileall` passed; `pip check` reported no broken requirements. HDF5, structured-array, memmap and storage-benchmark validations passed. The HDF5 round-trip test, including chunked partial reads, ran rather than skipping. The Unit IV integrity report verified all 9 Phase 1 manifest rows and 16 Phase 2 manifest rows; all 26 Unit II model artifact hashes matched the saved Unit III integrity baseline.

The experiment covers one fictional store, four products, two seeds and an assumed Poisson/price-response mechanism. The optimizer uses a one-day horizon, and more than half of candidate decisions fell back because the frozen forecast model did not support the scenario context. Waste increased in every scenario even though simulated profit and stockouts improved on average. These findings should be reported as bounded synthetic results only. No real grocery-store waste reduction, causal markdown effect, autonomous pricing, or academic mark is claimed.

The saved summary tables, scenario filters, lot movements, recommendations and benchmark JSON are suitable for later Unit V dashboard work. Phase 6 does not add React, Express, FastAPI, PostgreSQL, Spark or PyTorch components.
