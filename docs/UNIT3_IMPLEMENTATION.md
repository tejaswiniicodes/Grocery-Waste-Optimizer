# Unit III Implementation — Dynamic Markdown Pricing

## Scope

Phase 5 implements syllabus Unit III and builds on the saved Phase 4 forecasting interface and Unit I inventory snapshot. It evaluates a bounded set of markdowns for one store/SKU, plans across daily open intervals, and allocates SKU-level demand to individual lots using FEFO. It does not retrain Phase 4 models, modify earlier phase data, publish prices, or claim causal markdown effects.

The main code is under `src/grocery_optimizer/optimization/`; the command-line runner is `scripts/run_unit3.py`. Its stages are `optimize`, `memory`, `benchmark`, and `demo`.

## Demand and decision context

The forecasting adapter loads the saved `synthetic_hist_gradient` bundle through the public Phase 4 `predict_demand` interface. Its worked context is S001 / BAK001 (White bread loaf), decision time `2026-03-05T08:00:00+05:30`, with eligible lot quantities `[1, 9]`. Quarantined inventory is excluded from saleable states.

There is one SKU demand forecast per state and markdown action. Demand is shared by all eligible lots and sold FEFO. For each daily open interval, the adapter makes hourly predictions, advances the clock and stock, and recursively updates `lag_sales_1h` from projected sales. Decision-time `lag_sales_24h`, rolling mean, weather, and footfall stay frozen. An expiry during the modeled open interval is rejected because hourly forecasts do not locate demand precisely enough to split sales before and after that expiry.

The configured action set is `[0%, 10%, 20%, 25%, 30%, 40%, 50%]`; the minimum selling-price floor is optional and unset for the reference run. The decision horizon is bounded at 14 days, and the actual worked case ends after five daily intervals because the matched lots expire sooner.

## Dynamic programming

The single-lot solver uses integer remaining inventory `q` as its state. The backward recurrence is:

```text
V[t, q] = max over supported markdown a of
          E[ selling_price(a) × FEFO_sales
             − per-unit disposal expense
             − configured waste penalty
             + V[t+1, surviving inventory] ]
```

Fractional model means use a floor/ceiling two-point count distribution whose expectation equals the forecast. Each unsold unit independently spoils with the configured per-period probability, represented by binomial survivor outcomes. When a period crosses a lot's expiry, remaining units are charged as expiry waste and have no continuation value. Inventory left at a non-expiring horizon end receives the configured terminal value. Acquisition cost is sunk inside the recurrence and is subtracted once from projected cohort profit in the report.

The multi-lot solver uses a tuple of remaining saleable units by lot. It evaluates one shared SKU demand process, allocates realized demand FEFO, and enumerates the finite demand and spoilage outcomes. For its Poisson count scenario, all demand outcomes at or above available stock are merged into the stock-cap tail; this preserves expected fulfilled sales without replacing `E[min(D, stock)]` by `min(E[D], stock)`. Poisson dispersion is an explicit uncalibrated assumption. A configurable state-count ceiling prevents uncontrolled state-space growth; the run stops for review if the exact lot-state space exceeds it.

Actions without training support at a given period/state/action are infeasible. Ties use the lowest configured markdown. If no supported action path remains, the result is marked for manual review. A recommendation always has `human_review_required=true` and `is_autonomous_pricing=false`.

## NumPy and Numba

`vectorized_engine.py` broadcasts expected demand, price candidates, and inventory states into a `(periods, inventory states, markdown actions)` reward tensor. NumPy ufuncs and reductions calculate reward candidates and select the best feasible action. A scalar reference path is retained for validation.

`memory_layout.py` constructs C-contiguous and Fortran-contiguous arrays and records shape, strides, bytes, views, copies, reshape sharing, and reduction timings. `numba_kernels.py` supplies a CPU `@guvectorize` implementation of the candidate revenue-minus-disposal kernel, with a NumPy fallback. `benchmarks.py` checks equal outputs before reporting medians; Numba kernel definition/compilation and its first call are timed separately from warm calls.

## Run and output locations

```powershell
.\.venv\Scripts\python.exe scripts\run_unit3.py --stage all
.\.venv\Scripts\python.exe scripts\run_unit3.py --stage optimize
.\.venv\Scripts\python.exe scripts\run_unit3.py --stage memory
.\.venv\Scripts\python.exe scripts\run_unit3.py --stage benchmark
.\.venv\Scripts\python.exe scripts\run_unit3.py --stage demo
```

`--development` uses the reduced fixed fixture for iteration. Full outputs are written to:

- `data/processed/unit3/`: candidate evaluations, projected schedules, and markdown recommendation tables (Parquet and CSV where applicable).
- `reports/unit3/`: JSON summaries, support audit, DP validation, memory layout, benchmark results, demos, and Phase 1/2 + Unit I/II integrity checks.
- `outputs/figures/unit3/`: candidate curves, DP heatmaps, projected schedule/inventory, memory comparison, and measured backend performance.

## Limits and handoff

This is an academic scenario optimizer. Candidate markdown forecasts are not causal counterfactuals. Poisson variance is not fitted or calibrated from held-out data. The daily spoilage probability and terminal value are chosen configuration assumptions. Some candidate/state contexts lack training support and are excluded. The hourly demand model cannot apportion sales across an expiry boundary within its open interval. Unit IV can add storage and broader simulation around these explicit contracts, but projected results must continue to be labeled as projections.
