# Unit III Optimizer Analysis

## Reference run

The full `scripts/run_unit3.py --stage all` run used the saved Unit II synthetic HistGradient model and the matching Unit I lot state. It did not retrain Phase 4. The decision context is White bread loaf (BAK001) at S001, `2026-03-05T08:00:00+05:30`, with two saleable lots: 1 unit expiring March 8 at 05:00 and 9 units expiring March 10 at 05:00. There were 10 eligible units, no quarantined units, and 10 physical units.

The first decision selected the 0% markdown (INR 42). All seven first-period candidate actions had training support, with the minimum support ranging from 48 rows at 50% markdown to 1,529 at 20%. The lowest-markdown policy did not mean the highest demand: a deeper markdown raised the modeled demand but reduced the revenue generated from the limited stock.

| Markdown | Selling price | Central forecast, first interval | Expected revenue in first interval | Minimum training rows |
|---:|---:|---:|---:|---:|
| 0% | INR 42.00 | 7.378 | INR 298.41 | 1,132 |
| 10% | INR 37.80 | 8.125 | INR 289.65 | 1,513 |
| 20% | INR 33.60 | 9.369 | INR 283.39 | 1,529 |
| 25% | INR 31.50 | 9.360 | INR 265.54 | 306 |
| 30% | INR 29.40 | 10.018 | INR 257.47 | 78 |
| 40% | INR 25.20 | 12.011 | INR 237.87 | 58 |
| 50% | INR 21.00 | 15.208 | INR 207.42 | 48 |

The selected recommendation is available for human review. The saved run reports 9.924 projected fulfilled sales units, about 0.076 units of probabilistic spoilage, negligible projected expiry (less than 0.000001 units), INR 416.77 projected revenue, and INR 0.079 expected disposal expense across the five-period horizon. Acquisition cost is INR 260.40, counted once, giving projected cohort net profit of INR 156.29. These are model outputs under the configured assumptions, not observed sales or measured waste reduction.

The 399-row support audit records 323 supported and 76 unsupported state/action combinations. Unsupported combinations do not qualify as policy actions; if no supported path exists, the optimizer reports manual review. The initial 0% decision is supported by 1,132 training rows. The status and limits are also in `reports/unit3/optimization_summary.json` and `reports/unit3/forecast_support_audit.csv`.

## Numerical checks

The demonstrations and tests check that:

- single-lot backward induction agrees with a brute-force reference on the small exact cases;
- multi-lot states conserve inventory and share demand before FEFO allocation;
- Poisson demand truncation at the stock cap preserves expected fulfilled sales;
- the reward tensor and scalar reference agree;
- Numba, NumPy, and scalar benchmark outputs agree to zero maximum absolute error on the recorded workloads;
- the initial action is supported and unsupported actions cannot silently receive a recommendation;
- source manifests, Unit I input checksums, and all 26 saved Unit II model artifacts are unchanged.

The integrity record is `reports/unit3/integrity_verification.json`. It verifies 9 Phase 1 manifest rows, 16 Phase 2 manifest rows, five Unit I source checksums, and 26 unchanged Unit II artifacts.

## NumPy/Numba benchmark

Controlled seeded inputs use the actual Phase 4 White bread price/demand vector with positive log-shock variations. They are a kernel benchmark, not additional store observations. Reported values are environment-specific medians over seven timed calls, after 20 warm-ups. In the final end-to-end run, Numba kernel definition/compilation took 0.108 s and the first call took 0.000034 s; both are excluded from warm medians.

| Rows × actions | Scalar Python | NumPy | Numba warm | Numba speedup vs scalar | Numba speedup vs NumPy |
|---:|---:|---:|---:|---:|---:|
| 1 × 7 | 4.7 µs | 22.4 µs | 2.3 µs | 2.0× | 9.7× |
| 256 × 7 | 0.887 ms | 33.4 µs | 5.2 µs | 170.5× | 6.4× |
| 4,096 × 7 | 14.481 ms | 172.3 µs | 45.9 µs | 315.5× | 3.8× |

At one row, NumPy's array setup cost outweighed vectorization in this tiny calculation; the raw data report NumPy slower than the scalar loop. Larger arrays benefit from vectorization and Numba. Timing changes with CPU, environment, and workload size, so these values support this benchmark only, not a general speed guarantee. See `reports/unit3/benchmark_results.csv` and `reports/unit3/benchmark_summary.json`.

## Memory layout evidence

The memory experiment records C and Fortran strides and checks sharing behavior with `numpy.shares_memory`: basic slicing and transpose are views, explicit copies do not share memory, and reshape sharing depends on order/contiguity. The saved reward tensor is small (`(1, 11, 7)`, 616 bytes), so the timing comparison illustrates layout mechanics rather than a large-memory performance claim. See `reports/unit3/memory_layout_report.json` and `outputs/figures/unit3/memory_layout_comparison.png`.

## Generated figures

The nine Unit III figures are:

- `candidate_discount_demand.png`, `candidate_discount_revenue.png`, `candidate_discount_value.png`: action-level forecast and objective comparisons.
- `dp_optimal_action_heatmap.png`, `dp_value_table_heatmap.png`: policy and value tables over inventory states and periods.
- `projected_markdown_schedule.png`, `projected_inventory_trajectory.png`: probability mass for each markdown across DP inventory states, plus projected lot inventory.
- `memory_layout_comparison.png`: C/F layout timing comparison.
- `backend_performance.png`: measured scalar/NumPy/Numba timings by workload size.

## Interpretation and limits

The optimizer chooses no markdown for the first decision because, in this limited-stock example, baseline price yields the best projected revenue. It does not show that a 0% markdown would cause the same outcome in a real store. The demand model is trained on a synthetic scenario, markdown response is associative, Poisson variance is an uncalibrated count assumption, and the daily spoilage and terminal-value settings are chosen scenario parameters. Projected profit and waste are a worked optimization example, not business impact evidence or a food-safety recommendation.
