# Unit II Model Analysis

## Experimental design

The synthetic hourly track uses 194,400 joined rows and preserves the Unit I time split. Open-hour rows only are scored: 79,380 train, 16,380 validation and 17,640 test. Its target is simulator-generated latent integer demand at store/SKU/hour grain.

The real benchmark is based on the 172,800 hourly rows in the reproducible FreshRetailNet train sample. Its 90 dates are split chronologically into 63 train, 13 validation and 14 internal test dates. Only status-0 fully available observations train and receive primary scores: 86,781 train, 19,593 validation and 20,518 internal test rows. Across the full sample, 45,908 / 172,800 hours are censored stockouts (26.57%).

The separate lot experiment uses 10,302 train, 1,937 validation and 2,141 test rows. Its target is FEFO-allocated POS sales for one lot over 24 hours.

Validation alone selected the model configurations. The selection file was finalized before held-out test scoring and before the FreshRetailNet eval sample was opened. Ridge alpha tuning used three expanding date blocks inside the training partition.

## Model selection

Selection minimized validation operational MAE after clipping negative predictions to zero; RMSE was the tie-break. The same validation rows were used for each model within a track.

| Track | Model | Validation rows | Validation MAE | Validation RMSE | Validation WAPE | Validation R² |
|---|---|---:|---:|---:|---:|---:|
| Synthetic hourly demand | Poisson GLM | 16,380 | 0.7568 | 1.0126 | 79.84% | 0.3458 |
| Synthetic hourly demand | OLS | 16,380 | 0.7415 | 1.0149 | 78.22% | 0.3429 |
| Synthetic hourly demand | Ridge | 16,380 | 0.7588 | 1.0329 | 80.05% | 0.3193 |
| Synthetic hourly demand | HistGradientBoosting — selected | 16,380 | 0.7386 | 0.9887 | 77.92% | 0.3765 |
| Real normalized sales | OLS | 19,593 | 0.0571 | 0.1034 | 107.90% | 0.4597 |
| Real normalized sales | Ridge | 19,593 | 0.0607 | 0.1070 | 114.71% | 0.4220 |
| Real normalized sales | HistGradientBoosting — selected | 19,593 | 0.0537 | 0.0962 | 101.42% | 0.5321 |
| Lot allocated sales | OLS interaction experiment | 1,937 | 3.4843 | 4.9736 | 50.79% | 0.4718 |

The selected synthetic HistGradientBoosting model had the lowest validation MAE and RMSE among the four statistical/ML candidates. It also outperformed the training-mean baseline (MAE 0.8954). The selected real model had the lowest validation MAE and RMSE among OLS, Ridge and HistGradientBoosting, and outperformed the mean baseline (MAE 0.0766). The lot OLS experiment outperformed both the mean and previous-day allocated-sales baselines on validation; it is retained as the required expiry interaction experiment rather than treated as an SKU demand model.

Validation WAPE for real normalized sales exceeds 100%. WAPE divides total absolute error by the sum of actual normalized values; it can exceed 100% when the total is small relative to absolute error. It does not represent a percentage of physical grocery units.

## Held-out evaluation

The selected configuration was not changed after the internal test scores were read.

| Track | Selected model | Test rows | Test MAE | Test RMSE | Test WAPE | Test R² |
|---|---|---:|---:|---:|---:|---:|
| Synthetic hourly demand | HistGradientBoosting | 17,640 | 0.7295 | 0.9621 | 80.28% | 0.3510 |
| Real normalized sales | HistGradientBoosting | 20,518 | 0.0513 | 0.0905 | 102.86% | 0.5260 |
| Lot allocated sales | OLS | 2,141 | 3.4905 | 4.8780 | 52.57% | 0.4482 |

The FreshRetailNet eval sample contains 560 daily rows, expanded to 13,440 hourly rows. Of these, 10,156 fully available rows were scored and 3,284 censored rows were excluded; stockout coverage in this sample is 24.43%. The selected real HistGradientBoosting model achieved MAE 0.0508, RMSE 0.0907, WAPE 98.20% and R² 0.5545 on the scored sample. Earlier observed eval-period sales can inform later rows only through shifted lags; this is rolling one-step-ahead evaluation.

These are sample-specific forecasts of normalized observed sales, not unit-demand estimates. The small selected eval sample does not replace a full-scale FreshRetailNet benchmark.

## Statistical diagnostics

The synthetic Poisson GLM converged on 79,380 training rows. Training deviance was 84,896.43 and Pearson chi-square divided by residual degrees of freedom was 1.0203, below the report's 1.5 overdispersion alert. Validation mean Poisson deviance was 1.0812; selected HistGradientBoosting reached 1.0535 on the same validation rows and 1.0476 on test.

The Poisson markdown coefficient was 1.4537 (HC1 SE 0.0552; 95% interval 1.3456 to 1.5618). The markdown-by-remaining-hours coefficient was -0.000564 (SE 0.000493; 95% interval -0.001529 to 0.000402; p = 0.253). The interaction is present in the design, but this fit does not show a statistically clear interaction at the 5% level. These coefficients describe simulator-generated associations and repeated time/entity rows; they are not causal elasticity estimates.

The lot OLS markdown-by-remaining-hours coefficient was 0.0646 (HC3 SE 0.0082; 95% interval 0.0485 to 0.0807; p < 0.001). This is an association with FEFO-allocated lot sales inside the simulator and is not evidence that changing real prices will produce the same response.

Breusch–Pagan checks on validation residuals rejected constant variance for the real OLS, synthetic OLS and lot OLS fits (p < 0.001). Real OLS validation residuals were strongly right-skewed (skewness 4.22; kurtosis 48.95), so its classical error assumptions are poor. It produced 3,068 negative raw validation predictions and 3,511 negative raw test predictions; operational tables separately report zero-clipped results. Synthetic OLS produced 497 negative raw validation predictions. HistGradientBoosting was selected for both main tracks and produced no negative raw predictions on validation; the real HistGradientBoosting model did produce 484 negative test values, which were retained in raw metrics and clipped only in operational metrics.

## Validation permutation importance

Importance was measured on 3,000 fixed validation rows per selected model using three feature shuffles. It is the change in clipped MAE, so it describes predictive dependence rather than causality.

| Track | Most influential shuffled features | Mean MAE increase |
|---|---|---:|
| Synthetic hourly demand | hour | 0.0747 |
| Synthetic hourly demand | sku_id | 0.0546 |
| Synthetic hourly demand | stock_qty | 0.0285 |
| Synthetic hourly demand | lag_sales_24h | 0.0245 |
| Synthetic hourly demand | markdown_fraction | 0.0212 |
| Real normalized sales | hour | 0.0120 |
| Real normalized sales | product_id | 0.0064 |
| Real normalized sales | lag_sales_1h | 0.0030 |
| Real normalized sales | lag_sales_24h | 0.0023 |
| Real normalized sales | rolling_mean_sales_7d | 0.0016 |

Full scores and uncertainties are in reports/unit2/validation_permutation_importance.csv.

## Candidate markdown forecast example

For the Unit II demo context, White bread loaf at store S001 has 10 units available, 69 hours to the earliest eligible expiry, a 20% current markdown and a list price of INR 42. The current hourly synthetic estimate is 0.980 expected units. For the remaining 14 open hours, this model estimates:

| Candidate markdown | Selling price | Expected demand over remaining open hours | Training support rows for this context |
|---:|---:|---:|---:|
| 0% | INR 42.00 | 7.723 | 1,132 |
| 10% | INR 37.80 | 8.600 | 1,513 |
| 20% | INR 33.60 | 9.956 | 1,529 |
| 25% | INR 31.50 | 9.946 | 306 |
| 30% | INR 29.40 | 10.655 | 78 |
| 40% | INR 25.20 | 13.247 | 58 |
| 50% | INR 21.00 | 16.517 | 48 |

The sum holds decision-time lags and lagged context fixed while remaining life counts down. The increasing curve is a simulation-based prediction for this feature row, not a validated causal counterfactual and not an optimizer recommendation.

## Reproducibility and integrity

The final model registry records package versions, date ranges, feature schemas, formulas, targets, validation metrics and reload checks. Reloaded statsmodels designs are reconstructed from saved training references; scikit-learn pipelines were reloaded and produced identical predictions on the verification rows.

Unit I source checksums matched before and after preparation. After model selection, the FreshRetailNet eval-sample checksum matched before and after evaluation. Phase 1 verified 9/9 manifest entries and Phase 2 verified 16/16; no mismatches were found. The dependency check reported no broken requirements.

The complete command and test evidence are in docs/UNIT2_IMPLEMENTATION.md and reports/unit2/model_comparison.csv. The results support continuing to Unit III dynamic programming experiments, with the limits above retained in any later decision policy.
