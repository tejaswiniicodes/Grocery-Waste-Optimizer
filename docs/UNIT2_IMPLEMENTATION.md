# Unit II — Statistical Modelling and Machine Learning

## Objective

Unit II builds two source-separated demand tracks and a small lot-level experiment. The FreshRetailNet track predicts continuous normalized sales when the source says the product was fully available. The synthetic hourly track predicts integer simulator demand at store/SKU/hour grain. A separate lot model predicts FEFO-allocated sales for one lot over the following 24 hours.

The forecasts are coursework estimates. They do not measure waste reduction, infer causal markdown elasticity, or choose a markdown policy.

## Demand and inventory terms

- Observed sales are the transactions recorded during an interval. They can be below customer interest when stock is unavailable.
- Latent demand is the customer demand that would exist before inventory constraints. Unit II uses it only as a simulator-generated synthetic target; it is not measured in FreshRetailNet.
- Predicted demand is the model's expected value for a future interval. It can be fractional even when the synthetic training target is an integer count.
- Available inventory is the known decision-time stock quantity supplied with a forecast context.
- Expected fulfilled sales are constrained by both demand and stock. A simple single-interval upper bound is the smaller of expected demand and available inventory, before accounting for replenishment, substitutions, returns or other constraints. The Unit II forecast API returns demand; the later optimizer may combine it with inventory.

## Syllabus evidence

The implementation covers Patsy design matrices, categorical encoding and interactions; statsmodels Poisson GLM and OLS; scikit-learn pipelines; train-only preprocessing; chronological validation; model comparison; diagnostics; persistence; and structured forecasts. The requirement-to-artifact map is in reports/unit2/syllabus_evidence.md.

## Dataset preparation and targets

modelling/data_preparation.py joins Unit I features and labels through unique keys with one-to-one validation. Hourly keys are (store_id, sku_id, decision_ts); lot keys are (store_id, lot_id, decision_ts). It checks duplicate keys, unmatched rows, split consistency, target validity, label horizon and row counts before saving Unit II training tables.

The hourly synthetic join contains 194,400 rows: 136,080 train, 28,080 validation and 30,240 test. The model comparison uses open selling hours 08:00–21:00, leaving 79,380 / 16,380 / 17,640 rows. Closed hours are structurally zero and are kept out of the primary score.

The lot join has 14,875 feature rows and 14,380 labels: 10,302 train, 1,937 validation and 2,141 test. The 495 unlabeled boundary snapshots stay in lot_unlabeled_inference.parquet. The model target is named allocated_sales_target to show that it is FEFO-allocated POS sales for one lot, not complete SKU-level latent demand. No SKU target is duplicated across lots.

The FreshRetailNet sample contains 172,800 hourly rows from 80 entity series and 90 dates (2024-03-28 to 2024-06-25). Chronological blocks use the first 63 dates for training, the next 13 for validation and the final 14 for internal testing. The normalized target remains continuous. The source discount price ratio is converted to markdown_fraction = 1 - discount. Status 1 is treated as censored; primary fitting and scoring use status 0 only.

Earlier fully available sales are shifted to make lag_sales_1h, lag_sales_24h and a 168-hour rolling average. A censored sale is masked before those lags are made. Weather uses a 24-hour lag. Validation and test predictions are rolling one-step-ahead: each row can use earlier observations that would have been known by that hour. Later observed rows are never used to forecast an earlier hour.

## Predictor allowlists and leakage checks

Each track defines an explicit predictor list in modelling/data_preparation.py and saves it in reports/unit2/feature_schema.json. Current targets, sales and demand outcomes, future waste, stockout labels, closing inventory, current customer counts, simulator truth parameters, current same-day weather and future sensor readings are excluded from predictors. Known decision-time inventory and lagged features are allowed for the synthetic track.

reports/unit2/leakage_audit.json records the allowlists and exclusions. Test and official evaluation data do not enter model selection or fit any preprocessing.

## Patsy design matrices

Patsy uses dmatrices on each training partition. It creates the intercept, numeric columns, C(...) categorical contrasts and interaction columns. Numeric medians and categorical modes are learned only from training rows. Unseen categories are mapped to the training mode, counted in the transform audit and reported.

Synthetic hourly Poisson and OLS formula:

    demand_target ~ markdown_fraction * remaining_hours_model + C(category)
      + C(day_of_week) + C(hour) + C(store_id) + lag_sales_1h + lag_sales_24h
      + rolling_mean_sales_7d + stock_qty + quarantined_qty + lag_footfall_1h
      + lag_footfall_24h + lagged_ambient_temp_c + lagged_rain_mm

The fitted synthetic design has 37 columns, including markdown_fraction:remaining_hours_model. A * adds both main effects and their interaction. The term allows the simulated markdown association to vary with expiry urgency; it does not estimate a causal price response.

FreshRetailNet OLS formula:

    normalized_hourly_sale ~ markdown_fraction * C(hour) + C(day_of_week)
      + C(store_id) + C(product_id) + lag_sales_1h + lag_sales_24h
      + rolling_mean_sales_7d + weather_temp_lag_24h
      + weather_rain_lag_24h + holiday_flag

The training and validation matrices both have 131 columns. Lot OLS formula:

    allocated_sales_target ~ markdown_fraction * remaining_hours + C(category)
      + C(day_of_week) + C(store_id) + footfall_lag + lag_sales_1d

Its training and validation matrices both have 17 columns. Formulas, columns, shapes and a preview are saved under reports/unit2/. The same fitted design schema is rebuilt from a saved training reference when models are reloaded; reports/unit2/design_matrix_test_verification.json records test shapes and confirms the columns were unchanged.

## Statistical models

The mandatory Poisson GLM uses only synthetic nonnegative integer demand counts and a log link. It is fitted on the synthetic open-hour training partition. The model reports robust HC1 standard errors, confidence intervals, p-values, incidence-rate ratios, convergence, deviance and Pearson chi-square per residual degree of freedom. A ratio near one was observed, so the implemented threshold did not flag material overdispersion. Repeated store/product/time rows and simulator-generated labels still limit inferential claims.

OLS models are fitted for the real normalized-sales target, synthetic hourly target and lot allocated-sales target. Robust HC3 covariance is used for reported coefficients. Validation residual checks include Breusch–Pagan, residual moments and a Q-Q correlation. Raw negative OLS predictions are counted and retained for statistical metrics; operational forecasts clip predictions to zero, with both results saved separately.

## Scikit-learn pipelines and validation

Ridge uses a ColumnTransformer: median imputation and StandardScaler for numeric inputs, then most-frequent imputation and sparse OneHotEncoder(handle_unknown="ignore") for categories. HistGradientBoosting uses train-fitted median/mode imputation, ordinal category codes and native categorical splits. Each pipeline is fitted only on its training rows.

Ridge alpha is chosen with three expanding chronological date blocks contained in the training period. All rows sharing a date remain in one fold. HistGradientBoosting uses a bounded configuration rather than a large search. Mean and previous-day sales proxy baselines are scored on the same validation rows; the latter is a sales proxy, not a directly observed latent-demand target.

The model configuration is saved in reports/unit2/model_selection.json from validation metrics only. The held-out test blocks and FreshRetailNet evaluation sample are accessed in the later evaluate stage. Selection minimizes validation MAE after nonnegative operational clipping, with RMSE as a tie-break. Statistical raw metrics, negative prediction counts and clipped operational metrics are all kept in the comparison reports.

## Evaluation and diagnostics

The metrics are MAE, RMSE, WAPE, R-squared and, for count targets, mean Poisson deviance. WAPE is unavailable if total actual demand is zero. Poisson deviance uses a small positive prediction floor and records how many predictions required it. Segment reports cover store, category, markdown range, expiry urgency, open hour and stockout context where available.

The FreshRetailNet development eval sample is opened only after model selection is saved. Its 560 daily rows are flattened to 13,440 hourly observations; 10,156 status-0 hours are scored and 3,284 censored hours are excluded. The within-eval lag protocol is rolling one-step-ahead. The checksum is checked before and after evaluation.

The EDA uses the synthetic and real training partitions only. Its figures and summaries are under outputs/figures/unit2/ and reports/unit2/. Model-comparison charts, fitted-versus-actual plots, residual plots, Poisson diagnostics, interaction curves, segment errors and candidate curves use computed model outputs.

Selected-model permutation importance is measured on a fixed sample of validation rows by the change in clipped MAE after shuffling one feature. It describes predictive dependence, not causality.

## Forecast interface

grocery_optimizer.modelling.forecasting exposes:

    predict_demand(features)
    predict_candidate_demands(features, markdown_actions)

Both return JSON-serializable values. Candidate actions must be one of 0%, 10%, 20%, 25%, 30%, 40% or 50%. Selling price is recomputed as list_price_inr * (1 - markdown_fraction). Candidate estimates sum one-hour predictions from the current hour to closing. Decision-time lags, lagged weather, footfall and inventory context stay fixed; remaining shelf life counts down by hour. Expected counts remain fractional and nonnegative.

The response flags category/urgency/markdown combinations without training rows, markdowns outside the training range, unseen store/SKU/category values and numeric inputs outside their training ranges. A forecast may still be returned with an explicit support warning; downstream policy code must decide how to handle unsupported estimates. The API is ready to be called by a later FastAPI service but does not implement the API or optimizer.

## Persistence and outputs

Statsmodels results use the library save/load interface. Their Patsy design is reconstructed from a persisted training reference rather than serializing DesignInfo. Scikit-learn pipelines use joblib. Each reload is checked against pre-save predictions; registry metadata records the target, horizon, source, training date range, schema, formula, validation metrics, version, package versions and limitations.

Key outputs:

- Prepared tables: data/processed/unit2/training_data/
- Predictions: data/processed/unit2/predictions/
- Models and registry: outputs/models/unit2/
- Figures: outputs/figures/unit2/
- Audits, metrics and summaries: reports/unit2/

## Execution and testing

From the project root:

    .\.venv\Scripts\python.exe scripts\run_unit2.py --stage prepare
    .\.venv\Scripts\python.exe scripts\run_unit2.py --stage eda
    .\.venv\Scripts\python.exe scripts\run_unit2.py --stage train
    .\.venv\Scripts\python.exe scripts\run_unit2.py --stage evaluate
    .\.venv\Scripts\python.exe scripts\run_unit2.py --stage demo

Use --stage all to execute the complete chain and --development for a fixed smaller subset. Run the full project suite with .\.venv\Scripts\python.exe -m pytest.

The project venv records SciPy 1.18.1, Patsy 1.0.3, statsmodels 0.15.0, scikit-learn 1.9.1, joblib 1.6.0 and Matplotlib 3.11.2, alongside the original NumPy/Pandas/PyArrow pins.

## Known limitations

- FreshRetailNet sales are globally normalized and are not units or currency. The model predicts observed sales, not latent demand.
- Stockout rows are censored and excluded from primary real-world fit and scores; the coverage report describes the excluded share.
- Synthetic demand and lot labels come from the project simulator, so results measure recovery of that simulation's patterns.
- Lot sales are FEFO allocations and cannot replace SKU-level latent-demand forecasts.
- Only four expired units occur in the scenario; no expiry classifier is fitted.
- Historical markdowns are not randomized experiments. Coefficients, permutation importance and candidate curves do not establish price elasticity or causal counterfactuals.
- The demo is not a food-safety system, autonomous pricing service or proof of measured waste reduction.
- Unit III dynamic programming, the optimizer, FastAPI, React, Node.js, PostgreSQL, Numba, HDF5, Spark and PyTorch are out of scope for Phase 4.
