# Unit II Requirement-to-Evidence Map

This file maps the six-mark Unit II syllabus topics to implemented coursework evidence. It does not claim marks awarded.

| Syllabus evidence area | Implementation | Reviewable evidence |
|---|---|---|
| Patsy design matrices and categorical encoding | dmatrices fitted on training rows; C(...) categorical terms, intercepts, numerical predictors, train-mode handling for unseen categories | src/grocery_optimizer/modelling/design_matrix.py; reports/unit2/design_matrix_summary.json; reports/unit2/synthetic_patsy_matrix_preview.csv; reports/unit2/design_matrix_test_verification.json |
| Markdown × expiry-urgency interaction | Formula includes markdown_fraction * remaining_hours_model for synthetic hourly demand and markdown_fraction * remaining_hours for lot allocated sales | reports/unit2/design_matrix_summary.json; outputs/figures/unit2/synthetic_markdown_expiry_interaction.png; reports/unit2/poisson_coefficients.csv |
| Statsmodels count and continuous regression | Poisson GLM is restricted to synthetic integer demand; OLS covers synthetic demand, normalized real sales and lot allocated sales; robust errors and residual diagnostics are saved | reports/unit2/poisson_summary.txt; reports/unit2/poisson_coefficients.csv; reports/unit2/ols_summary.txt; reports/unit2/synthetic_ols_summary.txt; reports/unit2/lot_ols_summary.txt; reports/unit2/statistical_diagnostics.json |
| Scikit-learn fit/transform isolation | ColumnTransformer and Pipeline keep imputation, scaling and categorical encoding inside each fit; Ridge uses three expanding date-block folds; unknown one-hot categories are ignored | src/grocery_optimizer/modelling/sklearn_models.py; reports/unit2/chronological_cv.json; tests/test_unit2_models.py |
| Chronological validation, comparison and leakage prevention | Synthetic source split is preserved; FreshRetailNet train sample uses 63/13/14 date blocks; validation chooses the configuration before test/eval is accessed; allowlists exclude current/future outcomes | reports/unit2/split_audit.json; reports/unit2/leakage_audit.json; reports/unit2/model_selection.json; reports/unit2/model_comparison.csv; reports/unit2/dataset_integrity.json |
| Persistence, diagnostics and forecast interface | Statsmodels and sklearn artifacts are saved with schemas and metadata, reloaded predictions are checked, and JSON-ready hourly/candidate forecasts flag unsupported inputs | outputs/models/unit2/model_registry.json; reports/unit2/model_registry.json; data/processed/unit2/predictions/demo_forecast.json; src/grocery_optimizer/modelling/forecasting.py; tests/test_unit2_persistence.py; tests/test_unit2_leakage.py |

## Target and evidence limits

- Synthetic hourly demand_target is simulator-generated latent integer demand at store/SKU/hour grain.
- Lot allocated_sales_target is FEFO-allocated sales for one lot, not SKU latent demand.
- FreshRetailNet is continuous normalized observed sales, not real unit counts or measured latent demand. Status-1 stockout rows are censored and excluded from primary fitting/scoring.
- Markdown effects are associations; no causal elasticity or measured waste reduction is claimed.
- The four expired-unit examples are insufficient for a standalone expiry classifier.
- This phase prepares a forecasting component for Unit III; it does not implement the optimizer.
