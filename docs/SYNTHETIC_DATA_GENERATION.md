# Phase 2 Synthetic Data Generation

## Commands

From the project root, use the project virtual environment:

```powershell
.\.venv\Scripts\python.exe scripts\generate_scenario.py --seed 42 --days 7
.\.venv\Scripts\python.exe scripts\generate_scenario.py --seed 42
.\.venv\Scripts\python.exe scripts\validate_synthetic.py
```

Runs shorter than the configured 90 days are written to a separate `data/interim/phase2_smoke_<days>d_seed<seed>/` run root. The full run writes to `data/raw/synthetic/`, `data/processed/`, `reports/`, and `outputs/figures/phase2/`. Existing generated files are preserved by default. Use `--force` to replace only the known Phase 2 output files at that run root, or use `--output-dir` for a separate version. No source data files are modified.

## Simulation sequence

1. Build 30 fictional SKUs and three fictional stores from the configured category and product assumptions. Use numeric FoodKeeper duration references only when product name, storage condition and duration unit are explicit and the match is suitable. Otherwise use the named product template assumption.
2. Estimate a relative open-hour demand profile from the FreshRetailNet training split in streaming batches. Within each training row, normalize available open-hour `hours_sale` values to shares, omit hours marked out of stock, average the in-stock shares, and renormalize. The evaluation file is never opened. Normalized source amounts are not converted to units.
3. Generate city-correlated synthetic weather, size- and calendar-sensitive hourly footfall, and four hourly synthetic sensor streams per store. Temperature exposure at time `t` uses only readings available through `t`.
4. At the daily review time, order enough inventory to move toward a variable coverage target. Each positive receipt creates a new lot with a unique ID, a positive integer quantity, an acquisition cost, and a product-specific batch expiry.
5. At each timestamp, process the scheduled receipt, current sensor reading and exposure, expiry, quarantine and due quarantine disposal. At opening, record the SKU/store markdown and decision-time lot features before drawing demand.
6. Generate hourly integer latent demand from a Poisson distribution. Its mean combines product demand, store size, source-informed relative hour shape, weekend and synthetic event effects, realized synthetic footfall and weather, and the configured price response `(selling_price / list_price) ** (-elasticity)`.
7. Cap sales at saleable inventory and allocate them to earliest expiry first. Record one positive hourly item line in POS and a separate lot allocation for every lot used. Lost demand remains in `demand_truth.parquet`.
8. At close, draw separate probabilistic temperature-related and other pre-expiry spoilage counts. Expired inventory is removed once at the first timestamp at or after `expiry_at`. Quarantined quantities are unavailable to sales and are disposed after the configured hold period unless they expire first.
9. Build one-hour store/SKU demand targets and 24-hour lot targets. A lot target is allocated from the event ledger to that lot, so lot targets reconcile to sales and waste without duplicating SKU labels. Export a separate inference feature table without labels.

## Inventory and event ordering

At the same timestamp, deterministic order is `RECEIPT`, sensor exposure update, `EXPIRY`, `QUARANTINE`, due `DISPOSAL`, opening `MARKDOWN` and feature snapshot, `SALE`, then close-time `SPOILAGE`. `event_sequence` records this order. Quarantine is an eligibility state change and is not subtracted from physical stock. The lot conservation equation is:

```text
receipt quantity = sales + spoilage + expiry + disposal + closing physical quantity
```

The simulator carries lot state across train, validation and test. A lot is not reset at a boundary. Labeled lot-decision rows whose complete 24-hour target window crosses their assigned boundary are excluded; earlier history remains available as it would be at prediction time.

## Reproducibility and provenance

The NumPy generator is initialized from the configured seed. All generated rows use `origin=synthetic`. The generator writes the source tables, lot event ledger, feature exports, row-count and SHA-256 manifest, split report, calibration report, validation report, summary and SVG validation figures. The SVGs show generated data only and are not model results.
