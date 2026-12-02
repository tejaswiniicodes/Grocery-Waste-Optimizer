# Unit I viva questions and answers

1. **Why use a `Product` class?** It validates and groups stable SKU facts such as category, shelf life, price, storage zone, and temperature limit.
2. **Why does a lot compose a product?** Many lots can refer to one SKU's definition while each lot keeps its own receipt, expiry, and quantity state.
3. **Why are quantity fields private?** Callers must change quantity through receipt, sale, quarantine, or removal methods so invariants cannot be bypassed.
4. **Why require a timestamp in `remaining_shelf_life`?** Expiry is time dependent; an implicit clock makes tests and replay order non-reproducible.
5. **What does timezone-aware mean here?** Every movement and decision timestamp includes a timezone/offset; loaders normalize to the scenario timezone.
6. **What is FEFO?** First Expired, First Out: eligible lots are sorted by expiry, then receipt time and lot ID for deterministic ties.
7. **How does a strict FEFO sale avoid partial mutation?** It totals eligible stock before decrementing any lot; insufficient stock raises before the first write.
8. **What happens at the expiry boundary?** A lot is expired when `at >= expiry_at`, so it cannot be sold at the exact expiry instant.
9. **Can quarantined inventory be sold?** No. Quarantined units are excluded from available stock and a fully quarantined lot raises a specific exception.
10. **Why is quarantine not counted as waste?** It changes saleable state without changing physical units; disposal later removes the units from physical stock.
11. **What is an ABC loader?** It defines a common abstract interface that concrete format-specific loaders must implement.
12. **How is polymorphism used by loaders?** A registry returns CSV, JSON Lines, or Parquet implementations, all called through `load()`.
13. **How are malformed timestamps handled?** They become validation errors; malformed rows are not silently dropped.
14. **Why validate key uniqueness?** Duplicate event or dimension keys can multiply joins or apply the same movement twice.
15. **Why have both event replay and POS replay?** The main ledger uses lot events once; an independent POS lane recalculates FEFO and compares to stored allocations without double-counting sales.
16. **Why check `stock_before` and `stock_after` independently?** They are audit claims from the source stream; the ledger computes its own state before comparing.
17. **What does physical reconciliation measure?** Opening stock plus receipts minus sales and physical waste minus closing stock must equal zero.
18. **What does `SpoilageThresholdError` contain?** Store, SKU, lot, temperature, exposure, threshold, timestamp, and a reason for an audit trail.
19. **Are the temperature limits food-safety recommendations?** No. They are existing synthetic scenario assumptions used only in this academic implementation.
20. **Why use `pd.melt()`?** It converts each 24-element hourly array into a row per hour, which is easier to join, summarize, and inspect.
21. **How are the two melted arrays aligned?** By an explicit source-row key and hour number, with a one-to-one join validation.
22. **What does a backward `merge_asof` guarantee?** It selects the latest eligible prior timestamp and avoids joining a future observation; a tolerance limits staleness.
23. **Why shift before rolling sales?** `shift(1)` ensures the current interval's outcome is not part of its own feature window.
24. **Why separate labels from features?** Prediction-time exports can then be inspected without target columns accidentally entering a model input.
25. **What is the FreshRetailNet split treatment?** Only the train sample is opened for shaping; normalized sales and censored availability are preserved, and the eval sample is not loaded.
