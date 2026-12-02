# Unit IV Viva Questions and Answers

These answers describe the synthetic Phase 6 implementation. They do not imply real-store validation.

1. **What does HDF5 provide?** A hierarchical file format with named groups, datasets and attributes for large numerical data.
2. **Why use groups in the simulation file?** They keep inventory, sensor, product, store and policy results organized by scenario and seed.
3. **What is an HDF5 dataset?** A typed multi-dimensional array stored inside the file, optionally with chunking and compression.
4. **Why use chunking?** It lets a program read or update a selected block without loading the entire dataset.
5. **What does gzip compression change?** It reduces file size at the cost of CPU work during writing and reading.
6. **Why are timestamps stored as UTC nanoseconds?** Numeric timestamps are compact and unambiguous; timezone metadata preserves the display convention.
7. **What is a NumPy structured array?** An array whose records have named fields, such as lot ID, expiry, quantity and cost.
8. **How does the code avoid identifier truncation?** It measures UTF-8 byte widths before creating fixed-width fields and validates each conversion.
9. **What is `np.memmap`?** A NumPy array backed by a binary file so a program can access selected rows without loading the whole array.
10. **Why flush and reopen a memmap?** It verifies persisted bytes and demonstrates read-only access using the recorded dtype and shape.
11. **What is Numba `njit`?** A decorator that compiles supported numerical Python functions to machine code for repeated computation.
12. **Which work runs inside the Numba kernel?** Numeric FEFO allocation, spoilage counting and bounded array-based inventory paths.
13. **Why keep Pandas and the optimizer outside the kernel?** Python objects and model loading are unsuitable for these small compiled numeric loops; orchestration remains readable.
14. **What does FEFO mean?** First-expiring, first-out: sell from the eligible lot with the earliest expiry first.
15. **How is the FEFO kernel checked?** Its lot allocation vector and fulfilled/lost counts are compared with the existing inventory ledger.
16. **What work is parallelized?** Independent seeded simulation replicas; the time steps within each replica remain sequential.
17. **Why not parallelize consecutive inventory hours?** Later inventory depends on receipts, sales, expiry and waste from earlier hours.
18. **What are common random numbers?** Paired policies share the same exogenous weather, traffic, sensor path and keyed demand/spoilage draw at corresponding conditions.
19. **Why can realized demand differ between policies?** The assumed demand intensity depends on markdown price, so the shared random draw is applied to different rates.
20. **What is the optimizer allowed to see?** Decision-time lot state and lagged sales, traffic and prior-day weather.
21. **What information is withheld from the optimizer?** Current-day demand truth, hidden scenario multipliers, future weather/sensor outcomes and future random draws.
22. **Why is an optimizer recommendation still marked for review?** Unit III is decision support; the experiment assumes approval only to simulate a hypothetical policy.
23. **What happens when a recommendation is unsupported?** The run records the failure and uses the explicitly configured eligible Phase 2 markdown rule.
24. **How is waste reduction calculated?** Baseline waste minus optimized waste, divided by baseline waste; a zero baseline produces no relative percentage.
25. **How is profit calculated?** Revenue minus acquisition spend and opening stock value, plus closing stock value, minus disposal expense.
26. **Why is closing inventory given value?** Unsold stock that has not expired remains an asset and should not be treated as waste.
27. **How is conservation checked?** For each lot, receipts minus sales, physical waste/disposal and remaining quantity must equal zero.
28. **Is the simulated price response causal evidence?** No. It is a configured synthetic assumption and cannot establish real-world markdown impact.
29. **What does the kernel benchmark include?** Controlled numerical transitions; it separates JIT compilation from warmed execution and excludes model/DP latency.
30. **What should be expanded in Unit V?** Dashboard-ready summaries can be consumed later, but Spark, PyTorch and application services are intentionally outside Phase 6.
