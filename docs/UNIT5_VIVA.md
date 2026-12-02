# Unit V Viva Questions

1. **Why use Spark for this project?**  
   It demonstrates distributed DataFrame and RDD processing over the synthetic POS and sensor records, with bounded local execution for this laptop.

2. **Why declare explicit schemas?**  
   They keep identifiers, quantities, prices, booleans, and timestamps typed consistently instead of relying on inference.

3. **Which timezone does the Spark job use?**  
   Asia/Kolkata, matching the scenario's local decision timestamps.

4. **What Spark aggregates are produced?**  
   Daily store/SKU sales, daily store revenue, category sales, hourly sensor summaries, and product-specific temperature summaries/excursions.

5. **What do the RDD transformations do?**  
   `map` builds store/SKU keys, `filter` removes nonpositive quantities, and `reduceByKey` sums quantities. `count` and `collect` trigger actions.

6. **How was the RDD calculation checked?**  
   Its 90 store/SKU totals and 95,527 total units match the corresponding DataFrame aggregation.

7. **What does the Catalyst plan show?**  
   The saved extended plan records parsed, analyzed, optimized, and physical plans for a filtered POS-to-product join and category aggregation.

8. **Which optimizations are visible in that plan?**  
   Projected read schemas, pushed filters, a broadcast hash join, and partial/final hash aggregation.

9. **Why is Parquet written through PyArrow on Windows?**  
   Spark computation succeeds, but this machine lacks Hadoop `winutils.exe`; the bounded result frames are persisted with the existing PyArrow dependency.

10. **What is inside the `grocery_audit` wheel?**  
    Reusable inventory conservation, sales reconciliation, quantity validation, expiry/quarantine, and source-integrity checks.

11. **How was the wheel verified?**  
    It was built, inspected for package files, installed into a temporary target without dependencies, imported, and used to flag invalid quantities.

12. **Why is the neural dataset at store/SKU/day grain?**  
    Demand is SKU-level while spoilage begins at lot-level; a common daily grain pairs targets without copying one demand target onto multiple lots.

13. **What is the demand target window?**  
    The sum of 24 hourly latent-demand labels from 08:00 through the next 08:00; the scenario has 14 open hours, with closed-hour labels zero.

14. **How is spoilage represented?**  
    Positive spoilage units divided by saleable opening units is the per-unit target; exposure weighting preserves the binomial lot-count meaning. A binary event flag supports event metrics.

15. **Why exclude expiry and quarantine disposal from that target?**  
    They are separate outcomes in the source contracts, not probabilistic pre-expiry spoilage.

16. **How is leakage limited?**  
    Predictors use decision-time or lagged values, preprocessing is fit only on training rows, and windows crossing chronological splits are excluded.

17. **What is the network architecture?**  
    A shared 64/32 ReLU trunk feeds scalar demand and spoilage heads.

18. **Why Softplus and BCE-with-logits?**  
    Softplus constrains demand to nonnegative values. The spoilage head returns raw logits for numerically stable `BCEWithLogitsLoss`; sigmoid produces inference probabilities.

19. **How are task loss and imbalance handled?**  
    SmoothL1 demand loss and exposure-weighted binary cross entropy are each weighted 1.0. Positive class weighting is estimated from training units only and capped at 25.

20. **What are the current neural results and their limits?**  
    The 7,830-row dataset has 5,580/1,080/1,170 chronological rows, but Windows Application Control blocks `torch_python.dll` (`WinError 4551`). No training metrics or weights are claimed. Even when run, the labels are synthetic and are not food-safety probabilities.
