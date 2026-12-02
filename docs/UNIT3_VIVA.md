# Unit III Viva Questions and Answers

1. **What problem does this optimizer solve?**  
   It chooses a markdown from a configured list to maximize expected value over a short inventory horizon.

2. **Why use dynamic programming?**  
   Today's price changes sales and the stock left for later days, so each decision depends on future inventory.

3. **What is a state in the single-lot solver?**  
   The integer number of saleable units still in the lot.

4. **What is a state in the multi-lot solver?**  
   A tuple containing saleable units for each lot.

5. **What does FEFO mean?**  
   First Expiry, First Out: sell the lot with the earliest expiry first.

6. **Why is demand shared across lots?**  
   A store/SKU has one demand stream. Repeating the full demand once per lot would double count sales.

7. **How does the DP choose an action?**  
   It compares expected revenue and costs for each supported markdown plus the value of future inventory.

8. **What does backward induction mean?**  
   It solves the last period first, then works backward so earlier choices include later consequences.

9. **How do you handle fractional demand predictions?**  
   The single-lot solver uses floor/ceiling counts with probabilities that preserve the mean. The multi-lot solver uses a Poisson count scenario.

10. **Why cap demand outcomes at the stock quantity?**  
    Sales cannot exceed inventory. Merging all demand at or above stock preserves expected fulfilled sales.

11. **Is the Poisson assumption learned from data?**  
    No. It is an explicit illustrative count assumption and its dispersion is not calibrated here.

12. **How is spoilage represented?**  
    Each unsold unit has a configured per-period spoilage probability; survivor counts follow a binomial distribution.

13. **What happens at expiry?**  
    Remaining units in an expiring lot are counted as expiry waste and leave the next state.

14. **Why is acquisition cost excluded from the DP?**  
    It has already been incurred and does not change with today's markdown. The report subtracts it once in cohort profit.

15. **What is terminal inventory value?**  
    It is a configured continuation value for stock still saleable when the planning horizon ends.

16. **What does the NumPy reward tensor contain?**  
    Immediate reward candidates for each period, inventory state, and markdown action.

17. **What is broadcasting?**  
    NumPy applies compatible shaped arrays across dimensions without a Python loop for every cell.

18. **What is an array stride?**  
    It tells how many bytes NumPy moves in memory to advance one position along an axis.

19. **What is the difference between C and Fortran order?**  
    C order stores the last axis contiguously; Fortran order stores the first axis contiguously.

20. **What is a NumPy view?**  
    A new array object that refers to the same underlying memory; changing one may affect the other.

21. **Why benchmark a scalar implementation too?**  
    It provides a simple reference to check correctness and measure the effect of vectorization or compilation.

22. **What does `guvectorize` do here?**  
    It applies a compiled generalized function to array cores, producing candidate rewards for batches of rows.

23. **Why report Numba compilation separately?**  
    Compilation is an initial setup cost. Warm-call timing measures repeated use after that cost.

24. **Why can NumPy be slower for one row?**  
    Array setup and dispatch can cost more than a tiny scalar loop; vectorization pays off on larger batches.

25. **What does the support audit protect against?**  
    It marks forecast contexts with too little matching training evidence so they are not silently treated as reliable actions.

26. **Does this prove markdown causes the forecasted demand increase?**  
    No. The synthetic model's markdown relationship is an association, not a causal experiment.

27. **Does the recommendation change real prices automatically?**  
    No. The output requires human review and is not an autonomous pricing service.

28. **What is a major limitation of the example?**  
    Demand, spoilage, and terminal-value assumptions are scenario inputs, so projections need real-world validation before operational use.
