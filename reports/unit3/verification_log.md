# Unit III Verification Log

## Final verification

The full repository test suite passed: **78 tests**. Python compilation completed for `src/`, `scripts/`, and `tests/`; `pip check` reported no broken requirements. The Unit III end-to-end run completed with all integrity checks passing.

The output comparison used identical seeded inputs for scalar Python, NumPy, and Numba. Maximum absolute output error was zero for each recorded workload. Numba kernel definition/compilation and first invocation are timed separately from warm execution.

## Issues found and corrected during implementation

- The initial multi-lot DP test expected deterministic full FEFO allocation even though the model now integrates a Poisson demand distribution. The assertion was changed to check expected allocation and conservation across probability-weighted outcomes.
- The vectorization comparison initially passed the reward array as NumPy's optional output buffer to `abs`, mutating the value under comparison. It now computes a separate difference array before comparing.
- Pytest initially interpreted a project-root constant as a fixture request. The test now receives the path through explicit setup and exercises the intended file validation.
- After the benchmark report separated kernel-definition compilation from first invocation, the stage runner still requested the previous combined result key and raised `KeyError`. The runner now reads the two explicit timing fields, and the benchmark stage completes.
- Visual review found that null markdowns on probable no-stock states compressed the schedule chart's date axis. The plot now shows probability mass by markdown and a separate no-saleable-stock segment across the full horizon.

These were implementation/test-harness defects found and fixed during development. The final full test and pipeline runs completed successfully.
