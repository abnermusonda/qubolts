# Changelog

## 0.1.0 (unreleased)

* Core: resolver contract, QUBO penalty helpers (unbalanced and slack budget
  encodings), router, solve pipeline with repair, validation and baseline
  fallback, JSONL run log.
* Backends: exact, simulated annealing, tabu, steepest descent (dwave-samplers);
  D-Wave Leap hybrid and QPU (optional); Braket placeholder.
* Segment selection qubolt with overlap-aware objective, greedy baselines,
  repair and local search, synthetic generator, Spark/Fabric job.
* Allocation qubolt (`qubolts.ads.allocation`): split a budget across line
  items using per-item spend ladders, with spend-dependent cannibalization
  (`share_ij * min(R_i, R_j)`) and optional per-channel caps. "Unfunded" has no
  variable, so the per-item constraint is an at-most-one pair penalty. Includes
  a vectorized single- and pair-move local search, a cannibalization-aware
  greedy baseline, an exact multiple-choice-knapsack DP reference
  (`dp_reference`), a synthetic generator and `qubolts-bench allocation`.
* Coverage qubolt (`qubolts.ads.coverage`): choose publishers to maximize
  expected people reached within an effective frequency band, with Poisson
  exposures per audience cell, budget, per-channel caps and a publisher cap.
  The QUBO is a second-order Taylor expansion of the exact objective around
  the greedy + local search plan (closed-form Poisson-tail derivatives); samples are polished
  with an add / drop / swap / add-pair local search on the exact objective.
  Includes naive and greedy baselines, `reach_report`, a synthetic generator
  and `qubolts-bench coverage`.
* Assignment qubolt (`qubolts.ads.assignment`): assign creatives to
  audiences under rotation bounds, creative usage caps and brand-safety
  exclusions, with creative fatigue between overlapping audiences
  (`fatigue_c * share_ab * min(r_ca, r_cb)`). Excluded pairs have no variable.
  Includes an exact min-cost-flow reference for the fatigue-free problem
  (also the fallback baseline), a fatigue-aware greedy, an add / drop /
  replace / relocate / exchange local search, a synthetic generator and
  `qubolts-bench assignment`.
* Identity qubolt (`qubolts.ads.identity`): resolve hard identity clusters
  by correlation clustering on match log-odds (`log_odds` helper), with
  cannot-link pairs, an optional cluster-size cap and a weight for pairs with
  no candidate edge. Symmetry-broken encoding (`n(n+1)/2` variables).
  Private by design: QUBO variables and decisions are integers, so remote
  backends and run logs never see node ids. Includes connected-components and
  GAEC references, a move / split / merge / swap local search, a synthetic
  generator with ground truth, `pairwise_scores`, and `qubolts-bench
  identity`, which also reports pairwise F1.
* Scheduling qubolt (`qubolts.mktg.scheduling`): place syncs, refreshes and
  sends into time slots under per-platform rate limits (capacity per slot),
  release times, weighted lateness against due dates, per-slot start costs,
  optional (skippable) jobs, precedence with lags and per-segment spacing.
  One-hot start encoding with a skip variable for optional jobs; capacity is a
  slack inequality only where it can bind. Includes an earliest-due-date list
  scheduler with a min-conflicts rescue (the fallback), a move / skip /
  exchange / ejection local search, `timetable`, a synthetic generator and
  `qubolts-bench scheduling`.
* `qubolts-bench` scoring hook and `summarize_metric` for extra metrics.
* Shared input validation in `qubolts.core.validate`.
* Uncertainty qubolt (`qubolts.mktg.uncertainty`): choose the regressors of
  a marketing-mix model (at most one adstock / lag transform per channel,
  optional controls, required trend and seasonality, optional size cap) by
  BIC or AIC, with nonnegative media coefficients. The QUBO is the
  second-order inclusion-exclusion expansion of the criterion around the
  stepwise + local search model (exact within two toggles of it); samples
  are repaired and polished with a rank-one-update add / drop / swap local
  search. Uncertainty via moving-block bootstrap: `coefficient_intervals`
  and `selection_frequency`. Includes `fit`, a synthetic generator with
  collinear spend and a known true model, `selection_scores` and
  `qubolts-bench uncertainty`.
* `qubolts-bench` benchmark harness.

### Fixes

* `solve(..., fallback=False)` now raises `NoFeasibleSolution` when no backend
  sample is feasible, instead of returning the baseline under the backend's
  name. `qubolts-bench` records such runs as failures (new `feasible` column)
  rather than crediting the backend with the baseline's objective.
* `SegmentSelectionProblem` and `Segment` validate inputs: finite, positive
  budget; non-negative integer sizes, overlaps and `max_segments`; finite
  non-negative costs; overlaps must name known segments. Strings, booleans,
  NaN and infinities are rejected (a string `size` used to become a repeated
  string). `Decimal` values from Spark are accepted.
* Segment ids may not start with the reserved `slack_` prefix, which made them
  indistinguishable from QUBO slack variables and silently dropped them.
* `solve` rejects `tags` that shadow run-log fields (`backend`, `objective`,
  `ts`, ...) before solving, instead of crashing after the solve.
* `qubolts-bench` summaries no longer divide by zero when a reference
  objective is 0; undefined lifts show as `n/a`.
