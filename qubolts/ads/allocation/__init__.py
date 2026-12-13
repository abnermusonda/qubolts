"""Allocation qubolt: split a budget across campaigns, channels and dayparts.

Decision
    For each line item ``i`` choose one spend level ``k`` from a discrete ladder
    (e.g. 10%, 20%, ... 100% of max), or nothing. Binary variables ``x_{i,k}``;
    "unfunded" has no variable.

Objective (maximize)
    ``sum_{i,k} R_i(k) x_{i,k}`` where ``R_i`` is the predicted response curve
    (diminishing or S-shaped returns), minus cannibalization
    ``sum C_{ij}(k,l) x_{i,k} x_{j,l}`` with
    ``C_{ij}(k,l) = share_ij * min(R_i(k), R_j(l))`` between line items that
    reach the same users, so overlap grows with spend.

Constraints (penalties)
    * at most one level per line item: ``sum_{k<l} x_{i,k} x_{i,l}`` (no slack)
    * total budget: ``sum spend(k) x_{i,k} <= B`` (``add_budget_constraint``)
    * optional per-channel spend caps, encoded the same way
    * pacing per day is not modeled yet

Honest benchmarking
    Without cannibalization this is a multiple-choice knapsack that dynamic
    programming solves exactly (:meth:`Allocation.dp_reference`), and with
    concave curves greedy is near-optimal. QUBO backends can only add value
    when cannibalization or S-shaped curves matter; ``qubolts-bench allocation``
    reports both regimes against the DP and greedy+local-search references.

Usage::

    from qubolts import solve
    from qubolts.ads.allocation import Allocation, AllocationProblem

    problem = AllocationProblem.from_dict(json.load(open("inputs.json")))
    solution = solve(Allocation(), problem)
    print(Allocation().spend_plan(problem, solution.decision), solution.objective)

Inputs from Spark
    Response curves per line item (from MMM or historical bid landscapes),
    pairwise audience overlap between line items, spend ladders, caps.

Prior art
    Recruit Communications + D-Wave showed QUBO budget pacing beating greedy
    allocation for display advertising.
"""

from .model import AllocationProblem, Decision, LineItem
from .resolver import Allocation, ladder_from_curve
from .synthetic import synthetic_problem

__all__ = [
    "Allocation",
    "AllocationProblem",
    "Decision",
    "LineItem",
    "ladder_from_curve",
    "synthetic_problem",
]
