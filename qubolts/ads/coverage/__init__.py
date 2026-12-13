"""Coverage qubolt: buy the publisher mix with the most reach at an effective frequency.

Decision
    Which publishers / platforms / programs to buy, ``x_p`` binary.

Objective (maximize)
    Expected people reached within an effective frequency band
    ``[min_frequency, max_frequency]``, summed over audience cells. A person in
    cell ``c`` sees ``N_c ~ Poisson(sum_p exposure[p, c] x_p)`` impressions.
    ``min_frequency = 1`` is plain unique reach (diminishing returns); a
    *minimum effective frequency* of 2+ makes publishers complements.

QUBO
    The objective is not quadratic, so the QUBO is its second-order Taylor
    expansion per cell around the exposure levels of the greedy + local
    search plan, using the
    closed-form derivatives of the Poisson tail. Samples are repaired and
    polished on the exact objective. See :class:`Coverage`.

Constraints
    Budget and per-channel spend caps (``add_budget_constraint``), optional
    maximum number of publishers.

Inputs from Spark
    Cell populations and average exposures per publisher x cell (panel data,
    clean-room overlap counts, or impression logs aggregated per cell).

Honest benchmarking
    ``qubolts-bench coverage`` compares against a planner's naive ranking, the
    greedy fallback and greedy + local search (add / drop / swap / add-pair).

Prior art
    Recruit's TV ad allocation targeting Minimum Effective Frequency.

Usage::

    from qubolts import solve
    from qubolts.ads.coverage import Coverage, CoverageProblem

    problem = CoverageProblem.from_dict(json.load(open("inputs.json")))
    solution = solve(Coverage(), problem)
    print(sorted(solution.decision), Coverage().reach_report(problem, solution.decision))
"""

from .model import Cell, CoverageProblem, Decision, Publisher, effective_share
from .resolver import Coverage
from .synthetic import synthetic_problem

__all__ = [
    "Cell",
    "Coverage",
    "CoverageProblem",
    "Decision",
    "Publisher",
    "effective_share",
    "synthetic_problem",
]
