"""Assignment qubolt: match creatives to audiences (or placements).

Decision
    ``x_{c,a}`` = creative ``c`` runs in audience ``a``'s rotation, one variable
    per eligible pair (brand-safety exclusions have no variable).

Objective (maximize)
    ``sum r_ca x_ca`` minus creative fatigue between overlapping audiences:
    ``sum_c fatigue_c sum_{a<b} share_ab * min(r_ca, r_cb) * x_ca x_cb``. The
    users two audiences share see the creative twice and respond less.

Constraints (penalties)
    * each audience rotates between ``min_creatives`` and ``max_creatives``
    * each creative is used at most ``max_uses`` times (rotation, approvals)
    * exclusions: the pair simply has no variable

Honest benchmarking
    Without fatigue this is a bipartite b-matching that min-cost flow solves
    exactly (:meth:`Assignment.flow_reference`, also the fallback baseline).
    A QUBO backend can only add value through the fatigue terms;
    ``qubolts-bench assignment`` reports it against flow and flow + local search.

Inputs from Spark
    Predicted value per (creative, audience) (impressions x CTR x value),
    audience overlap shares, per-creative fatigue and caps, exclusion lists.

Usage::

    from qubolts import solve
    from qubolts.ads.assignment import Assignment, AssignmentProblem

    problem = AssignmentProblem.from_dict(json.load(open("inputs.json")))
    solution = solve(Assignment(), problem)
    print(Assignment().plan(problem, solution.decision), solution.objective)
"""

from .model import AssignmentProblem, Audience, Creative, Decision
from .resolver import Assignment
from .synthetic import synthetic_problem

__all__ = [
    "Assignment",
    "AssignmentProblem",
    "Audience",
    "Creative",
    "Decision",
    "synthetic_problem",
]
