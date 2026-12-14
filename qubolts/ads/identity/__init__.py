"""Identity qubolt: resolve a hard identity cluster by correlation clustering.

Scope
    Only the *hard* local clusters left after classical blocking and
    deterministic matching (shared hashed email, login IDs). Never the full
    graph: production identity graphs are orders of magnitude too large.

Decision
    A cluster label per node (device, cookie, hashed email, MAID): which
    nodes are the same person or household.

Objective (maximize)
    Sum of edge log-odds ``w_uv`` inside clusters: positive edges (likely the
    same entity) reward joining, negative edges reward splitting. This is the
    log-likelihood ratio against "every node alone". Build weights from
    calibrated match probabilities with :func:`log_odds`.

Constraints
    Cannot-link pairs (e.g. two verified logins) and an optional maximum
    cluster size (a household rarely has 40 devices).

QUBO
    ``x_{i,k}`` = node ``i`` takes label ``k``, with node ``i`` limited to labels
    ``0..i`` to remove label-permutation symmetry: ``n(n+1)/2`` variables.

Privacy
    This qubolt touches person-level identifiers, so it is private by design:
    QUBO variables are integer ``(node_index, label)`` pairs, so remote
    backends receive only numbers, and decisions are integer labels in node
    order, so run logs hold no identifiers. Node ids stay in the problem
    object; map back with :meth:`IdentityProblem.clusters`. Still prefer local
    backends, and only pass hashed or pseudonymous node ids.

Honest benchmarking
    ``qubolts-bench identity`` compares against connected components of
    positive edges (deterministic matching), GAEC (greedy merging, the
    fallback) and GAEC + local search, and reports pairwise F1 against the
    synthetic ground truth.

Usage::

    from qubolts import solve
    from qubolts.ads.identity import Identity, IdentityProblem

    problem = IdentityProblem.from_dict(json.load(open("cluster.json")))
    solution = solve(Identity(), problem)
    print(problem.clusters(solution.decision))
"""

from .model import Decision, IdentityProblem, canonical, log_odds, pairwise_scores
from .resolver import Identity
from .synthetic import synthetic_problem

__all__ = [
    "Decision",
    "Identity",
    "IdentityProblem",
    "canonical",
    "log_odds",
    "pairwise_scores",
    "synthetic_problem",
]
