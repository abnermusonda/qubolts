"""Uncertainty qubolt: choose a marketing-mix model, then say how sure it is.

Decision
    Which candidate regressors enter a linear marketing-mix model (MMM): for
    each media channel, at most one transform (adstock decay x lag, saturated)
    or none; optional controls (price, promotions, holidays, macro series);
    required columns (trend, seasonality) always in.

Objective (maximize)
    The negative BIC (or AIC) of the least squares fit: fit quality traded
    against model size. Media coefficients must come out nonnegative by default.

QUBO
    ``log RSS`` is not quadratic, so the QUBO is the second-order
    inclusion-exclusion expansion of the objective around the stepwise + local
    search model, exact within two toggles of it. Its pairwise terms carry the
    collinearity between transforms: redundant pairs repel, suppressor pairs
    attract. At most one transform per channel is a pair penalty, a size cap a
    slack inequality. Samples are repaired (sign rule included) and polished on
    the exact objective. See :class:`Uncertainty`.

Uncertainty
    ``coefficient_intervals`` (moving-block bootstrap of the chosen model) and
    ``selection_frequency`` (how often each candidate is selected when the
    selection is rerun on resamples). This is the classical Monte Carlo path;
    quantum amplitude estimation would speed it up quadratically, but needs
    fault-tolerant hardware that does not exist yet.

Inputs from Spark
    Weekly (or daily) KPI and spend per channel, the transforms to try, and
    control series; ``synthetic.adstock`` builds the media columns.

Honest benchmarking
    ``qubolts-bench uncertainty`` compares against forward stepwise (the
    fallback) and stepwise + local search (add / drop / swap), and reports
    recovery of the true model on synthetic data. Exact best-subset selection
    by mixed-integer optimization (Bertsimas, King and Mazumder, 2016) and
    penalized regression (lasso, elastic net) are the stronger classical bars
    and are not included: they are not dependencies.

Prior art
    QUBO feature selection (Mücke et al., 2023); TNO's QUBO feature selection
    for ad campaign impact.

Usage::

    from qubolts import solve
    from qubolts.mktg.uncertainty import SelectionProblem, Uncertainty

    problem = SelectionProblem.from_dict(json.load(open("inputs.json")))
    r = Uncertainty()
    model = solve(r, problem).decision
    print(r.fit(problem, model).coefficients)
    print(r.coefficient_intervals(problem, model))
    print(r.selection_frequency(problem))
"""

from .model import Candidate, Decision, SelectionProblem
from .resolver import Fit, Uncertainty
from .synthetic import adstock, selection_scores, synthetic_problem

__all__ = [
    "Candidate",
    "Decision",
    "Fit",
    "SelectionProblem",
    "Uncertainty",
    "adstock",
    "selection_scores",
    "synthetic_problem",
]
