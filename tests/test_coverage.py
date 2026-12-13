import itertools
import json
import math

import dimod
import numpy as np
import pytest

from qubolts import RunLog, solve
from qubolts.ads.coverage import (
    Cell,
    Coverage,
    CoverageProblem,
    Publisher,
    effective_share,
    synthetic_problem,
)
from qubolts.ads.coverage.model import effective_share_derivatives
from qubolts.bench import bench_coverage, summarize


def brute_force(resolver, problem):
    ids = [p.id for p in problem.publishers]
    best = (float("-inf"), frozenset())
    for k in range(len(ids) + 1):
        for combo in itertools.combinations(ids, k):
            d = frozenset(combo)
            if resolver.is_feasible(problem, d):
                obj = resolver.objective(problem, d)
                if obj > best[0]:
                    best = (obj, d)
    return best


def poisson_band(lam, fmin, fmax):
    def pmf(k):
        return math.exp(-lam) * lam**k / math.factorial(k)

    if fmax is None:
        return 1.0 - sum(pmf(k) for k in range(fmin))
    return sum(pmf(k) for k in range(fmin, fmax + 1))


def tiny(**kw):
    """Two complementary publishers on cell x, one standalone on cell y."""
    d = dict(
        publishers=[Publisher("a", 1.0), Publisher("b", 1.0), Publisher("c", 1.0)],
        cells=[Cell("x", 1.0), Cell("y", 1.0)],
        exposure={("a", "x"): 1.0, ("b", "x"): 1.0, ("c", "y"): 0.5},
        budget=2.0,
        min_frequency=2,
    )
    d.update(kw)
    return CoverageProblem(**d)


# --- the frequency model -------------------------------------------------------


@pytest.mark.parametrize("fmin, fmax", [(1, None), (2, None), (3, None), (2, 4), (1, 1)])
def test_effective_share_matches_poisson(fmin, fmax):
    lam = np.array([0.0, 0.3, 1.0, 2.5, 6.0])
    got = effective_share(lam, fmin, fmax)
    want = [poisson_band(x, fmin, fmax) for x in lam]
    assert got == pytest.approx(want, abs=1e-12)


@pytest.mark.parametrize("fmin, fmax", [(1, None), (2, None), (3, None), (2, 4), (3, 3)])
def test_derivatives_match_finite_differences(fmin, fmax):
    lam = np.array([0.2, 0.9, 1.7, 3.4])
    h = 1e-4
    _, g1, g2 = effective_share_derivatives(lam, fmin, fmax)

    def f(v):
        return effective_share(v, fmin, fmax)

    assert g1 == pytest.approx((f(lam + h) - f(lam - h)) / (2 * h), abs=1e-6)
    assert g2 == pytest.approx((f(lam + h) - 2 * f(lam) + f(lam - h)) / h**2, abs=1e-4)


def test_min_frequency_one_is_plain_reach():
    p = synthetic_problem(n=8, seed=0)
    r = Coverage()
    d = r.baseline(p)
    report = r.reach_report(p, d)
    assert report["effective_reach"] == pytest.approx(report["reach_1plus"])
    assert report["effective_reach"] == pytest.approx(r.objective(p, d))
    assert report["reach_1plus"] <= report["population"]


# --- model ---------------------------------------------------------------------


def test_round_trips_through_json():
    p = synthetic_problem(n=10, seed=2, min_frequency=2, max_frequency=5, channel_caps=True)
    again = CoverageProblem.from_dict(json.loads(json.dumps(p.to_dict())))
    assert again.to_dict() == p.to_dict()


@pytest.mark.parametrize(
    "change",
    [
        {"budget": float("nan")},
        {"budget": 0},
        {"min_frequency": 0},
        {"min_frequency": 1.5},
        {"min_frequency": 3, "max_frequency": 2},
        {"max_publishers": -1},
        {"exposure": {("a", "x"): -1.0}},
        {"exposure": {("a", "x"): "1"}},
        {"exposure": {("ghost", "x"): 1.0}},
        {"exposure": {("a", "nowhere"): 1.0}},
        {"channel_caps": {"c": -1}},
        {"publishers": [Publisher("a", 1.0), Publisher("a", 2.0)]},
        {"cells": [Cell("x", 1.0), Cell("x", 2.0)]},
    ],
)
def test_rejects_bad_problems(change):
    with pytest.raises((ValueError, TypeError)):
        tiny(**change)


@pytest.mark.parametrize(
    "make",
    [
        lambda: Publisher("slack_p", 1.0),
        lambda: Publisher("p", -1.0),
        lambda: Publisher("p", float("inf")),
        lambda: Publisher("p", 1.0, channel="slack_c"),
        lambda: Cell("", 1.0),
        lambda: Cell("c", -5.0),
    ],
)
def test_rejects_bad_parts(make):
    with pytest.raises((ValueError, TypeError)):
        make()


# --- encoding ------------------------------------------------------------------


@pytest.mark.parametrize("fmin", [1, 3])
def test_bqm_matches_surrogate_when_budget_cannot_bind(fmin):
    p = synthetic_problem(n=8, seed=4, min_frequency=fmin)
    p = CoverageProblem(p.publishers, p.cells, p.exposure, budget=1e12, min_frequency=fmin)
    r = Coverage()
    offset, h, J = r.surrogate(p)
    bqm = r.build_bqm(p)
    scale = float(np.max(np.abs(h)))
    ids = [x.id for x in p.publishers]
    for bits in itertools.islice(itertools.product((0, 1), repeat=len(ids)), 0, None, 7):
        x = np.array(bits, dtype=float)
        sample = dict(zip(ids, bits, strict=True))
        assert bqm.energy(sample) * scale == pytest.approx(-(h @ x + x @ J @ x), rel=1e-9)


@pytest.mark.parametrize("fmin", [1, 2, 3])
def test_surrogate_is_exact_at_its_operating_point(fmin):
    p = synthetic_problem(n=12, seed=1, min_frequency=fmin)
    r = Coverage()
    offset, h, J = r.surrogate(p)
    plan = r.local_search(p, r.baseline(p))  # the operating point
    x0 = np.array([x.id in plan for x in p.publishers], dtype=float)
    assert offset + h @ x0 + x0 @ J @ x0 == pytest.approx(r.objective(p, plan))


def test_surrogate_rewards_complements_below_the_inflection():
    # min_frequency 3, budget for one publisher: the plan buys a, so cell x sits
    # at lambda = 1, where P(N >= 3) is still convex. Buying a and b together
    # must then carry a positive pair bonus.
    _, _, J = Coverage().surrogate(tiny(min_frequency=3, budget=1.0))
    assert J[0, 1] > 0


def test_surrogate_pair_term_turns_negative_past_saturation():
    # with budget for everything the operating point is lambda = 2 on cell x,
    # past the inflection of P(N >= 2): more exposure there has diminishing value
    _, _, J = Coverage().surrogate(tiny(budget=1e9))
    assert J[0, 1] < 0


def test_decode_ignores_slack_and_unknown_labels():
    p = tiny()
    sample = {"a": 1, "b": 0, "c": 1, "slack_budget_0": 1, "ghost": 1}
    assert Coverage().decode(p, sample) == {"a", "c"}


# --- feasibility, repair, local search -----------------------------------------


def test_is_feasible_checks_every_constraint():
    r = Coverage()
    assert r.is_feasible(tiny(), {"a", "b"})
    assert not r.is_feasible(tiny(), {"a", "b", "c"})  # budget
    assert not r.is_feasible(tiny(budget=10, max_publishers=1), {"a", "b"})
    caps = tiny(
        budget=10,
        publishers=[Publisher("a", 1.0, "tv"), Publisher("b", 1.0, "tv"), Publisher("c", 1.0)],
        channel_caps={"tv": 1.0},
    )
    assert not r.is_feasible(caps, {"a", "b"})
    assert r.is_feasible(caps, {"a", "c"})
    assert not r.is_feasible(tiny(), {"ghost"})


def test_pair_move_finds_complements_greedy_cannot_see():
    r = Coverage()
    p = tiny()
    # min_frequency 2, budget for two. Alone, a reaches 26% of x twice and c 9%
    # of y; a + b together reach 59% of x. Best improvement from nothing must
    # take the pair in one move.
    assert r.local_search(p, frozenset()) == {"a", "b"}
    assert r.objective(p, {"a", "b"}) == pytest.approx(poisson_band(2.0, 2, None))


@pytest.mark.parametrize("seed", range(4))
def test_repair_makes_everything_feasible(seed):
    r = Coverage()
    p = synthetic_problem(n=15, seed=seed, channel_caps=True, cap_share=0.3, max_publishers=5)
    everything = frozenset(x.id for x in p.publishers)
    assert not r.is_feasible(p, everything)
    fixed = r.repair(p, everything)
    assert r.is_feasible(p, fixed)
    assert r.local_search(p, fixed) == fixed  # a local optimum


@pytest.mark.parametrize("fmin", [1, 3])
def test_local_search_never_worsens(fmin):
    r = Coverage()
    p = synthetic_problem(n=25, seed=2, min_frequency=fmin, channel_caps=True)
    for start in (frozenset(), r.naive_baseline(p), r.baseline(p)):
        out = r.local_search(p, start)
        assert r.is_feasible(p, out)
        assert r.objective(p, out) >= r.objective(p, start) - 1e-9


# --- optimality ----------------------------------------------------------------


@pytest.mark.parametrize("kw", [{}, {"channel_caps": True}, {"max_publishers": 3}])
@pytest.mark.parametrize("fmin", [1, 3])
@pytest.mark.parametrize("backend", ["exact", "sa", "tabu"])
def test_near_optimal_on_small_problems(backend, fmin, kw):
    r = Coverage()
    p = synthetic_problem(n=10, seed=fmin, min_frequency=fmin, **kw)
    opt, _ = brute_force(r, p)
    sol = solve(r, p, backend=backend, fallback=False)
    assert sol.feasible
    assert sol.objective >= opt * 0.99


def test_qubo_backend_beats_greedy_local_search_at_high_min_frequency():
    # seed 0, n=20, min_frequency 3 with channel caps: the instance from the
    # benchmark where complementary publishers matter
    r = Coverage()
    p = synthetic_problem(n=20, seed=0, min_frequency=3, channel_caps=True)
    gls = r.objective(p, r.local_search(p, r.baseline(p)))
    sol = solve(r, p, backend="sa", fallback=False, seed=0)
    assert sol.objective > gls * 1.005


def test_never_worse_than_baseline_with_fallback():
    r = Coverage()
    for seed in range(3):
        p = synthetic_problem(n=30, seed=seed, min_frequency=2)
        sol = solve(r, p, backend="descent", num_reads=3)
        assert sol.feasible
        assert sol.objective >= sol.baseline_objective - 1e-9


def test_exact_backend_handles_max_publishers_slack():
    p = synthetic_problem(n=10, seed=0, max_publishers=3)
    bqm = Coverage().build_bqm(p)
    assert bqm.num_variables > 10  # slack bits present
    sol = solve(Coverage(), p, backend="exact", fallback=False)
    assert len(sol.decision) <= 3
    assert all(isinstance(v, str) for v in sol.decision)
    assert dimod.BINARY == bqm.vartype


# --- benchmark -----------------------------------------------------------------


def test_bench_coverage_rows_and_summary(tmp_path):
    log = RunLog(tmp_path / "runs.jsonl")
    rows = bench_coverage([6, 25], 1, ["exact", "descent"], log, min_frequency=2)
    methods = {(r["n"], r["method"]) for r in rows}
    assert (6, "exact") in methods
    assert (25, "exact") not in methods  # 25 variables: too many for brute force
    for ref in ("naive", "greedy", "greedy+ls"):
        assert (25, ref) in methods
    assert all(row["bench"] == "coverage" for row in log.read())
    assert "| vs naive | vs greedy+ls |" in summarize(rows)
