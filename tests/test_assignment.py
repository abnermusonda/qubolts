import itertools
import json

import dimod
import pytest

from qubolts import RunLog, solve
from qubolts.ads.assignment import (
    Assignment,
    AssignmentProblem,
    Audience,
    Creative,
    synthetic_problem,
)
from qubolts.bench import bench_assignment, summarize


def brute_force(resolver, problem):
    pairs = sorted(problem.response)
    best = (float("-inf"), frozenset())
    for bits in itertools.product((0, 1), repeat=len(pairs)):
        d = frozenset(p for p, b in zip(pairs, bits, strict=True) if b)
        if resolver.is_feasible(problem, d):
            obj = resolver.objective(problem, d)
            if obj > best[0]:
                best = (obj, d)
    return best


def small(seed, **kw):
    """3 creatives x 4 audiences, one creative each, caps of 2: 18 QUBO variables."""
    kw.setdefault("min_creatives", 1)
    kw.setdefault("max_creatives", 1)
    return synthetic_problem(3, 4, seed, exclusion_rate=0.0, **kw)


def two_by_two(**kw):
    d = dict(
        creatives=[
            Creative("c1", max_uses=1, fatigue=0.0),
            Creative("c2", max_uses=1, fatigue=0.0),
        ],
        audiences=[Audience("a", 1, 1), Audience("b", 1, 1)],
        response={("c1", "a"): 1.0, ("c1", "b"): 5.0, ("c2", "a"): 4.0, ("c2", "b"): 1.0},
    )
    d.update(kw)
    return AssignmentProblem(**d)


# --- model ---------------------------------------------------------------------


def test_round_trips_through_json():
    p = synthetic_problem(5, 8, 2)
    again = AssignmentProblem.from_dict(json.loads(json.dumps(p.to_dict())))
    assert again.to_dict() == p.to_dict()


def test_exclusions_remove_pairs():
    p = two_by_two(exclusions={("c1", "b")})
    assert not p.eligible("c1", "b") and p.eligible("c1", "a")


@pytest.mark.parametrize(
    "change",
    [
        {"response": {("ghost", "a"): 1.0, ("c1", "a"): 1.0, ("c2", "b"): 1.0}},
        {"response": {("c1", "nowhere"): 1.0, ("c1", "a"): 1.0, ("c2", "b"): 1.0}},
        {"response": {("c1", "a"): -1.0, ("c2", "b"): 1.0}},
        {"response": {("c1", "a"): float("nan"), ("c2", "b"): 1.0}},
        {"overlap": {("a", "b"): 1.5}},
        {"overlap": {("a", "zzz"): 0.5}},
        {"exclusions": {("c1", "zzz")}},
        # audience b would have no eligible creative left
        {"exclusions": {("c1", "b"), ("c2", "b")}},
        {"creatives": [Creative("c1"), Creative("c1")]},
        {"audiences": [Audience("a"), Audience("a")]},
    ],
)
def test_rejects_bad_problems(change):
    with pytest.raises((ValueError, TypeError)):
        two_by_two(**change)


@pytest.mark.parametrize(
    "make",
    [
        lambda: Creative("slack_c"),
        lambda: Creative("c", max_uses=-1),
        lambda: Creative("c", max_uses=1.5),
        lambda: Creative("c", fatigue=1.5),
        lambda: Audience("a", 2, 1),
        lambda: Audience("a", -1, 1),
        lambda: Audience(""),
    ],
)
def test_rejects_bad_parts(make):
    with pytest.raises((ValueError, TypeError)):
        make()


# --- flow reference ------------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("bounds", [(1, 1), (0, 2), (1, 2)])
def test_flow_is_optimal_without_fatigue(seed, bounds):
    r = Assignment()
    lo, hi = bounds
    p = synthetic_problem(3, 4, seed, min_creatives=lo, max_creatives=hi, fatigue=(0, 0))
    opt, _ = brute_force(r, p)
    flow = r.flow_reference(p)
    assert r.is_feasible(p, flow)
    assert r.objective(p, flow) == pytest.approx(opt)


def test_flow_meets_minimums_before_value():
    # the cheapest way to cover both audiences uses c2 in a even though c1 is
    # worth more there, because c1 is needed in b and can run only once
    p = two_by_two(response={("c1", "a"): 9.0, ("c1", "b"): 1.0, ("c2", "a"): 1.0})
    assert Assignment().flow_reference(p) == {("c1", "b"), ("c2", "a")}


def test_flow_raises_when_minimums_are_impossible():
    p = two_by_two(creatives=[Creative("c1", max_uses=1), Creative("c2", max_uses=0)])
    with pytest.raises(ValueError, match="no feasible assignment"):
        Assignment().flow_reference(p)


# --- encoding ------------------------------------------------------------------


def test_bqm_energy_matches_objective_without_constraints():
    # rotation 0..all and no caps: no penalty terms, so energy = -objective / scale
    p = synthetic_problem(3, 4, 1, min_creatives=0, max_creatives=3, usage_slack=100)
    r = Assignment()
    bqm = r.build_bqm(p)
    assert all(isinstance(v, tuple) for v in bqm.variables)
    scale = max(p.response.values())
    pairs = sorted(p.response)
    for bits in itertools.islice(itertools.product((0, 1), repeat=len(pairs)), 0, None, 97):
        d = frozenset(q for q, b in zip(pairs, bits, strict=True) if b)
        sample = {v: int(v in d) for v in bqm.variables}
        assert bqm.energy(sample) * scale == pytest.approx(-r.objective(p, d), rel=1e-9)


@pytest.mark.parametrize("seed", range(3))
def test_ground_state_is_feasible(seed):
    p = small(seed)
    r = Assignment()
    bqm = r.build_bqm(p)
    assert bqm.num_variables <= 18
    ground = dimod.ExactSolver().sample(bqm).first.sample
    assert r.is_feasible(p, r.decode(p, ground))


def test_decode_ignores_slack_unknown_and_ineligible_pairs():
    p = two_by_two(exclusions={("c1", "a")})
    sample = {("c1", "a"): 1, ("c1", "b"): 1, "slack_use_c1_0": 1, ("ghost", "a"): 1}
    assert Assignment().decode(p, sample) == {("c1", "b")}


# --- feasibility, repair, local search -----------------------------------------


def test_is_feasible_checks_every_constraint():
    r = Assignment()
    p = two_by_two()
    assert r.is_feasible(p, {("c1", "b"), ("c2", "a")})
    assert not r.is_feasible(p, {("c1", "b")})  # a below its minimum
    assert not r.is_feasible(p, {("c1", "a"), ("c1", "b")})  # c1 over its cap
    assert not r.is_feasible(p, {("c1", "a"), ("c2", "a"), ("c1", "b")})  # a over max
    assert not r.is_feasible(two_by_two(exclusions={("c1", "a")}), {("c1", "a"), ("c2", "b")})


def test_exchange_move_when_nothing_else_is_feasible():
    # bounds 1..1 and caps of 1 forbid every add, drop, replace and relocate;
    # only swapping the two creatives between the audiences improves
    r = Assignment()
    p = two_by_two()
    start = frozenset({("c1", "a"), ("c2", "b")})
    assert r.local_search(p, start) == {("c1", "b"), ("c2", "a")}


@pytest.mark.parametrize("seed", range(4))
def test_repair_makes_any_sample_feasible(seed):
    r = Assignment()
    p = synthetic_problem(8, 12, seed, usage_slack=1.0)
    everything = frozenset(p.response)
    for start in (everything, frozenset()):
        fixed = r.repair(p, start)
        assert r.is_feasible(p, fixed)
        assert r.local_search(p, fixed) == fixed  # a local optimum


@pytest.mark.parametrize("seed", range(3))
def test_local_search_never_worsens(seed):
    r = Assignment()
    p = synthetic_problem(10, 20, seed)
    start = r.flow_reference(p)
    out = r.local_search(p, start)
    assert r.is_feasible(p, out)
    assert r.objective(p, out) >= r.objective(p, start) - 1e-9


# --- optimality ----------------------------------------------------------------


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("backend", ["exact", "sa", "tabu"])
def test_near_optimal_on_small_problems(seed, backend):
    r = Assignment()
    p = small(seed)
    opt, _ = brute_force(r, p)
    sol = solve(r, p, backend=backend, fallback=False)
    assert sol.feasible
    assert sol.objective >= opt * 0.99


def test_fatigue_aware_solve_beats_fatigue_blind_flow():
    r = Assignment()
    p = synthetic_problem(12, 20, 1)
    sol = solve(r, p, backend="sa", seed=0)
    assert sol.objective > r.objective(p, r.flow_reference(p)) * 1.05


def test_never_worse_than_baseline_with_fallback():
    r = Assignment()
    for seed in range(3):
        p = synthetic_problem(10, 15, seed)
        sol = solve(r, p, backend="descent", num_reads=3)
        assert sol.feasible
        assert sol.objective >= sol.baseline_objective - 1e-9


def test_plan_lists_every_audience():
    r = Assignment()
    p = small(0)
    plan = r.plan(p, r.baseline(p))
    assert list(plan) == [a.id for a in p.audiences]
    assert all(len(v) == 1 for v in plan.values())


# --- benchmark -----------------------------------------------------------------


def test_bench_assignment_rows_and_summary(tmp_path):
    log = RunLog(tmp_path / "runs.jsonl")
    rows = bench_assignment([3, 12], 1, ["exact", "descent"], log, creatives=4, max_creatives=1)
    methods = {(r["n"], r["method"]) for r in rows}
    assert (3, "exact") in methods
    assert (12, "exact") not in methods  # too many variables for brute force
    for ref in ("greedy", "greedy+ls", "flow", "flow+ls", "classical_best"):
        assert (12, ref) in methods
    assert all(row["bench"] == "assignment" for row in log.read())
    assert "| vs flow | vs classical_best |" in summarize(rows, refs=("flow", "classical_best"))
