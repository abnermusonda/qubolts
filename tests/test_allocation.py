import itertools
import json

import dimod
import pytest

from qubolts import solve
from qubolts.ads.allocation import (
    Allocation,
    AllocationProblem,
    LineItem,
    ladder_from_curve,
    synthetic_problem,
)
from qubolts.bench import bench_allocation, summarize


def brute_force(resolver, problem):
    """Optimal feasible decision by enumerating every level (or none) per item."""
    choices = [[None, *range(li.levels)] for li in problem.line_items]
    ids = [li.id for li in problem.line_items]
    best = (float("-inf"), {})
    for combo in itertools.product(*choices):
        d = {i: k for i, k in zip(ids, combo, strict=True) if k is not None}
        if resolver.is_feasible(problem, d):
            obj = resolver.objective(problem, d)
            if obj > best[0]:
                best = (obj, d)
    return best


def small(seed, **kw):
    return synthetic_problem(n=4, seed=seed, levels=3, **kw)


def item(iid="a", spends=(1.0, 2.0), responses=(3.0, 4.0), channel=None):
    return {"id": iid, "spends": spends, "responses": responses, "channel": channel}


# --- model ---------------------------------------------------------------------


def test_round_trips_through_json():
    p = synthetic_problem(n=12, seed=3, channel_caps=True)
    again = AllocationProblem.from_dict(json.loads(json.dumps(p.to_dict())))
    assert again.to_dict() == p.to_dict()


@pytest.mark.parametrize(
    "bad",
    [
        item(spends=(2.0, 1.0)),  # not increasing
        item(spends=(1.0, 1.0)),  # not strictly increasing
        item(spends=(), responses=()),
        item(spends=(1.0,), responses=(3.0, 4.0)),
        item(spends=(0.0, 1.0)),
        item(spends=(1.0, float("nan"))),
        item(responses=(-1.0, 4.0)),
        item(responses=(3.0, "4")),
        item(spends="12"),
        item(iid="slack_x"),
        item(iid=""),
        item(channel="slack_c"),
    ],
)
def test_rejects_bad_line_items(bad):
    with pytest.raises((ValueError, TypeError)):
        AllocationProblem.from_dict({"line_items": [bad], "budget": 10})


@pytest.mark.parametrize(
    "extra",
    [
        {"budget": float("nan")},
        {"budget": 0},
        {"budget": "10"},
        {"overlap": [{"a": "a", "b": "b", "share": 1.5}]},
        {"overlap": [{"a": "a", "b": "b", "share": -0.1}]},
        {"overlap": [{"a": "a", "b": "ghost", "share": 0.1}]},
        {"channel_caps": {"c": -1}},
        {"channel_caps": {"c": float("inf")}},
    ],
)
def test_rejects_bad_problem_fields(extra):
    d = {"line_items": [item("a"), item("b")], "budget": 10, **extra}
    with pytest.raises((ValueError, TypeError)):
        AllocationProblem.from_dict(d)


def test_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="unique"):
        AllocationProblem.from_dict({"line_items": [item("a"), item("a")], "budget": 10})


def test_ladder_from_curve():
    spends, responses = ladder_from_curve(100.0, 4, lambda s: 2 * s)
    assert spends == (25.0, 50.0, 75.0, 100.0)
    assert responses == (50.0, 100.0, 150.0, 200.0)
    with pytest.raises(ValueError):
        ladder_from_curve(0.0, 4, lambda s: s)


# --- encoding ------------------------------------------------------------------


def test_bqm_energy_matches_objective_when_budget_cannot_bind():
    # With an unbinding budget only objective and one-hot terms remain, so for any
    # one-level-per-item sample the energy is exactly -objective / scale.
    p = synthetic_problem(n=6, seed=2, levels=3)
    p = AllocationProblem(p.line_items, budget=1e12, overlap=p.overlap)
    r = Allocation()
    bqm = r.build_bqm(p)
    scale = max(x for li in p.line_items for x in li.responses)
    for combo in itertools.islice(itertools.product(range(4), repeat=6), 0, None, 37):
        d = {li.id: k - 1 for li, k in zip(p.line_items, combo, strict=True) if k}
        sample = {v: 0 for v in bqm.variables}
        sample.update({(iid, k): 1 for iid, k in d.items()})
        assert bqm.energy(sample) * scale == pytest.approx(-r.objective(p, d), rel=1e-9)


def test_ground_state_never_picks_two_levels_of_one_item():
    p = synthetic_problem(n=4, seed=1, levels=4)
    p = AllocationProblem(p.line_items, budget=1e12, overlap=p.overlap)
    bqm = Allocation().build_bqm(p)
    ground = dimod.ExactSolver().sample(bqm).first.sample
    for li in p.line_items:
        assert sum(ground[(li.id, k)] for k in range(li.levels)) <= 1


def test_decode_ignores_slack_and_keeps_best_of_multiple_levels():
    p = AllocationProblem([LineItem("a", (1, 2, 3), (5, 9, 7))], budget=10)
    sample = {("a", 0): 1, ("a", 1): 1, ("a", 2): 1, "slack_budget_0": 1, ("ghost", 0): 1}
    assert Allocation().decode(p, sample) == {"a": 1}


def test_one_hot_strength_must_exceed_one():
    with pytest.raises(ValueError):
        Allocation(one_hot_strength=1.0)


# --- feasibility and repair ----------------------------------------------------


def test_is_feasible_rejects_malformed_decisions():
    p = AllocationProblem([LineItem("a", (1, 2), (3, 4))], budget=10)
    r = Allocation()
    assert r.is_feasible(p, {"a": 1})
    for bad in ({"a": 2}, {"a": -1}, {"a": True}, {"a": 1.0}, {"ghost": 0}):
        assert not r.is_feasible(p, bad)


@pytest.mark.parametrize("seed", range(5))
def test_repair_makes_everything_feasible(seed):
    r = Allocation()
    p = synthetic_problem(n=15, seed=seed, channel_caps=True, cap_share=0.3)
    everything_max = {li.id: li.levels - 1 for li in p.line_items}
    assert not r.is_feasible(p, everything_max)
    fixed = r.repair(p, everything_max)
    assert r.is_feasible(p, fixed)
    # repair ends at a local optimum: no single or pair move improves it. It is
    # not guaranteed to beat the greedy baseline from a bad start; solve() keeps
    # the better of the two.
    assert r.local_search(p, fixed) == fixed


def test_zero_channel_cap_funds_nothing_in_that_channel():
    r = Allocation()
    p = synthetic_problem(n=12, seed=0, channel_caps=True)
    caps = dict(p.channel_caps)
    shut = sorted(caps)[0]
    caps[shut] = 0.0
    p = AllocationProblem(p.line_items, p.budget, p.overlap, caps)
    sol = solve(r, p, backend="sa", seed=1)
    assert sol.feasible
    assert not any(p.item(i).channel == shut for i in sol.decision)


@pytest.mark.parametrize("seed", range(3))
def test_local_search_never_worsens(seed):
    r = Allocation()
    p = synthetic_problem(n=20, seed=seed, channel_caps=True)
    for start in (r.baseline(p), r.dp_reference(p), {}):
        assert r.objective(p, r.local_search(p, start)) >= r.objective(p, start) - 1e-9
        assert r.is_feasible(p, r.local_search(p, start))


# --- optimality ----------------------------------------------------------------


@pytest.mark.parametrize("caps", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("backend", ["exact", "sa", "tabu"])
def test_near_optimal_on_small_problems(seed, backend, caps):
    r = Allocation()
    p = small(seed, channel_caps=caps, cap_share=0.4)
    opt, _ = brute_force(r, p)
    sol = solve(r, p, backend=backend, fallback=False)
    assert sol.feasible
    assert sol.objective >= opt * 0.99


@pytest.mark.parametrize("seed", range(4))
def test_dp_reference_is_optimal_without_cannibalization(seed):
    r = Allocation()
    p = small(seed, cannibalization=0.0)
    opt, _ = brute_force(r, p)
    # spends are rounded up to budget/1000 units, so allow that sliver
    assert r.objective(p, r.dp_reference(p)) >= opt * 0.995


def test_cannibalization_aware_solve_beats_cannibalization_blind_dp():
    r = Allocation()
    p = synthetic_problem(n=30, seed=1)
    sol = solve(r, p, backend="sa", seed=3)
    assert sol.objective > r.objective(p, r.dp_reference(p)) * 1.02


def test_never_worse_than_baseline_with_fallback():
    r = Allocation()
    for seed in range(3):
        p = synthetic_problem(n=25, seed=seed)
        sol = solve(r, p, backend="descent", num_reads=3)
        assert sol.feasible
        assert sol.objective >= sol.baseline_objective - 1e-9


def test_spend_plan_lists_every_item():
    r = Allocation()
    p = small(0)
    d = r.baseline(p)
    plan = r.spend_plan(p, d)
    assert list(plan) == [li.id for li in p.line_items]
    assert sum(plan.values()) == pytest.approx(r.spend(p, d))


# --- benchmark -----------------------------------------------------------------


def test_bench_allocation_rows_and_summary(tmp_path):
    from qubolts import RunLog

    log = RunLog(tmp_path / "runs.jsonl")
    rows = bench_allocation([2, 4], 1, ["exact", "descent"], log, levels=3, channel_caps=True)
    methods = {(r["n"], r["method"]) for r in rows}
    assert (2, "exact") in methods  # 6 variables
    assert (4, "exact") in methods  # 12 variables
    for ref in ("greedy", "greedy+ls", "dp", "dp+ls", "classical_best"):
        assert (4, ref) in methods
    best = {r["n"]: r["objective"] for r in rows if r["method"] == "classical_best"}
    gls = {r["n"]: r["objective"] for r in rows if r["method"] == "greedy+ls"}
    assert all(best[n] >= gls[n] for n in best)
    assert all(row["bench"] == "allocation" for row in log.read())
    table = summarize(rows, refs=("dp", "classical_best"))
    assert "| vs dp | vs classical_best |" in table


def test_bench_skips_exact_when_too_many_variables():
    rows = bench_allocation([4], 1, ["exact"], levels=8)  # 32 variables
    assert not any(r["method"] == "exact" for r in rows)
