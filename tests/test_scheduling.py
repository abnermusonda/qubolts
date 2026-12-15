import itertools
import json

import dimod
import numpy as np
import pytest

from qubolts import RunLog, solve
from qubolts.mktg.scheduling import (
    Dependency,
    Job,
    Platform,
    Scheduling,
    SchedulingProblem,
    synthetic_problem,
)
from qubolts.mktg.scheduling.resolver import SKIP


def options(problem, jid):
    opts = list(problem.starts(jid))
    if problem.job(jid).optional:
        opts.append(None)
    return opts


def brute_force(resolver, problem):
    ids = [j.id for j in problem.jobs]
    best = (float("-inf"), {})
    for combo in itertools.product(*(options(problem, j) for j in ids)):
        d = {j: s for j, s in zip(ids, combo, strict=True) if s is not None}
        if resolver.is_feasible(problem, d):
            obj = resolver.objective(problem, d)
            if obj > best[0] + 1e-12:
                best = (obj, d)
    return best


def tiny(**kw):
    """Three jobs on one platform of capacity 1, horizon 4: 14 QUBO variables."""
    d = dict(
        horizon=4,
        platforms=[Platform("api", 1)],
        jobs=[
            Job("a", "api", due=1, lateness_weight=3.0),
            Job("b", "api", due=2, lateness_weight=1.0),
            Job("c", "api", due=1, lateness_weight=2.0, skip_cost=1.5),
        ],
    )
    d.update(kw)
    return SchedulingProblem(**d)


# --- model ---------------------------------------------------------------------


def test_round_trips_through_json():
    p = synthetic_problem(12, 3)
    again = SchedulingProblem.from_dict(json.loads(json.dumps(p.to_dict())))
    assert again.to_dict() == p.to_dict()


def test_job_cost_adds_lateness_and_preference():
    p = SchedulingProblem(
        6,
        [Platform("api", 1)],
        [Job("a", "api", duration=2, due=3, lateness_weight=2.0, start_cost=(0, 0, 0, 0, 5, 0))],
    )
    assert p.job_cost("a", 1) == 0.0  # ends at 3
    assert p.job_cost("a", 3) == 2.0 * 2  # ends at 5: 2 slots late
    assert p.job_cost("a", 4) == 5 + 2.0 * 3
    assert p.job_cost("a", None) == float("inf")  # mandatory


@pytest.mark.parametrize(
    "change",
    [
        {"jobs": [Job("a", "nowhere")]},
        {"platforms": [Platform("api", (1, 1))]},  # wrong number of slots
        {"jobs": [Job("a", "api", start_cost=(0, 0))]},
        {"jobs": [Job("a", "api", release=3, duration=2)]},  # past the horizon
        {"jobs": [Job("a", "api"), Job("a", "api")]},
        {"dependencies": [Dependency("a", "zzz")]},
        {"dependencies": [Dependency("a", "a")]},
        {"dependencies": [Dependency("a", "b"), Dependency("b", "a")]},
        {"dependencies": [Dependency("c", "a")]},  # mandatory after optional
        {"segment_gaps": {"s": 0}},
        {"horizon": 0},
    ],
)
def test_rejects_bad_problems(change):
    with pytest.raises((ValueError, TypeError)):
        tiny(**change)


@pytest.mark.parametrize(
    "make",
    [
        lambda: Job("slack_x", "api"),
        lambda: Job("a", "api", load=0),
        lambda: Job("a", "api", duration=0),
        lambda: Job("a", "api", release=-1),
        lambda: Job("a", "api", lateness_weight=-1),
        lambda: Job("a", "api", skip_cost=float("nan")),
        lambda: Job("a", "api", segments="seg"),
        lambda: Platform("api", -1),
        lambda: Platform("api", 1.5),
        lambda: Dependency("a", "b", lag=-1),
    ],
)
def test_rejects_bad_parts(make):
    with pytest.raises((ValueError, TypeError)):
        make()


# --- encoding ------------------------------------------------------------------


def test_energy_matches_cost_for_every_feasible_schedule():
    p = tiny(platforms=[Platform("api", 3)], dependencies=[Dependency("a", "b")])
    r = Scheduling()
    bqm = r.build_bqm(p)
    A = p._arrays
    scale = max(
        [abs(c) for c in A.cost[np.isfinite(A.cost)]] + [abs(c) for c in A.skip if np.isfinite(c)]
    )
    ids = [j.id for j in p.jobs]
    checked = 0
    for combo in itertools.product(*(options(p, j) for j in ids)):
        d = {j: s for j, s in zip(ids, combo, strict=True) if s is not None}
        if not r.is_feasible(p, d):
            continue
        sample = {v: 0 for v in bqm.variables}
        for j in ids:
            sample[(j, d.get(j, SKIP))] = 1
        assert bqm.energy(sample) * scale == pytest.approx(-r.objective(p, d), abs=1e-9)
        checked += 1
    assert checked > 10


def test_ground_state_is_the_optimum():
    p = tiny()
    r = Scheduling()
    bqm = r.build_bqm(p)
    assert bqm.num_variables <= 18
    ground = dimod.ExactSolver().sample(bqm).first.sample
    opt, _ = brute_force(r, p)
    d = r.decode(p, ground)
    assert r.is_feasible(p, d)
    assert r.objective(p, d) == pytest.approx(opt)


def test_decode_picks_cheapest_and_handles_missing():
    p = tiny()
    sample = {("a", 0): 1, ("a", 3): 1, ("c", SKIP): 1, "slack_cap_0_0_0": 1, ("zzz", 0): 1}
    # a: cheapest of its two starts; b: none chosen but mandatory -> cheapest
    # start; c: skipped
    assert Scheduling().decode(p, sample) == {"a": 0, "b": 0}


# --- feasibility ---------------------------------------------------------------


def test_is_feasible_checks_every_constraint():
    r = Scheduling()
    p = tiny()
    assert r.is_feasible(p, {"a": 0, "b": 1, "c": 2})
    assert r.is_feasible(p, {"a": 0, "b": 1})  # c is optional
    assert not r.is_feasible(p, {"a": 0, "c": 1})  # b is mandatory
    assert not r.is_feasible(p, {"a": 0, "b": 0})  # capacity 1
    assert not r.is_feasible(p, {"a": 4, "b": 1})  # past the horizon
    deps = tiny(platforms=[Platform("api", 3)], dependencies=[Dependency("a", "b", lag=1)])
    assert not r.is_feasible(deps, {"a": 1, "b": 2})  # needs a 1-slot lag
    assert r.is_feasible(deps, {"a": 1, "b": 3})
    gaps = tiny(
        platforms=[Platform("api", 3)],
        jobs=[Job("a", "api", segments=("s",)), Job("b", "api", segments=("s",))],
        segment_gaps={"s": 2},
    )
    assert not r.is_feasible(gaps, {"a": 0, "b": 1})
    assert r.is_feasible(gaps, {"a": 0, "b": 2})


def test_skipped_predecessor_forces_skipped_successor():
    r = Scheduling()
    p = SchedulingProblem(
        4,
        [Platform("api", 2)],
        [Job("refresh", "api", skip_cost=1.0), Job("sync", "api", skip_cost=1.0)],
        [Dependency("refresh", "sync")],
    )
    assert not r.is_feasible(p, {"sync": 2})
    assert r.is_feasible(p, {})
    assert r.is_feasible(p, {"refresh": 0, "sync": 1})


def test_timetable_respects_capacity():
    r = Scheduling()
    p = synthetic_problem(20, 2)
    d = r.baseline(p)
    assert r.is_feasible(p, d)
    for pl in p.platforms:
        assert (r.timetable(p, d)[pl.id] <= p.capacity(pl.id)).all()


# --- baseline, repair, local search --------------------------------------------


def test_ejection_move_unblocks_a_late_job():
    # job_003 is late because job_001 holds the slot its contact gap needs; a
    # zero-gain move of job_001 frees it, which only the ejection move finds
    r = Scheduling()
    p = synthetic_problem(6, 1, utilization=0.4)
    edd = r.baseline(p)
    assert r.objective(p, edd) == pytest.approx(-7.24, abs=0.01)
    assert r.objective(p, r.local_search(p, edd)) == pytest.approx(-3.0, abs=0.01)


def test_min_conflicts_rescues_list_scheduling():
    # both list-scheduling passes leave conflicts here; min-conflicts finds a
    # feasible schedule
    r = Scheduling()
    p = synthetic_problem(20, 1, utilization=0.7)
    A = p._arrays
    empty = np.full(len(A.ids), -2)
    for mode in ("cheapest", "earliest"):
        assert r._violating_jobs(A, r._insert(p, A, empty, range(len(A.ids)), mode))
    assert r.is_feasible(p, r.baseline(p))


def test_min_conflicts_moves_the_free_side_of_a_spacing_clash():
    # x can only start at 3; y sits at 2, too close. Blaming only the later
    # job (x) used to leave min-conflicts stuck: y has to move.
    p = SchedulingProblem(
        horizon=6,
        platforms=[Platform("ads", 5)],
        jobs=[
            Job("x", "ads", duration=3, release=3, segments=("s",)),
            Job("y", "ads", release=0, segments=("s",)),
        ],
        segment_gaps={"s": 3},
    )
    r = Scheduling()
    A = p._arrays
    st = r._min_conflicts(A, np.array([3, 2]))
    assert r._to_decision(A, st) == {"x": 3, "y": 0}


@pytest.mark.parametrize("horizon", [8, 12, 24])
@pytest.mark.parametrize("utilization", [0.4, 0.9])
def test_synthetic_problems_are_feasible_and_the_fallback_finds_it(horizon, utilization):
    # the generator plants a feasible schedule, so an infeasible fallback is
    # a resolver weakness, not a bad instance
    r = Scheduling()
    for n in (6, 20, 40):
        for seed in range(3):
            p = synthetic_problem(n, seed, horizon=horizon, utilization=utilization)
            assert r.is_feasible(p, r.baseline(p)), (n, seed)


@pytest.mark.parametrize("seed", range(3))
def test_repair_makes_a_pileup_feasible(seed):
    r = Scheduling()
    p = synthetic_problem(15, seed)
    pileup = {j.id: j.release for j in p.jobs}  # everything at its release
    fixed = r.repair(p, pileup)
    assert r.is_feasible(p, fixed)
    assert r.local_search(p, fixed) == fixed


@pytest.mark.parametrize("seed", range(3))
def test_local_search_never_worsens(seed):
    r = Scheduling()
    p = synthetic_problem(20, seed)
    start = r.baseline(p)
    out = r.local_search(p, start)
    assert r.is_feasible(p, out)
    assert r.objective(p, out) >= r.objective(p, start) - 1e-9


# --- optimality ----------------------------------------------------------------


@pytest.mark.parametrize("backend", ["exact", "sa", "tabu"])
def test_optimal_on_tiny(backend):
    r = Scheduling()
    p = tiny()
    opt, _ = brute_force(r, p)
    sol = solve(r, p, backend=backend, fallback=False)
    assert sol.objective == pytest.approx(opt)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("backend", ["sa", "tabu"])
def test_near_optimal_on_small_problems(seed, backend):
    r = Scheduling()
    p = synthetic_problem(4, seed, horizon=8, ad_platforms=1, peak=(2, 5))
    opt, _ = brute_force(r, p)
    sol = solve(r, p, backend=backend, fallback=False)
    assert sol.feasible
    assert sol.objective >= opt - 1e-9


def test_qubo_pipeline_beats_list_scheduling_plus_local_search():
    r = Scheduling()
    p = synthetic_problem(20, 2)
    edd_ls = r.objective(p, r.local_search(p, r.baseline(p)))
    sol = solve(r, p, backend="sa", fallback=False, seed=0)
    assert sol.objective > edd_ls + 1.0


def test_never_worse_than_baseline_with_fallback():
    r = Scheduling()
    for seed in range(3):
        p = synthetic_problem(15, seed)
        sol = solve(r, p, backend="descent", num_reads=3)
        assert sol.feasible
        assert sol.objective >= sol.baseline_objective - 1e-9


# --- benchmark -----------------------------------------------------------------


def test_bench_scheduling_rows_and_summary(tmp_path):
    from qubolts.bench import bench_scheduling, summarize

    log = RunLog(tmp_path / "runs.jsonl")
    rows = bench_scheduling([6, 12], 1, ["descent"], log)
    methods = {(r["n"], r["method"]) for r in rows}
    for ref in ("edd", "edd+ls"):
        assert (12, ref) in methods
    assert all(row["bench"] == "scheduling" for row in log.read())
    assert "| vs edd | vs edd+ls |" in summarize(rows, refs=("edd", "edd+ls"))
