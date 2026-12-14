import json
import math

import dimod
import numpy as np
import pytest

from qubolts import RunLog, solve
from qubolts.ads.identity import (
    Identity,
    IdentityProblem,
    canonical,
    log_odds,
    pairwise_scores,
    synthetic_problem,
)
from qubolts.bench import bench_identity, summarize_metric


def partitions(n):
    """Every clustering of n nodes as canonical labels (restricted growth strings)."""

    def grow(prefix, top):
        if len(prefix) == n:
            yield tuple(prefix)
            return
        for k in range(top + 2):
            yield from grow([*prefix, k], max(top, k))

    yield from grow([0], 0) if n else iter([()])


def brute_force(resolver, problem):
    best = (float("-inf"), ())
    for d in partitions(len(problem.nodes)):
        if resolver.is_feasible(problem, d):
            obj = resolver.objective(problem, d)
            if obj > best[0] + 1e-12:
                best = (obj, d)
    return best


def chain(**kw):
    """a-b and b-c are strong matches but a and c are clearly different people."""
    d = dict(
        nodes=["a", "b", "c"],
        edges={("a", "b"): 3.0, ("b", "c"): 2.0, ("a", "c"): -6.0},
        missing_weight=0.0,
    )
    d.update(kw)
    return IdentityProblem(**d)


# --- model ---------------------------------------------------------------------


def test_log_odds():
    assert log_odds(0.5) == pytest.approx(0.0)
    assert log_odds(0.9) == pytest.approx(math.log(9))
    assert log_odds(0.1) == pytest.approx(-math.log(9))
    assert log_odds(0.5, prior=0.1) == pytest.approx(math.log(9))
    assert math.isfinite(log_odds(1.0)) and math.isfinite(log_odds(0.0))
    with pytest.raises(ValueError):
        log_odds(1.5)


def test_round_trips_through_json():
    p = synthetic_problem(12, 3, max_cluster_size=4)
    again = IdentityProblem.from_dict(json.loads(json.dumps(p.to_dict())))
    assert again.to_dict() == p.to_dict()


@pytest.mark.parametrize(
    "change",
    [
        {"nodes": ["a", "a", "c"]},
        {"nodes": ["a", "", "c"]},
        {"edges": {("a", "zzz"): 1.0}},
        {"edges": {("a", "a"): 1.0}},
        {"edges": {("a", "b"): float("nan")}},
        {"edges": {("a", "b"): "1"}},
        {"edges": {("a", "b"): 1.0, ("b", "a"): 2.0}},
        {"cannot_link": {("a", "zzz")}},
        {"cannot_link": {("a", "a")}},
        {"max_cluster_size": 0},
        {"missing_weight": 0.5},
    ],
)
def test_rejects_bad_problems(change):
    with pytest.raises((ValueError, TypeError)):
        chain(**change)


def test_explicit_zero_edge_overrides_missing_weight():
    p = IdentityProblem(["a", "b", "c"], {("a", "b"): 0.0}, missing_weight=-1.0)
    W = p._arrays.W
    assert W[0, 1] == 0.0 and W[0, 2] == -1.0


def test_clusters_round_trip_and_canonical_labels():
    p = chain()
    assert p.clusters((0, 0, 1)) == [["a", "b"], ["c"]]
    assert p.decision_from_clusters([["c"], ["b", "a"]]) == (0, 0, 1)
    assert canonical([5, 5, 2, 7, 2]) == (0, 0, 1, 2, 1)
    with pytest.raises(ValueError):
        p.decision_from_clusters([["a"], ["a", "b", "c"]])
    with pytest.raises(ValueError):
        p.decision_from_clusters([["a", "b"]])


def test_pairwise_scores():
    truth = (0, 0, 1, 1)
    assert pairwise_scores(truth, truth)["f1"] == 1.0
    s = pairwise_scores((0, 0, 0, 0), truth)  # 6 predicted pairs, 2 correct
    assert s["precision"] == pytest.approx(2 / 6) and s["recall"] == 1.0
    s = pairwise_scores((0, 1, 2, 3), truth)
    assert s["recall"] == 0.0 and s["f1"] == 0.0


# --- privacy -------------------------------------------------------------------


SECRET_IDS = ["device:4f1c-secret", "email:alice@example.com", "maid:9a7e"]


def secret_problem():
    return IdentityProblem(
        SECRET_IDS,
        {(SECRET_IDS[0], SECRET_IDS[1]): 2.0, (SECRET_IDS[1], SECRET_IDS[2]): 1.5},
        max_cluster_size=2,
        cannot_link={(SECRET_IDS[0], SECRET_IDS[2])},
    )


def test_qubo_contains_no_node_ids():
    bqm = Identity().build_bqm(secret_problem())
    labels = repr(list(bqm.variables))
    for node in SECRET_IDS:
        assert node not in labels
    assert all(
        (isinstance(v, tuple) and all(isinstance(x, int) for x in v)) or isinstance(v, str)
        for v in bqm.variables
    )


def test_run_log_contains_no_node_ids(tmp_path):
    log = RunLog(tmp_path / "runs.jsonl")
    sol = solve(Identity(), secret_problem(), backend="exact", log=log, tags={"job": "t"})
    text = (tmp_path / "runs.jsonl").read_text()
    for node in SECRET_IDS:
        assert node not in text
    assert all(isinstance(x, int) for x in sol.decision)


# --- encoding ------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 4, 9])
def test_symmetry_breaking_variable_count(n):
    p = synthetic_problem(n, 0, login_rate=0.0)
    assert Identity().build_bqm(p).num_variables == n * (n + 1) // 2
    assert Identity(max_clusters=2).build_bqm(p).num_variables == sum(
        min(i + 1, 2) for i in range(n)
    )


def test_energy_matches_objective_for_every_valid_labelling():
    p = synthetic_problem(6, 2)
    r = Identity()
    bqm = r.build_bqm(p)
    scale = float(np.abs(p._arrays.W).max())
    for d in partitions(6):
        if not r.is_feasible(p, d):
            continue
        sample = {v: 0 for v in bqm.variables}
        sample.update({(i, k): 1 for i, k in enumerate(d)})
        assert bqm.energy(sample) * scale == pytest.approx(-r.objective(p, d), abs=1e-9)


@pytest.mark.parametrize("seed", range(4))
def test_ground_state_is_the_optimum(seed):
    p = synthetic_problem(5, seed)
    r = Identity()
    ground = dimod.ExactSolver().sample(r.build_bqm(p)).first.sample
    opt, _ = brute_force(r, p)
    d = r.decode(p, ground)
    assert r.is_feasible(p, d)
    assert r.objective(p, d) == pytest.approx(opt)


def test_decode_handles_missing_and_multiple_labels():
    p = chain()
    # node 0 has no label (becomes a singleton); node 2 has labels 0 and 1 and
    # keeps the one tied to node 1 (label 1) since it is pulled by b-c = 2
    sample = {(1, 1): 1, (2, 0): 1, (2, 1): 1, "slack_size_0_0": 1}
    assert Identity().decode(p, sample) == (0, 1, 1)


# --- baselines, repair, local search -------------------------------------------


def test_components_chain_but_gaec_does_not():
    r = Identity()
    p = chain()
    assert r.components(p) == (0, 0, 0)  # transitive closure lumps a with c
    assert r.objective(p, r.components(p)) == pytest.approx(-1.0)
    assert r.baseline(p) == (0, 0, 1)  # GAEC merges a-b, then stops
    assert r.objective(p, r.baseline(p)) == pytest.approx(3.0)


def test_rules_are_respected_by_every_reference():
    r = Identity()
    p = chain(cannot_link={("a", "b")}, max_cluster_size=2)
    for d in (r.components(p), r.baseline(p), r.local_search(p, r.baseline(p))):
        assert r.is_feasible(p, d)
    assert r.baseline(p) == (0, 1, 1)  # b-c is the best allowed merge


def test_swap_move_when_size_caps_bind():
    r = Identity()
    nodes = ["a", "b", "c", "d"]
    edges = {("a", "b"): 0.1, ("c", "d"): 0.1, ("a", "c"): 5.0, ("b", "d"): 5.0}
    p = IdentityProblem(nodes, edges, max_cluster_size=2, missing_weight=0.0)
    start = p.decision_from_clusters([["a", "b"], ["c", "d"]])
    assert p.clusters(r.local_search(p, start)) == [["a", "c"], ["b", "d"]]


@pytest.mark.parametrize("seed", range(4))
def test_repair_makes_one_big_cluster_feasible(seed):
    r = Identity()
    p = synthetic_problem(15, seed, max_cluster_size=4)
    lump = tuple([0] * 15)
    assert not r.is_feasible(p, lump)
    fixed = r.repair(p, lump)
    assert r.is_feasible(p, fixed)
    assert r.local_search(p, fixed) == fixed


@pytest.mark.parametrize("seed", range(3))
def test_local_search_never_worsens(seed):
    r = Identity()
    p = synthetic_problem(25, seed, max_cluster_size=5)
    for start in (r.components(p), r.baseline(p), tuple(range(25))):
        out = r.local_search(p, start)
        assert r.is_feasible(p, out)
        assert r.objective(p, out) >= r.objective(p, start) - 1e-9


# --- optimality ----------------------------------------------------------------


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("backend", ["exact", "sa", "tabu"])
def test_optimal_on_small_clusters(seed, backend):
    r = Identity()
    p = synthetic_problem(5, seed)
    opt, _ = brute_force(r, p)
    sol = solve(r, p, backend=backend, fallback=False)
    assert sol.feasible
    assert sol.objective == pytest.approx(opt)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("backend", ["sa", "tabu"])
def test_optimal_with_rules_on_small_clusters(seed, backend):
    r = Identity()
    p = synthetic_problem(7, seed, max_cluster_size=3, login_rate=0.8)
    opt, _ = brute_force(r, p)
    sol = solve(r, p, backend=backend, fallback=False)
    assert sol.feasible
    assert sol.objective >= opt - 1e-9


def test_never_worse_than_baseline_with_fallback():
    r = Identity()
    for seed in range(3):
        p = synthetic_problem(20, seed, max_cluster_size=6)
        sol = solve(r, p, backend="descent", num_reads=3)
        assert sol.feasible
        assert sol.objective >= sol.baseline_objective - 1e-9


def test_recovers_ground_truth_better_than_components():
    r = Identity()
    f_cc, f_us = [], []
    for seed in range(4):
        p, truth = synthetic_problem(20, seed, with_truth=True)
        f_cc.append(pairwise_scores(r.components(p), truth)["f1"])
        f_us.append(pairwise_scores(solve(r, p, backend="sa", seed=seed).decision, truth)["f1"])
    assert np.mean(f_us) > np.mean(f_cc) + 0.1


# --- benchmark -----------------------------------------------------------------


def test_bench_identity_rows_and_metrics(tmp_path):
    log = RunLog(tmp_path / "runs.jsonl")
    rows = bench_identity([4, 12], 1, ["exact", "descent"], log)
    methods = {(r["n"], r["method"]) for r in rows}
    assert (4, "exact") in methods
    assert (12, "exact") not in methods  # 78 variables
    for ref in ("truth", "components", "gaec", "gaec+ls"):
        assert (12, ref) in methods
    assert all("f1" in r for r in rows if r["objective"] is not None)
    assert next(r for r in rows if r["method"] == "truth")["f1"] == 1.0
    assert all(row["bench"] == "identity" for row in log.read())
    assert "| n | method | mean f1 |" in summarize_metric(rows, "f1")
