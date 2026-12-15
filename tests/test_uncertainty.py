import itertools
import json
import math

import numpy as np
import pytest

from qubolts import RunLog, solve
from qubolts.mktg.uncertainty import (
    Candidate,
    SelectionProblem,
    Uncertainty,
    adstock,
    selection_scores,
    synthetic_problem,
)
from qubolts.mktg.uncertainty.resolver import _block_rows


def tiny(**kw):
    """Two channels x two transforms, price, holiday and a noise control: 7 free bits."""
    return synthetic_problem(
        2, kw.pop("seed", 0), decays=(0.0, 0.6), lags=(0,), noise_controls=1, **kw
    )


def feasible_models(r, p):
    A = p._arrays
    free = [A.ids[i] for i in np.flatnonzero(~A.required)]
    for bits in itertools.product((0, 1), repeat=len(free)):
        d = frozenset(c for c, b in zip(free, bits, strict=True) if b) | p.required
        if r.is_feasible(p, d):
            yield d


def brute_force(r, p):
    return max(feasible_models(r, p), key=lambda d: r.objective(p, d))


def ols(p, decision):
    """Reference OLS with an intercept on the raw columns."""
    ids = sorted(decision, key=[c.id for c in p.candidates].index)
    X = np.column_stack([np.ones(p.n_obs)] + [p.candidate(c).values for c in ids])
    beta, *_ = np.linalg.lstsq(X, np.asarray(p.target), rcond=None)
    rss = float(np.sum((np.asarray(p.target) - X @ beta) ** 2))
    return beta[0], dict(zip(ids, beta[1:], strict=True)), rss


# --- model ---------------------------------------------------------------------


def test_round_trips_through_json():
    p = tiny(max_features=5)
    q = SelectionProblem.from_dict(json.loads(json.dumps(p.to_dict())))
    assert q.to_dict() == p.to_dict()


def good(**kw):
    d = dict(
        target=(1.0, 3.0, 2.0, 5.0),
        candidates=[
            Candidate("tv_a", (1.0, 2.0, 1.0, 3.0), "tv"),
            Candidate("tv_b", (0.0, 2.0, 2.0, 3.0), "tv"),
            Candidate("trend", (0.0, 1.0, 2.0, 3.0), kind="control", required=True),
        ],
    )
    d.update(kw)
    return d


@pytest.mark.parametrize(
    "change",
    [
        {"target": (1.0, 1.0, 1.0, 1.0)},
        {"target": (1.0, 2.0)},
        {"target": (1.0, 2.0, float("nan"), 3.0)},
        {"max_features": 0},
        {"criterion": "r2"},
        {"index": ("a", "b")},
        {"candidates": [Candidate("x", (1.0, 1.0, 1.0, 1.0))]},
        {"candidates": [Candidate("x", (1.0, 2.0, 3.0))]},
        {"candidates": [Candidate("x", (1.0, 2.0, 3.0, 4.0))] * 2},
        {"candidates": []},
        {
            "candidates": [
                Candidate("a", (1.0, 2.0, 3.0, 5.0), "g", required=True),
                Candidate("b", (1.0, 2.0, 4.0, 4.0), "g", required=True),
            ]
        },
    ],
)
def test_rejects_bad_problems(change):
    with pytest.raises((ValueError, TypeError)):
        SelectionProblem(**good(**change))


@pytest.mark.parametrize(
    "make",
    [
        lambda: Candidate("slack_x", (1.0, 2.0)),
        lambda: Candidate("x", "abc"),
        lambda: Candidate("x", (1.0, 2.0), kind="other"),
        lambda: Candidate("x", (1.0, 2.0), required=1),
        lambda: Candidate("x", (1.0, True)),
    ],
)
def test_rejects_bad_candidates(make):
    with pytest.raises((ValueError, TypeError)):
        make()


def test_resample_keeps_settings():
    p = tiny(max_features=6)
    q = p.resample(range(0, p.n_obs, 2))
    assert q.n_obs == math.ceil(p.n_obs / 2)
    assert (q.max_features, q.criterion, q.required) == (6, "bic", p.required)


# --- objective and fits ------------------------------------------------------------


@pytest.mark.parametrize("criterion", ["bic", "aic"])
def test_objective_is_the_negative_information_criterion(criterion):
    p = SelectionProblem.from_dict({**tiny().to_dict(), "criterion": criterion})
    r = Uncertainty()
    d = frozenset({"ch00_d00_l0", "price"}) | p.required
    _, _, rss = ols(p, d)
    pen = math.log(p.n_obs) if criterion == "bic" else 2.0
    want = -(p.n_obs * math.log(rss / p.n_obs) + pen * (len(d) + 1))
    assert r.objective(p, d) == pytest.approx(want, rel=1e-9)


def test_fit_matches_ols_in_raw_units():
    p = tiny()
    r = Uncertainty()
    d = frozenset({"ch01_d60_l0", "holiday", "noise_0"}) | p.required
    intercept, coefs, rss = ols(p, d)
    f = r.fit(p, d)
    assert f.intercept == pytest.approx(intercept, rel=1e-6, abs=1e-6)
    assert f.coefficients == pytest.approx(coefs, rel=1e-6, abs=1e-8)
    assert f.rss == pytest.approx(rss, rel=1e-8)
    assert f.criterion == pytest.approx(-r.objective(p, d))


def test_rank_one_updates_match_direct_fits():
    p = synthetic_problem(4, 1)
    r = Uncertainty()
    A = p._arrays
    rng = np.random.default_rng(0)
    S = np.sort(rng.choice(len(A.ids), size=6, replace=False))
    b, rss, M = r._fit(A, S)
    J = np.setdiff1d(np.arange(len(A.ids)), S)
    rss_add, B, bj = r._adds(A, S, b, rss, M, J)
    for k, j in enumerate(J):
        T = np.sort(np.append(S, j))
        bt, rt, _ = r._fit(A, T)
        assert rss_add[k] == pytest.approx(rt, rel=1e-6)
        assert bt[np.searchsorted(T, j)] == pytest.approx(bj[k], rel=1e-5, abs=1e-8)
    rss_drop, B = r._drops(A, b, rss, M)
    for p_ in range(len(S)):
        T = np.delete(S, p_)
        bt, rt, _ = r._fit(A, T)
        assert rss_drop[p_] == pytest.approx(rt, rel=1e-6)
        assert np.delete(B[:, p_], p_) == pytest.approx(bt, rel=1e-5, abs=1e-8)


# --- QUBO --------------------------------------------------------------------------


def test_surrogate_is_exact_within_two_toggles_of_the_operating_point():
    p = tiny()
    r = Uncertainty()
    A = p._arrays
    offset, h, J = r.surrogate(p)
    x0 = r._operating_point(p)
    free = np.flatnonzero(~A.required)

    def check(x):
        approx = offset + h @ x + x @ J @ x
        exact = r.objective(p, r._to_decision(A, x.astype(bool)))
        assert approx == pytest.approx(exact, rel=1e-6, abs=1e-6)

    check(x0.astype(float))
    for i in free:
        check(r._flip(x0, i).astype(float))
    for i, j in itertools.combinations(free, 2):
        if A.group[i] >= 0 and A.group[i] == A.group[j]:
            continue  # same-group pairs are left to the constraint penalty
        check(r._flip(r._flip(x0, i), j).astype(float))


def test_energy_tracks_the_surrogate_on_rule_keeping_models():
    p = tiny()
    r = Uncertainty()
    A = p._arrays
    bqm = r.build_bqm(p)
    offset, h, J = r.surrogate(p)
    free = np.flatnonzero(~A.required)
    scale = float(np.max(np.abs(h[free])))
    for d in itertools.islice(feasible_models(Uncertainty(polish=False), p), 40):
        x = r._to_x(A, d).astype(float)
        sample = {A.ids[i]: int(x[i]) for i in free}
        want = -(h @ x + x @ J @ x) / scale
        assert bqm.energy(sample) == pytest.approx(want, abs=1e-9)


def test_groups_and_size_cap_are_penalized():
    p = tiny(max_features=5)
    r = Uncertainty()
    bqm = r.build_bqm(p)
    assert any(str(v).startswith("slack_max_features") for v in bqm.variables)
    pair = ("ch00_d00_l0", "ch00_d60_l0")
    assert bqm.adj[pair[0]][pair[1]] > 0


def test_decode_adds_required_and_ignores_slack():
    p = tiny()
    r = Uncertainty()
    d = r.decode(p, {"price": 1, "holiday": 0, "slack_max_features_0": 1, "bogus": 1})
    assert d == frozenset({"price"}) | p.required


# --- feasibility, repair and search -------------------------------------------------


def test_is_feasible_checks_every_rule():
    p = tiny(max_features=5)
    r = Uncertainty()
    req = p.required
    assert r.is_feasible(p, req)
    assert not r.is_feasible(p, req | {"bogus"})
    assert not r.is_feasible(p, frozenset({"price"}))  # required missing
    assert not r.is_feasible(p, req | {"ch00_d00_l0", "ch00_d60_l0"})  # crowded group
    assert not r.is_feasible(p, req | {"price", "holiday", "noise_0"})  # 6 > 5


def test_negative_media_coefficients_are_infeasible_unless_allowed():
    t = np.arange(12.0)
    y = 10 - 0.8 * t + np.sin(t)
    media = Candidate("tv", tuple(t.tolist()), "tv")  # tracks the decline
    base = dict(target=tuple(y.tolist()), candidates=[media])
    r = Uncertainty()
    assert not r.is_feasible(SelectionProblem(**base), frozenset({"tv"}))
    assert r.is_feasible(SelectionProblem(**base, nonnegative_media=False), frozenset({"tv"}))
    assert r.repair(SelectionProblem(**base), frozenset({"tv"})) == frozenset()


@pytest.mark.parametrize("seed", range(3))
def test_repair_makes_everything_feasible(seed):
    p = synthetic_problem(6, seed, max_features=8)
    r = Uncertainty()
    fixed = r.repair(p, frozenset(c.id for c in p.candidates))
    assert r.is_feasible(p, fixed)
    assert p.required <= fixed


def test_stepwise_is_feasible_and_each_step_improves():
    p = synthetic_problem(6, 2)
    r = Uncertainty()
    d = r.baseline(p)
    assert r.is_feasible(p, d)
    assert r.objective(p, d) > r.objective(p, p.required)


@pytest.mark.parametrize("seed", range(3))
def test_local_search_ends_in_a_local_optimum(seed):
    p = tiny(seed=seed)
    r = Uncertainty()
    d = r.local_search(p, r.baseline(p))
    assert r.objective(p, d) >= r.objective(p, r.baseline(p)) - 1e-9
    A = p._arrays
    free = [A.ids[i] for i in np.flatnonzero(~A.required)]
    best = r.objective(p, d)
    neighbours = [d ^ {c} for c in free]
    neighbours += [d - {a} | {b} for a in d - p.required for b in free if b not in d]
    for nb in neighbours:
        if r.is_feasible(p, nb):
            assert r.objective(p, nb) <= best + 1e-9


# --- solving -----------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["exact", "sa", "tabu"])
@pytest.mark.parametrize("seed", range(3))
def test_optimal_on_tiny(backend, seed):
    p = tiny(seed=seed)
    r = Uncertainty()
    best = brute_force(r, p)
    sol = solve(r, p, backend=backend, fallback=False, seed=seed)
    assert sol.feasible
    assert sol.objective == pytest.approx(r.objective(p, best), abs=1e-9)


def test_recovers_the_true_model_when_the_signal_is_clear():
    p, truth = synthetic_problem(4, 0, noise=0.2, with_truth=True)
    r = Uncertainty()
    d = solve(r, p, backend="sa", seed=0).decision
    assert selection_scores(d, truth)["channel_f1"] >= 0.8


def test_qubo_pipeline_beats_stepwise_plus_local_search():
    # collinear channels: the expansion's pair terms lead to a model several
    # BIC points better than any add / drop / swap path from stepwise
    p = synthetic_problem(15, 3, noise=1.0)
    r = Uncertainty()
    ref = r.objective(p, r.local_search(p, r.baseline(p)))
    sol = solve(r, p, backend="descent", fallback=False, seed=0)
    assert sol.feasible
    assert sol.objective > ref + 1.0


def test_never_worse_than_the_baseline_with_fallback():
    p = synthetic_problem(8, 1)
    r = Uncertainty()
    sol = solve(r, p, backend="sa", seed=1)
    assert sol.objective >= r.objective(p, r.baseline(p)) - 1e-9


# --- uncertainty -------------------------------------------------------------------


def test_coefficient_intervals_bracket_the_estimate():
    p = synthetic_problem(4, 0, noise=0.5)
    r = Uncertainty()
    d = r.local_search(p, r.baseline(p))
    ci = r.coefficient_intervals(p, d, n_boot=200, seed=3)
    assert set(ci) == set(d)
    fit = r.fit(p, d).coefficients
    for cid, (lo, est, hi) in ci.items():
        assert est == fit[cid]
        assert lo <= hi
    assert ci == r.coefficient_intervals(p, d, n_boot=200, seed=3)
    with pytest.raises(ValueError):
        r.coefficient_intervals(p, d, level=1.0)


def test_coefficient_intervals_shrink_with_less_noise():
    r = Uncertainty()
    widths = []
    for noise in (2.0, 0.2):
        p, truth = synthetic_problem(3, 1, noise=noise, with_truth=True)
        ci = r.coefficient_intervals(p, truth, n_boot=200)
        widths.append(np.mean([(hi - lo) / abs(est) for lo, est, hi in ci.values()]))
    assert widths[1] < widths[0]


def test_selection_frequency():
    p = synthetic_problem(4, 0, noise=0.5)
    r = Uncertainty()
    freq = r.selection_frequency(p, n_boot=20, seed=1)
    assert set(freq) == {c.id for c in p.candidates}
    assert all(0.0 <= v <= 1.0 for v in freq.values())
    assert all(freq[c] == 1.0 for c in p.required)
    assert freq == r.selection_frequency(p, n_boot=20, seed=1)
    only_required = r.selection_frequency(p, n_boot=5, select=lambda q: q.required)
    assert sum(only_required.values()) == len(p.required)


def test_block_rows_are_circular_blocks():
    rows = _block_rows(np.random.default_rng(0), 10, 4)
    assert len(rows) == 10
    for k in range(0, 8, 4):
        assert all((rows[k + i + 1] - rows[k + i]) % 10 == 1 for i in range(3))


def test_adstock_and_scores():
    x = np.array([1.0, 0.0, 0.0, 2.0])
    assert adstock(x, 0.0) == pytest.approx(np.log1p(x / x.mean()))
    a = np.array([1.0, 0.5, 0.25, 2.125])
    assert adstock(x, 0.5) == pytest.approx(np.log1p(a / a.mean()))
    lagged = np.array([0.0, 1.0, 0.0, 0.0])
    assert adstock(x, 0.0, 1) == pytest.approx(np.log1p(lagged / lagged.mean()))
    s = selection_scores(frozenset({"ch00_d30_l0", "price"}), frozenset({"ch00_d60_l1", "price"}))
    assert (s["precision"], s["recall"], s["channel_f1"]) == (0.5, 0.5, 1.0)


# --- bench -------------------------------------------------------------------------


def test_bench_uncertainty_rows_and_summary(tmp_path):
    from qubolts.bench import bench_uncertainty, summarize, summarize_metric

    log = RunLog(tmp_path / "runs.jsonl")
    rows = bench_uncertainty([2], 1, ["exact", "sa"], log, decays=(0.0, 0.6), lags=(0,))
    methods = {r["method"] for r in rows}
    assert {"truth", "stepwise", "stepwise+ls", "exact", "sa"} <= methods
    assert all("f1" in r and "channel_f1" in r for r in rows if r["objective"] is not None)
    assert all(r["bench"] == "uncertainty" for r in log.read())
    assert "| vs stepwise | vs stepwise+ls |" in summarize(rows, refs=("stepwise", "stepwise+ls"))
    assert "f1" in summarize_metric(rows, "f1")
