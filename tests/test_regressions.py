"""Regression tests for bugs found in the December 2026 review.

1. solve(fallback=False) credited the backend with the baseline's answer.
2. Problem inputs were not validated (NaN budget, negative overlap/cost, str size).
3. Segment ids starting with ``slack_`` were silently dropped by decode.
4. Run-log tags that shadowed Solution fields crashed after the solve.
5. bench.summarize divided by zero when a reference objective was 0.
"""

import json
import math
from decimal import Decimal

import dimod
import pytest

from qubolts import NoFeasibleSolution, RunLog, backends, solve
from qubolts.backends import base as backend_base
from qubolts.backends.base import Backend
from qubolts.bench import bench_segment_selection, summarize
from qubolts.mktg.segment_selection import (
    SegmentSelection,
    SegmentSelectionProblem,
    synthetic_problem,
)
from qubolts.mktg.segment_selection.model import Segment


def seg(sid="a", size=100, vpu=1.0, cost=1.0):
    return {"id": sid, "size": size, "value_per_user": vpu, "cost": cost}


def problem_dict(**overrides):
    d = {"segments": [seg("a"), seg("b")], "budget": 5.0}
    d.update(overrides)
    return d


# --- 1. no misattributed fallback ----------------------------------------------


class AllOnesBackend(Backend):
    """Returns only the all-ones sample, which busts any binding budget."""

    name = "test_all_ones"

    def sample(self, bqm, **kwargs):
        return dimod.SampleSet.from_samples([{v: 1 for v in bqm.variables}], "BINARY", energy=[0.0])


class NoRepair(SegmentSelection):
    def repair(self, problem, decision):
        return decision


@pytest.fixture
def infeasible_backend():
    b = backends.register(AllOnesBackend())
    yield b
    backend_base._REGISTRY.pop(b.name, None)


@pytest.fixture
def tight_problem():
    # any two of the three segments bust the budget
    return SegmentSelectionProblem([Segment(c, 100, 1.0, 6.0) for c in "abc"], budget=10)


def test_no_feasible_sample_without_fallback_raises(infeasible_backend, tight_problem):
    with pytest.raises(NoFeasibleSolution, match="test_all_ones"):
        solve(NoRepair(), tight_problem, backend=infeasible_backend.name, fallback=False)


def test_no_feasible_sample_with_fallback_still_returns_baseline(infeasible_backend, tight_problem):
    sol = solve(NoRepair(), tight_problem, backend=infeasible_backend.name, fallback=True)
    assert sol.fell_back and sol.feasible
    assert sol.metadata["backend_objective"] is None


def test_bench_records_infeasible_backend_as_failure(infeasible_backend, monkeypatch):
    monkeypatch.setattr("qubolts.bench.SegmentSelection", NoRepair)
    rows = bench_segment_selection([8], 1, [infeasible_backend.name])
    row = next(r for r in rows if r["method"] == infeasible_backend.name)
    assert row["objective"] is None and row["feasible"] is False
    table = summarize(rows)
    assert f"| 8 | {infeasible_backend.name} | 0/1 | n/a | n/a |" in table


# --- 2. input validation -------------------------------------------------------


@pytest.mark.parametrize("budget", [float("nan"), float("inf"), "nan", "5", 0, -1, True])
def test_rejects_bad_budget(budget):
    with pytest.raises((ValueError, TypeError)):
        SegmentSelectionProblem.from_dict(problem_dict(budget=budget))


@pytest.mark.parametrize(
    "field, value",
    [
        ("size", "10"),  # used to become the string "10" via str * int
        ("size", -1),
        ("size", 10.5),
        ("size", float("nan")),
        ("size", True),
        ("value_per_user", "1.0"),
        ("value_per_user", float("nan")),
        ("cost", -1.0),  # negative cost let plans overspend
        ("cost", float("inf")),
    ],
)
def test_rejects_bad_segment_fields(field, value):
    bad = seg("a")
    bad[field] = value
    with pytest.raises((ValueError, TypeError)):
        SegmentSelectionProblem.from_dict(problem_dict(segments=[bad, seg("b")]))


@pytest.mark.parametrize("users", [-1000, "5", 2.5, float("nan")])
def test_rejects_bad_overlap(users):
    with pytest.raises((ValueError, TypeError)):
        SegmentSelectionProblem.from_dict(
            problem_dict(overlap=[{"a": "a", "b": "b", "users": users}])
        )


def test_rejects_overlap_on_unknown_segment():
    with pytest.raises(ValueError, match="unknown"):
        SegmentSelectionProblem.from_dict(
            problem_dict(overlap=[{"a": "a", "b": "ghost", "users": 3}])
        )


@pytest.mark.parametrize("max_segments", [-1, 1.5, "2"])
def test_rejects_bad_max_segments(max_segments):
    with pytest.raises((ValueError, TypeError)):
        SegmentSelectionProblem.from_dict(problem_dict(max_segments=max_segments))


def test_accepts_and_normalizes_valid_numeric_types():
    p = SegmentSelectionProblem(
        [Segment("a", 10.0, Decimal("0.5"), Decimal("2")), Segment("b", 3, 1, 0)],
        budget=Decimal("4"),
        overlap={("b", "a"): 2.0},
        max_segments=1.0,
    )
    a = p.segment("a")
    assert (a.size, a.value_per_user, a.cost) == (10, 0.5, 2.0)
    assert isinstance(a.size, int) and isinstance(p.budget, float)
    assert p.overlap == {("a", "b"): 2} and p.max_segments == 1
    assert a.value == 5.0


def test_validated_problem_round_trips_through_json():
    p = synthetic_problem(n=12, seed=3, max_segments=4)
    again = SegmentSelectionProblem.from_dict(json.loads(json.dumps(p.to_dict())))
    assert again.to_dict() == p.to_dict()


def test_nan_budget_no_longer_makes_everything_feasible():
    # before the fix this solved and returned every segment as "feasible"
    with pytest.raises(ValueError, match="finite"):
        SegmentSelectionProblem([Segment("a", 10, 1.0, 1.0)], budget=math.nan)


# --- 3. reserved slack_ prefix -------------------------------------------------


def test_rejects_segment_id_with_reserved_slack_prefix():
    with pytest.raises(ValueError, match="reserved prefix"):
        Segment("slack_vip", 100, 1.0, 1.0)


def test_decode_keeps_ids_that_merely_contain_slack():
    p = SegmentSelectionProblem(
        [Segment("vip_slack_x", 100, 1.0, 1.0), Segment("b", 10, 1.0, 1.0)], budget=10
    )
    assert SegmentSelection().decode(p, {"vip_slack_x": 1, "b": 1}) == {"vip_slack_x", "b"}


def test_max_segments_slack_vars_never_leak_into_decision():
    p = synthetic_problem(n=10, seed=1, max_segments=3)
    sol = solve(SegmentSelection(), p, backend="sa", fallback=False, seed=1)
    assert sol.decision <= {s.id for s in p.segments}


# --- 4. tag collisions ---------------------------------------------------------


@pytest.mark.parametrize("key", ["backend", "objective", "decision", "ts", "host"])
def test_reserved_tag_rejected_before_solving(tmp_path, key):
    calls = []

    class Spy(SegmentSelection):
        def build_bqm(self, problem):
            calls.append(1)
            return super().build_bqm(problem)

    log = RunLog(tmp_path / "runs.jsonl")
    with pytest.raises(ValueError, match=key):
        solve(Spy(), synthetic_problem(n=6, seed=0), backend="exact", log=log, tags={key: "x"})
    assert not calls, "must fail before any (possibly paid) solve"
    assert log.read() == []


def test_unreserved_tags_are_logged(tmp_path):
    log = RunLog(tmp_path / "runs.jsonl")
    solve(
        SegmentSelection(),
        synthetic_problem(n=6, seed=0),
        backend="exact",
        log=log,
        tags={"run_id": "r1", "n": 6},
    )
    (row,) = log.read()
    assert row["run_id"] == "r1" and row["n"] == 6 and row["backend"] == "exact"


# --- 5. summarize with zero reference objective --------------------------------


def test_summarize_handles_zero_reference_objectives():
    rows = [
        {"n": 4, "seed": 0, "method": m, "objective": 0.0, "runtime_s": 0.0}
        for m in ("naive", "greedy", "greedy+ls", "sa")
    ]
    table = summarize(rows)  # used to raise ZeroDivisionError
    assert "| 4 | sa | 1/1 | n/a | n/a | 0.00 |" in table


def test_summarize_skips_only_undefined_lifts():
    rows = []
    for seed, naive in ((0, 0.0), (1, 10.0)):
        for m, o in (("naive", naive), ("greedy", 10.0), ("greedy+ls", 10.0), ("sa", 11.0)):
            rows.append({"n": 4, "seed": seed, "method": m, "objective": o, "runtime_s": 1.0})
    # seed 0's vs-naive lift is undefined; seed 1 gives +10% on both columns
    assert "| 4 | sa | 2/2 | +10.0% | +10.0% | 1.00 |" in summarize(rows)
