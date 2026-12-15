"""Benchmark harness: compare backends against classical baselines on the same problems.

    qubolts-bench segment-selection --sizes 20 40 80 --seeds 5 --backends sa tabu descent
    qubolts-bench allocation --sizes 10 30 60 --seeds 3 --cannibalization 1.0
    qubolts-bench coverage --sizes 20 60 --seeds 3 --min-frequency 3
    qubolts-bench assignment --sizes 20 40 --creatives 12 --seeds 3
    qubolts-bench identity --sizes 10 20 40 --seeds 5
    qubolts-bench scheduling --sizes 20 40 --seeds 3 --utilization 0.7
    qubolts-bench uncertainty --sizes 8 15 25 --seeds 5 --noise 1.0

Every run is appended to a JSONL log, so results accumulate across machines and
backends (including paid QPU runs) into one comparable table.
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections import defaultdict

from qubolts import NoFeasibleSolution, RunLog, backends, solve
from qubolts.ads.allocation import Allocation
from qubolts.ads.allocation import synthetic_problem as allocation_problem
from qubolts.ads.assignment import Assignment
from qubolts.ads.assignment import synthetic_problem as assignment_problem
from qubolts.ads.coverage import Coverage
from qubolts.ads.coverage import synthetic_problem as coverage_problem
from qubolts.ads.identity import Identity, pairwise_scores
from qubolts.ads.identity import synthetic_problem as identity_problem
from qubolts.mktg.scheduling import Scheduling
from qubolts.mktg.scheduling import synthetic_problem as scheduling_problem
from qubolts.mktg.segment_selection import SegmentSelection, synthetic_problem
from qubolts.mktg.uncertainty import Uncertainty, selection_scores
from qubolts.mktg.uncertainty import synthetic_problem as uncertainty_problem

#: skip the exact backend above this many QUBO variables (2^n states)
EXACT_BENCH_LIMIT = 18


def _run_backends(
    resolver,
    problem,
    backend_names: list[str],
    log: RunLog | None,
    tags: dict,
    score=None,
) -> list[dict]:
    """One row per backend. A backend with no feasible answer is a failure row,
    never credited with the baseline's objective. ``score(decision) -> dict``
    adds extra metrics (e.g. accuracy against ground truth) to each row."""
    rows = []
    n_vars = None
    for b in backend_names:
        if b == "exact":
            if n_vars is None:
                n_vars = resolver.build_bqm(problem).num_variables
            if n_vars > EXACT_BENCH_LIMIT:
                continue
        t = time.perf_counter()
        row = {"n": tags["n"], "seed": tags["seed"], "method": b}
        try:
            sol = solve(resolver, problem, backend=b, fallback=False, log=log, tags=tags)
        except NoFeasibleSolution:
            row.update(objective=None, runtime_s=time.perf_counter() - t, feasible=False)
        else:
            row.update(objective=sol.objective, runtime_s=sol.runtime_s, feasible=sol.feasible)
            if score is not None:
                row.update(score(sol.decision))
        rows.append(row)
    return rows


def _ref_row(n: int, seed: int, method: str, objective: float, runtime_s: float) -> dict:
    return {"n": n, "seed": seed, "method": method, "objective": objective, "runtime_s": runtime_s}


def bench_segment_selection(
    sizes: list[int],
    seeds: int,
    backend_names: list[str],
    log: RunLog | None = None,
    max_segments: int | None = None,
) -> list[dict]:
    """Run every backend on every synthetic problem. Returns one row per run.

    Reference points per problem:
      * ``naive``   - rank by value per dollar, ignore overlap (common practice)
      * ``greedy``  - overlap-aware greedy (the fallback baseline)
      * ``greedy+ls`` - greedy followed by the same local search the backends get;
        the honest classical bar. A backend is only interesting if it beats this.
    """
    resolver = SegmentSelection()
    rows: list[dict] = []
    for n in sizes:
        for seed in range(seeds):
            p = synthetic_problem(n=n, seed=seed, max_segments=max_segments)
            greedy = resolver.baseline(p)
            t = time.perf_counter()
            gls = resolver.local_search(p, set(greedy))
            t_gls = time.perf_counter() - t
            rows += [
                _ref_row(n, seed, "naive", resolver.objective(p, resolver.naive_baseline(p)), 0.0),
                _ref_row(n, seed, "greedy", resolver.objective(p, greedy), 0.0),
                _ref_row(n, seed, "greedy+ls", resolver.objective(p, gls), t_gls),
            ]
            tags = {"bench": "segment_selection", "n": n, "seed": seed}
            rows += _run_backends(resolver, p, backend_names, log, tags)
    return rows


def bench_allocation(
    sizes: list[int],
    seeds: int,
    backend_names: list[str],
    log: RunLog | None = None,
    *,
    levels: int = 8,
    cannibalization: float = 1.0,
    s_curve: bool = True,
    channel_caps: bool = False,
) -> list[dict]:
    """Run every backend on every synthetic allocation problem. One row per run.

    Reference points per problem:
      * ``greedy``    - cannibalization-aware greedy upgrades (the fallback baseline)
      * ``greedy+ls`` - greedy followed by the backends' local search
      * ``dp``        - exact multiple-choice knapsack ignoring cannibalization,
        made feasible for channel caps: what a careful team ships without QUBO
      * ``dp+ls``     - DP followed by local search
      * ``classical_best`` - the better of greedy+ls and dp+ls: the honest bar
    """
    resolver = Allocation()
    rows: list[dict] = []
    for n in sizes:
        for seed in range(seeds):
            p = allocation_problem(
                n=n,
                seed=seed,
                levels=levels,
                cannibalization=cannibalization,
                s_curve=s_curve,
                channel_caps=channel_caps,
            )
            timed = {}
            for name, fn in (
                ("greedy", resolver.baseline),
                ("greedy+ls", lambda q: resolver.local_search(q, resolver.baseline(q))),
                ("dp", resolver.dp_reference),
                ("dp+ls", lambda q: resolver.local_search(q, resolver.dp_reference(q))),
            ):
                t = time.perf_counter()
                d = fn(p)
                timed[name] = (resolver.objective(p, d), time.perf_counter() - t)
            best = max(("greedy+ls", "dp+ls"), key=lambda k: timed[k][0])
            timed["classical_best"] = (
                timed[best][0],
                timed["greedy+ls"][1] + timed["dp+ls"][1],
            )
            rows += [_ref_row(n, seed, k, obj, rt) for k, (obj, rt) in timed.items()]
            tags = {
                "bench": "allocation",
                "n": n,
                "seed": seed,
                "levels": levels,
                "cannibalization": cannibalization,
                "s_curve": s_curve,
                "channel_caps": channel_caps,
            }
            rows += _run_backends(resolver, p, backend_names, log, tags)
    return rows


def bench_coverage(
    sizes: list[int],
    seeds: int,
    backend_names: list[str],
    log: RunLog | None = None,
    *,
    min_frequency: int = 1,
    max_frequency: int | None = None,
    budget_publishers: float = 6.0,
    max_publishers: int | None = None,
    channel_caps: bool = False,
) -> list[dict]:
    """Run every backend on every synthetic coverage problem. One row per run.

    Reference points per problem:
      * ``naive``     - rank publishers by standalone reach per dollar (planner practice)
      * ``greedy``    - marginal effective reach per dollar (the fallback baseline)
      * ``greedy+ls`` - greedy followed by the backends' local search: the honest bar
    """
    resolver = Coverage()
    rows: list[dict] = []
    for n in sizes:
        for seed in range(seeds):
            p = coverage_problem(
                n=n,
                seed=seed,
                min_frequency=min_frequency,
                max_frequency=max_frequency,
                budget_publishers=budget_publishers,
                max_publishers=max_publishers,
                channel_caps=channel_caps,
            )
            greedy = resolver.baseline(p)
            t = time.perf_counter()
            gls = resolver.local_search(p, greedy)
            t_gls = time.perf_counter() - t
            rows += [
                _ref_row(n, seed, "naive", resolver.objective(p, resolver.naive_baseline(p)), 0.0),
                _ref_row(n, seed, "greedy", resolver.objective(p, greedy), 0.0),
                _ref_row(n, seed, "greedy+ls", resolver.objective(p, gls), t_gls),
            ]
            tags = {
                "bench": "coverage",
                "n": n,
                "seed": seed,
                "min_frequency": min_frequency,
                "max_frequency": max_frequency,
                "budget_publishers": budget_publishers,
                "channel_caps": channel_caps,
            }
            rows += _run_backends(resolver, p, backend_names, log, tags)
    return rows


def bench_assignment(
    sizes: list[int],
    seeds: int,
    backend_names: list[str],
    log: RunLog | None = None,
    *,
    creatives: int = 12,
    min_creatives: int = 1,
    max_creatives: int = 3,
    usage_slack: float = 1.2,
    fatigue: tuple[float, float] = (0.3, 0.9),
) -> list[dict]:
    """Run every backend on every synthetic assignment problem. ``sizes`` are
    audience counts. One row per run.

    Reference points per problem:
      * ``greedy``    - fatigue-aware greedy; recorded as a failure (objective
        None) when it paints itself into an infeasible corner
      * ``flow``      - exact optimum ignoring fatigue (min-cost flow): the fallback
      * ``flow+ls``   - flow followed by the backends' local search
      * ``classical_best`` - the better of flow+ls and greedy+ls: the honest bar
    """
    resolver = Assignment()
    rows: list[dict] = []
    for n in sizes:
        for seed in range(seeds):
            p = assignment_problem(
                creatives,
                n,
                seed,
                min_creatives=min_creatives,
                max_creatives=max_creatives,
                usage_slack=usage_slack,
                fatigue=fatigue,
            )
            timed: dict[str, tuple[float | None, float]] = {}
            for name, fn in (
                ("greedy", resolver.greedy),
                ("greedy+ls", lambda q: resolver.local_search(q, resolver.greedy(q))),
                ("flow", resolver.flow_reference),
                ("flow+ls", lambda q: resolver.local_search(q, resolver.flow_reference(q))),
            ):
                t = time.perf_counter()
                d = fn(p)
                obj = resolver.objective(p, d) if resolver.is_feasible(p, d) else None
                timed[name] = (obj, time.perf_counter() - t)
            feasible = [timed[k][0] for k in ("flow+ls", "greedy+ls") if timed[k][0] is not None]
            timed["classical_best"] = (
                max(feasible),
                timed["flow+ls"][1] + timed["greedy+ls"][1],
            )
            rows += [_ref_row(n, seed, k, obj, rt) for k, (obj, rt) in timed.items()]
            tags = {
                "bench": "assignment",
                "n": n,
                "seed": seed,
                "creatives": creatives,
                "min_creatives": min_creatives,
                "max_creatives": max_creatives,
                "usage_slack": usage_slack,
                "fatigue": list(fatigue),
            }
            rows += _run_backends(resolver, p, backend_names, log, tags)
    return rows


def bench_identity(
    sizes: list[int],
    seeds: int,
    backend_names: list[str],
    log: RunLog | None = None,
    *,
    max_cluster_size: int | None = None,
    missing_weight: float = -0.1,
) -> list[dict]:
    """Run every backend on every synthetic identity cluster of ``n`` nodes.

    Reference points per problem (each row also carries pairwise ``f1``,
    ``precision`` and ``recall`` against the synthetic ground truth):
      * ``truth``      - the true persons, scored by the objective (how well the
        noisy edge weights identify them)
      * ``components`` - connected components of positive edges (deterministic
        matching / transitive closure)
      * ``gaec``       - greedy additive edge contraction: the fallback
      * ``gaec+ls``    - GAEC followed by the backends' local search: the honest bar
    """
    resolver = Identity()
    rows: list[dict] = []
    for n in sizes:
        for seed in range(seeds):
            p, truth = identity_problem(
                n,
                seed,
                max_cluster_size=max_cluster_size,
                missing_weight=missing_weight,
                with_truth=True,
            )

            def score(d, truth=truth):
                return pairwise_scores(d, truth)

            for name, fn in (
                ("truth", lambda q, truth=truth: truth),
                ("components", resolver.components),
                ("gaec", resolver.baseline),
                ("gaec+ls", lambda q: resolver.local_search(q, resolver.baseline(q))),
            ):
                t = time.perf_counter()
                d = fn(p)
                row = _ref_row(n, seed, name, resolver.objective(p, d), time.perf_counter() - t)
                if not resolver.is_feasible(p, d):
                    row["objective"] = None
                row.update(score(d))
                rows.append(row)
            tags = {
                "bench": "identity",
                "n": n,
                "seed": seed,
                "max_cluster_size": max_cluster_size,
                "missing_weight": missing_weight,
            }
            rows += _run_backends(resolver, p, backend_names, log, tags, score=score)
    return rows


def bench_uncertainty(
    sizes: list[int],
    seeds: int,
    backend_names: list[str],
    log: RunLog | None = None,
    *,
    weeks: int = 104,
    noise: float = 1.0,
    collinearity: float = 0.7,
    max_features: int | None = None,
    decays: tuple[float, ...] | None = None,
    lags: tuple[int, ...] | None = None,
) -> list[dict]:
    """Run every backend on every synthetic MMM selection problem of ``n`` channels.

    Reference points per problem (each row also carries ``precision``,
    ``recall``, ``f1`` and ``channel_f1`` against the true model):
      * ``truth``       - the model that generated the data; a failure row when
        its fit breaks the sign rule (collinearity can flip a true coefficient)
      * ``stepwise``    - forward stepwise selection: the fallback
      * ``stepwise+ls`` - stepwise followed by the backends' local search
    Best-subset selection by mixed-integer optimization and the lasso are the
    stronger classical bars and are not included: they are not dependencies.
    """
    resolver = Uncertainty()
    extra = {k: v for k, v in (("decays", decays), ("lags", lags)) if v is not None}
    rows: list[dict] = []
    for n in sizes:
        for seed in range(seeds):
            p, truth = uncertainty_problem(
                n,
                seed,
                weeks=weeks,
                noise=noise,
                collinearity=collinearity,
                max_features=max_features,
                with_truth=True,
                **extra,
            )

            def score(d, truth=truth):
                return selection_scores(d, truth)

            for name, fn in (
                ("truth", lambda q, truth=truth: truth),
                ("stepwise", resolver.baseline),
                ("stepwise+ls", lambda q: resolver.local_search(q, resolver.baseline(q))),
            ):
                t = time.perf_counter()
                d = fn(p)
                row = _ref_row(n, seed, name, resolver.objective(p, d), time.perf_counter() - t)
                if not resolver.is_feasible(p, d):
                    row["objective"] = None
                row.update(score(d))
                rows.append(row)
            tags = {
                "bench": "uncertainty",
                "n": n,
                "seed": seed,
                "weeks": weeks,
                "noise": noise,
                "collinearity": collinearity,
                "max_features": max_features,
            }
            rows += _run_backends(resolver, p, backend_names, log, tags, score=score)
    return rows


def summarize_metric(rows: list[dict], key: str) -> str:
    """Markdown table of the mean of ``key`` per size and method."""
    methods = list(dict.fromkeys(r["method"] for r in rows))
    sizes = sorted({r["n"] for r in rows})
    lines = [f"| n | method | mean {key} |", "|---|---|---|"]
    for n in sizes:
        for m in methods:
            vals = [r[key] for r in rows if r["n"] == n and r["method"] == m and key in r]
            if vals:
                lines.append(f"| {n} | {m} | {statistics.mean(vals):.3f} |")
    return "\n".join(lines)


def bench_scheduling(
    sizes: list[int],
    seeds: int,
    backend_names: list[str],
    log: RunLog | None = None,
    *,
    horizon: int = 24,
    utilization: float = 0.6,
    optional_share: float = 0.3,
) -> list[dict]:
    """Run every backend on every synthetic scheduling problem of ``n`` jobs.

    Reference points per problem:
      * ``edd``    - earliest-due-date list scheduling with a min-conflicts
        rescue (the fallback); a failure row (objective None) when infeasible
      * ``edd+ls`` - EDD followed by the backends' local search
    Constraint programming / MILP (e.g. OR-Tools CP-SAT) is the strongest
    classical bar for scheduling and is not included: it is not a dependency.
    """
    resolver = Scheduling()
    rows: list[dict] = []
    for n in sizes:
        for seed in range(seeds):
            p = scheduling_problem(
                n,
                seed,
                horizon=horizon,
                utilization=utilization,
                optional_share=optional_share,
            )
            t = time.perf_counter()
            edd = resolver.baseline(p)
            t_edd = time.perf_counter() - t
            ok = resolver.is_feasible(p, edd)
            t = time.perf_counter()
            edd_ls = resolver.local_search(p, edd) if ok else edd
            t_ls = time.perf_counter() - t + t_edd
            for name, d, rt in (("edd", edd, t_edd), ("edd+ls", edd_ls, t_ls)):
                obj = resolver.objective(p, d) if ok else None
                rows.append(_ref_row(n, seed, name, obj, rt))
            tags = {
                "bench": "scheduling",
                "n": n,
                "seed": seed,
                "horizon": horizon,
                "utilization": utilization,
                "optional_share": optional_share,
            }
            rows += _run_backends(resolver, p, backend_names, log, tags)
    return rows


def _lift(o: float, ref: float) -> float | None:
    """Relative lift of ``o`` over ``ref``; undefined when ``ref`` is zero."""
    return None if ref == 0 else (o - ref) / abs(ref)


def _fmt_lift(values: list[float]) -> str:
    return f"{statistics.mean(values):+.1%}" if values else "n/a"


def summarize(rows: list[dict], refs: tuple[str, str] = ("naive", "greedy+ls")) -> str:
    """Markdown table: mean lift of each method vs two reference methods, per size.

    Runs with no feasible answer (``objective`` None) are excluded from the lift
    means and counted in the ``feasible`` column. Lift against a zero or
    infeasible reference is undefined and skipped; ``n/a`` means no run had a
    defined lift.
    """
    by = defaultdict(dict)
    for r in rows:
        by[(r["n"], r["seed"])][r["method"]] = r
    methods = [m for m in dict.fromkeys(r["method"] for r in rows)]
    sizes = sorted({r["n"] for r in rows})
    lines = [
        f"| n | method | feasible | vs {refs[0]} | vs {refs[1]} | mean runtime (s) |",
        "|---|---|---|---|---|---|",
    ]
    for n in sizes:
        for m in methods:
            lv_a, lv_b, rts = [], [], []
            runs = ok = 0
            for (nn, _), d in by.items():
                if nn != n or m not in d:
                    continue
                runs += 1
                rts.append(d[m]["runtime_s"])
                o = d[m]["objective"]
                if o is None:
                    continue
                ok += 1
                for out, ref in zip((lv_a, lv_b), refs, strict=True):
                    base = d.get(ref, {}).get("objective")
                    lift = _lift(o, base) if base is not None else None
                    if lift is not None:
                        out.append(lift)
            if not runs:
                continue
            lines.append(
                f"| {n} | {m} | {ok}/{runs} | {_fmt_lift(lv_a)} | "
                f"{_fmt_lift(lv_b)} | {statistics.mean(rts):.2f} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="qubolts-bench", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="problem", required=True)
    backend_help = f"registered: {', '.join(sorted(backends.registered()))}"

    ss = sub.add_parser("segment-selection", help="audience segment selection")
    ss.add_argument("--sizes", type=int, nargs="+", default=[16, 40, 80])
    ss.add_argument("--max-segments", type=int, default=None, help="cap on segments activated")

    al = sub.add_parser("allocation", help="budget allocation across line items")
    al.add_argument("--sizes", type=int, nargs="+", default=[10, 30, 60])
    al.add_argument("--levels", type=int, default=8, help="spend levels per line item")
    al.add_argument(
        "--cannibalization",
        type=float,
        default=1.0,
        help="overlap scale; 0 is a pure knapsack where the dp reference is optimal",
    )
    al.add_argument(
        "--concave", action="store_true", help="diminishing-returns curves instead of S-curves"
    )
    al.add_argument("--channel-caps", action="store_true", help="add per-channel spend caps")

    cv = sub.add_parser("coverage", help="publisher mix for reach at an effective frequency")
    cv.add_argument("--sizes", type=int, nargs="+", default=[20, 60, 120])
    cv.add_argument("--min-frequency", type=int, default=1, help="effective frequency floor")
    cv.add_argument("--max-frequency", type=int, default=None, help="frequency ceiling")
    cv.add_argument(
        "--budget-publishers", type=float, default=6.0, help="budget in average publishers"
    )
    cv.add_argument("--max-publishers", type=int, default=None, help="cap on publishers bought")
    cv.add_argument("--channel-caps", action="store_true", help="add per-channel spend caps")

    asg = sub.add_parser("assignment", help="creatives to audiences, aware of fatigue")
    asg.add_argument("--sizes", type=int, nargs="+", default=[20, 40], help="audience counts")
    asg.add_argument("--creatives", type=int, default=12)
    asg.add_argument("--min-creatives", type=int, default=1, help="rotation floor per audience")
    asg.add_argument("--max-creatives", type=int, default=3, help="rotation ceiling per audience")
    asg.add_argument(
        "--usage-slack", type=float, default=1.2, help="creative caps vs slots; near 1 binds"
    )
    asg.add_argument(
        "--no-fatigue", action="store_true", help="pure b-matching where flow is optimal"
    )

    idn = sub.add_parser("identity", help="resolve hard identity clusters")
    idn.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 40], help="nodes")
    idn.add_argument("--max-cluster-size", type=int, default=None)
    idn.add_argument(
        "--missing-weight", type=float, default=-0.1, help="weight of pairs with no edge"
    )

    sch = sub.add_parser("scheduling", help="jobs into slots under rate limits")
    sch.add_argument("--sizes", type=int, nargs="+", default=[20, 40], help="job counts")
    sch.add_argument("--horizon", type=int, default=24, help="slots")
    sch.add_argument("--utilization", type=float, default=0.6, help="average capacity use")
    sch.add_argument("--optional-share", type=float, default=0.3, help="share of skippable jobs")

    unc = sub.add_parser("uncertainty", help="MMM model selection")
    unc.add_argument("--sizes", type=int, nargs="+", default=[8, 15, 25], help="channels")
    unc.add_argument("--weeks", type=int, default=104, help="observations")
    unc.add_argument("--noise", type=float, default=1.0, help="error sd / media signal sd")
    unc.add_argument("--collinearity", type=float, default=0.7, help="shared budget cycle weight")
    unc.add_argument("--max-features", type=int, default=None, help="cap on model size")

    for p in (ss, al, cv, asg, idn, sch, unc):
        p.add_argument("--seeds", type=int, default=3)
        p.add_argument(
            "--backends", nargs="+", default=["exact", "sa", "tabu", "descent"], help=backend_help
        )
        p.add_argument("--log", default="benchmarks/results/runs.jsonl")
    args = ap.parse_args(argv)

    log = RunLog(args.log)
    if args.problem == "allocation":
        rows = bench_allocation(
            args.sizes,
            args.seeds,
            args.backends,
            log,
            levels=args.levels,
            cannibalization=args.cannibalization,
            s_curve=not args.concave,
            channel_caps=args.channel_caps,
        )
        print(summarize(rows, refs=("dp", "classical_best")))
    elif args.problem == "scheduling":
        rows = bench_scheduling(
            args.sizes,
            args.seeds,
            args.backends,
            log,
            horizon=args.horizon,
            utilization=args.utilization,
            optional_share=args.optional_share,
        )
        print(summarize(rows, refs=("edd", "edd+ls")))
    elif args.problem == "uncertainty":
        rows = bench_uncertainty(
            args.sizes,
            args.seeds,
            args.backends,
            log,
            weeks=args.weeks,
            noise=args.noise,
            collinearity=args.collinearity,
            max_features=args.max_features,
        )
        print(summarize(rows, refs=("stepwise", "stepwise+ls")))
        print()
        print(summarize_metric(rows, "channel_f1"))
    elif args.problem == "identity":
        rows = bench_identity(
            args.sizes,
            args.seeds,
            args.backends,
            log,
            max_cluster_size=args.max_cluster_size,
            missing_weight=args.missing_weight,
        )
        print(summarize(rows, refs=("components", "gaec+ls")))
        print()
        print(summarize_metric(rows, "f1"))
    elif args.problem == "assignment":
        rows = bench_assignment(
            args.sizes,
            args.seeds,
            args.backends,
            log,
            creatives=args.creatives,
            min_creatives=args.min_creatives,
            max_creatives=args.max_creatives,
            usage_slack=args.usage_slack,
            fatigue=(0.0, 0.0) if args.no_fatigue else (0.3, 0.9),
        )
        print(summarize(rows, refs=("flow", "classical_best")))
    elif args.problem == "coverage":
        rows = bench_coverage(
            args.sizes,
            args.seeds,
            args.backends,
            log,
            min_frequency=args.min_frequency,
            max_frequency=args.max_frequency,
            budget_publishers=args.budget_publishers,
            max_publishers=args.max_publishers,
            channel_caps=args.channel_caps,
        )
        print(summarize(rows))
    else:
        rows = bench_segment_selection(
            args.sizes, args.seeds, args.backends, log, args.max_segments
        )
        print(summarize(rows))
    print(f"\nRun log: {args.log}")


if __name__ == "__main__":
    main()
